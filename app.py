import os
import cv2
import base64
import joblib
import numpy as np
import mediapipe as mp
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Import normalization logic from train.py
from train import normalize_landmarks

# Auto-train check
model_path = os.path.join("model", "model.joblib")
if not os.path.exists(model_path):
    print("Trained model not found. Automatically triggering bootstrap data generation and training...")
    try:
        from generate_bootstrap_data import generate_bootstrap_dataset
        from train import train_model
        generate_bootstrap_dataset()
        train_model()
    except Exception as e:
        print(f"Error during auto-training: {e}")
        print("Please train the model manually before running the server.")

# Initialize FastAPI app
app = FastAPI(title="Sign Language Recognition System API")

# Add CORS Middleware to support development server requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model_data = None
model = None
classes = []

if os.path.exists(model_path):
    try:
        model_data = joblib.load(model_path)
        model = model_data['model']
        classes = model_data['classes']
        print(f"Model loaded successfully. Supported classes: {list(classes)}")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print("Warning: Server running without a trained model. Predictions will fail.")

# Initialize MediaPipe Tasks HandLandmarker
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Ensure model task asset is downloaded
model_asset_path = 'hand_landmarker.task'
if not os.path.exists(model_asset_path):
    print("Downloading hand_landmarker.task...")
    import urllib.request
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_asset_path)
    print("Download complete.")

base_options = python.BaseOptions(model_asset_path=model_asset_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

# Request schema for REST endpoint
class PredictRequest(BaseModel):
    image_base64: str

def decode_base64_image(base64_str: str):
    """
    Decodes base64-encoded image data into an OpenCV image.
    """
    if "," in base64_str:
        # Strip header (e.g., 'data:image/jpeg;base64,')
        base64_str = base64_str.split(",")[1]
    img_bytes = base64.b64decode(base64_str)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img

def process_image_and_predict(img):
    """
    Extracts hand landmarks using MediaPipe Tasks API, normalizes them, and runs predictions.
    """
    if img is None:
        return {"detected": False, "prediction": "Invalid image data", "confidence": 0.0, "landmarks": []}
        
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    
    results = detector.detect(mp_image)
    
    if not results.hand_landmarks:
        return {
            "detected": False,
            "prediction": "Sign not recognized",
            "confidence": 0.0,
            "landmarks": []
        }
        
    # Get first hand landmarks
    hand_landmarks = results.hand_landmarks[0]
    
    # Format raw landmarks for frontend drawing
    raw_landmarks_list = [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand_landmarks]
    
    # Flatten landmarks to 63 features
    flat_features = []
    for lm in hand_landmarks:
        flat_features.extend([lm.x, lm.y, lm.z])
    flat_features = np.array(flat_features)
    
    # Normalize features
    normalized_features = normalize_landmarks(flat_features)
    
    if model is None:
        return {
            "detected": True,
            "prediction": "Model not loaded",
            "confidence": 0.0,
            "landmarks": raw_landmarks_list
        }
        
    # Predict class & confidence
    # Reshape features to (1, -1) for single sample prediction
    features_input = normalized_features.reshape(1, -1)
    prediction = model.predict(features_input)[0]
    probabilities = model.predict_proba(features_input)[0]
    confidence = float(np.max(probabilities))
    
    return {
        "detected": True,
        "prediction": str(prediction),
        "confidence": confidence,
        "landmarks": raw_landmarks_list
    }

# HTTP REST Prediction Endpoint
@app.post("/predict")
async def predict_frame(payload: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Classifier model is not loaded.")
    try:
        img = decode_base64_image(payload.image_base64)
        result = process_image_and_predict(img)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

# WebSocket Real-Time Prediction Endpoint
@app.websocket("/ws/predict")
async def ws_predict_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected.")
    try:
        while True:
            # Receive base64 frame string from client
            data = await websocket.receive_text()
            
            # Decode and predict
            try:
                img = decode_base64_image(data)
                result = process_image_and_predict(img)
                # Send result JSON back to client
                await websocket.send_json(result)
            except Exception as e:
                # Send error back to client
                await websocket.send_json({
                    "detected": False,
                    "prediction": "Error processing frame",
                    "confidence": 0.0,
                    "error": str(e),
                    "landmarks": []
                })
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
    except Exception as e:
        print(f"WebSocket connection error: {e}")

# Mount static folder for serving web frontend
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    # Start ASGI Uvicorn server on localhost:8000
    print("Starting FastAPI Sign Language System on http://localhost:8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
