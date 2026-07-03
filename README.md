# AURA Sign: Real-Time Sign Language Recognition System

AURA Sign is a production-ready Machine Learning web application designed to detect hand sign gestures from a live webcam stream and translate them into text. The system extracts 21 hand joints (63 features) using the MediaPipe Tasks API, normalizes the coordinates for translation/scale invariance, and classifies gestures using a Multi-Layer Perceptron (MLP) Neural Network.

The application automatically adapts to its deployment environment, utilizing high-speed **WebSockets (30+ FPS)** for local and persistent servers (e.g., Render) and falling back gracefully to **HTTP POST (10 FPS)** for stateless serverless platforms (e.g., Vercel).

---

## System Architecture

```mermaid
graph TD
    A[Webcam Feed - Browser HTML5] -->|Capture Canvas Frames| B[Client Controller app.js]
    B -->|Preferred: WebSocket Stream 30 FPS| C[FastAPI Server app.py]
    B -->|Fallback: HTTP POST 10 FPS| D[Serverless Function api/index.py]
    C -->|Extract 21 Keypoints| E[MediaPipe HandLandmarker]
    D -->|Extract 21 Keypoints| E
    E -->|63 Raw coordinates| F[Spatial Normalization Algorithm]
    F -->|Normalized Vector| G[MLP Classifier Neural Net]
    G -->|Class label & Probability| H[JSON Result Payload]
    H -->|Render Skeletons & Display text| I[HTML/CSS Glassmorphic HUD Dashboard]
```

---

## Tech Stack

*   **Frontend:** HTML5, Vanilla CSS3 (Glassmorphic dark-theme design), JavaScript (Webcam Media Stream API, WebSockets, Canvas overlay).
*   **Backend:** Python 3, FastAPI, Uvicorn ASGI Server (or Vercel serverless Python runtime).
*   **Computer Vision & ML:** OpenCV (frame parsing), MediaPipe Tasks (hand joint tracking), Scikit-Learn (MLP model, datasets).

---

## Model Metrics & Normalization

The network classifies static shapes into 7 distinct categories (`A`, `B`, `C`, `YES`, `NO`, `HELLO`, `THANK_YOU`). It achieves **99.05% test accuracy**:

*   **Translation Invariance:** The wrist coordinate $(x_0, y_0, z_0)$ is subtracted from all 21 joints, shifting the origin to $(0,0,0)$.
*   **Scale Invariance:** All coordinates are divided by the Euclidean distance between the wrist and the middle finger MCP joint, making predictions robust to the hand's distance from the lens.
*   **Inference Latency:** Sub-millisecond ($< 1$ ms) execution on CPU.
*   **Confidence Threshold:** The frontend strictly displays recognized words only if prediction confidence $\ge 70\%$; otherwise, it displays *"Sign not recognized"*.

---

## Local Development & Setup

### 1. Clone & Set Up Environment
```bash
# Navigate to the project root directory
cd sign-language-recognition

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements-backend.txt
```

### 2. Generate Bootstrap Data and Train
To train the model instantly on a synthetic dataset:
```bash
# Generate simulated coordinates with noise and rotations
python generate_bootstrap_data.py

# Train the MLP model and export model.joblib
python train.py
```

### 3. Record Custom Hand Signs
Record your own hand postures to expand the vocabulary:
```bash
python collect_data.py
# 1. Enter the sign name (e.g., HELP, HAPPY)
# 2. Press 's' to start/pause capturing. Move your hand slightly to capture variance.
# 3. Once 300 samples are written to data/landmarks.csv, the script completes.
# 4. Run 'python train.py' to retrain the neural network.
```

### 4. Run the Server Locally
```bash
python app.py
```
Open [http://localhost:8000](http://localhost:8000) in your browser, click **Start Webcam**, and verify tracking.

---

## Deployment Guidelines

### 1. Deploying on Render (WebSocket Mode - 30+ FPS)
Render supports persistent background processes and long-lived WebSockets.
*   **Deployment Method:** Link your Git repository using the [render.yaml](render.yaml) blueprint file.
*   **Auto-Configuration:** Render reads the blueprint and sets the environment to Python, running:
    *   **Build Command:** `pip install -r requirements-backend.txt`
    *   **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
*   **Dependencies:** `requirements-backend.txt` specifies `opencv-python-headless` to prevent server crashes due to missing GUI window display libraries on Linux containers.

### 2. Deploying the Frontend on Vercel (Static Web App)
Vercel is used strictly for hosting the static HTML/CSS/JS frontend. This completely avoids heavy Python machine learning builds, leading to instant deployment with zero compilation errors.
*   **Configuration:** Handled by [vercel.json](vercel.json).
*   **Routing to Backend:** 
    1. Open [static/app.js](static/app.js) and look for the `RENDER_BACKEND_HOST` configuration variable.
    2. Enter your Render backend URL (e.g., `"sign-language-recognition-system.onrender.com"`).
    3. Push the code to GitHub.
*   **Deploying:**
    1. Import the repository into your Vercel Dashboard.
    2. Vercel will identify it as a static site and deploy it in seconds.
    3. The frontend will automatically link and route all real-time tracking WebSocket and REST predictions directly to your python server on Render.
