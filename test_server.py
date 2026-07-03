import cv2
import base64
import requests
import json
import asyncio
import websockets
import numpy as np

# Create a blank black image (simulate frame with no hand)
dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
_, buffer = cv2.imencode('.jpg', dummy_img)
base64_img = base64.b64encode(buffer).decode('utf-8')

# 1. Test POST endpoint
def test_post_endpoint():
    url = "http://127.0.0.1:8000/predict"
    payload = {
        "image_base64": f"data:image/jpeg;base64,{base64_img}"
    }
    
    print("\n--- Testing HTTP POST /predict ---")
    try:
        response = requests.post(url, json=payload, timeout=5)
        print(f"Status Code: {response.status_code}")
        result = response.json()
        print("Response JSON:")
        print(json.dumps(result, indent=2))
        
        # Verify response structure
        assert "detected" in result
        assert "prediction" in result
        assert "confidence" in result
        assert "landmarks" in result
        assert result["detected"] is False
        assert result["prediction"] == "Sign not recognized"
        assert result["confidence"] == 0.0
        assert result["landmarks"] == []
        print("HTTP POST Test passed successfully!")
    except Exception as e:
        print(f"HTTP POST Test failed: {e}")

# 2. Test WebSocket endpoint
async def test_websocket_endpoint():
    url = "ws://127.0.0.1:8000/ws/predict"
    print("\n--- Testing WebSocket /ws/predict ---")
    try:
        async with websockets.connect(url) as websocket:
            print("Connected to WebSocket server.")
            
            # Send base64 payload
            payload = f"data:image/jpeg;base64,{base64_img}"
            await websocket.send(payload)
            print("Sent mock frame.")
            
            # Receive response
            response = await websocket.recv()
            result = json.loads(response)
            print("Response JSON:")
            print(json.dumps(result, indent=2))
            
            # Verify response structure
            assert "detected" in result
            assert "prediction" in result
            assert "confidence" in result
            assert "landmarks" in result
            assert result["detected"] is False
            assert result["prediction"] == "Sign not recognized"
            print("WebSocket Test passed successfully!")
    except Exception as e:
        print(f"WebSocket Test failed: {e}")

if __name__ == "__main__":
    print("Testing server endpoints locally...")
    test_post_endpoint()
    asyncio.run(test_websocket_endpoint())
