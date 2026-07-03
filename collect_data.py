import os
import csv
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Hand connections for drawing skeleton manually
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17), (0, 17)  # Palm bases
]

def collect_data():
    print("==================================================")
    print("   Sign Language Gesture Landmark Data Collector   ")
    print("==================================================")
    
    label = input("Enter the name of the sign gesture to record (e.g., A, B, HELLO): ").strip().upper()
    if not label:
        print("Label cannot be empty. Exiting.")
        return
        
    num_samples_target = 300
    print(f"Target: Collect {num_samples_target} samples for gesture '{label}'")
    print("Press 's' to START/PAUSE recording.")
    print("Press 'q' to QUIT the collector.")
    print("Make sure your hand is visible to the webcam.")
    print("--------------------------------------------------")
    
    # Setup directories
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "landmarks.csv")
    
    # Initialize CSV header if file doesn't exist
    file_exists = os.path.exists(csv_path)
    header = ['label'] + [f'{axis}_{i}' for i in range(21) for axis in ['x', 'y', 'z']]
    
    # Initialize MediaPipe Tasks HandLandmarker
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
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    recording = False
    count = 0
    
    csv_file = open(csv_path, mode='a', newline='')
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(header)
        
    while cap.isOpened() and count < num_samples_target:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break
            
        # Flip frame horizontally for natural mirror view
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Process frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = detector.detect(mp_image)
        
        hand_detected = False
        landmarks_list = []
        
        if results.hand_landmarks:
            hand_detected = True
            hand_landmarks = results.hand_landmarks[0]
            
            # Draw skeleton manually
            for p1, p2 in HAND_CONNECTIONS:
                pt1 = hand_landmarks[p1]
                pt2 = hand_landmarks[p2]
                cv2.line(frame, (int(pt1.x * w), int(pt1.y * h)), (int(pt2.x * w), int(pt2.y * h)), (241, 102, 99), 2)
            
            # Draw landmark dots
            for lm in hand_landmarks:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (168, 85, 247), -1)
                
            # Extract coordinates
            for lm in hand_landmarks:
                landmarks_list.extend([lm.x, lm.y, lm.z])
                
        # Handle recording state and display text
        status_text = "RECORDING" if recording else "PAUSED (Press 's' to start)"
        status_color = (0, 0, 255) if recording else (0, 255, 0)
        
        if recording and hand_detected:
            writer.writerow([label] + landmarks_list)
            count += 1
            print(f"Collected sample {count}/{num_samples_target}", end='\r')
            
        # Overlay information on frame
        cv2.putText(frame, f"Sign: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Status: {status_text}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Progress: {count}/{num_samples_target}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if recording and not hand_detected:
            cv2.putText(frame, "NO HAND DETECTED!", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
        cv2.imshow("Sign Language Data Collector", frame)
        
        # Key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nRecording terminated by user.")
            break
        elif key == ord('s'):
            recording = not recording
            print(f"\nRecording state toggled. Active: {recording}")
            
    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nData collection finished. Total samples recorded: {count}")
    print(f"Dataset path: {csv_path}")

if __name__ == "__main__":
    collect_data()
