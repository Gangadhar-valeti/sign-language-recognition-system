import os
import csv
import numpy as np

def generate_bootstrap_dataset():
    print("Generating bootstrap hand landmark dataset...")
    
    # Define directory and file paths
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "landmarks.csv")
    
    # 21 Hand landmarks base templates (x, y, z)
    # MediaPipe coordinate space:
    # x: [0, 1] (left to right)
    # y: [0, 1] (top to bottom)
    # z: depth, negative is closer to camera, positive is further
    
    templates = {}
    
    # 1. Gesture 'A' (Fist - fingers curled, thumb resting on index)
    templates['A'] = [
        (0.5, 0.8, 0.0),      # 0: Wrist
        (0.55, 0.77, -0.02),  # 1: Thumb CMC
        (0.58, 0.72, -0.04),  # 2: Thumb MCP
        (0.59, 0.68, -0.05),  # 3: Thumb IP
        (0.58, 0.65, -0.06),  # 4: Thumb TIP
        (0.46, 0.65, -0.03),  # 5: Index MCP
        (0.46, 0.72, -0.05),  # 6: Index PIP
        (0.46, 0.75, -0.06),  # 7: Index DIP
        (0.46, 0.73, -0.05),  # 8: Index TIP (curled)
        (0.50, 0.65, -0.03),  # 9: Middle MCP
        (0.50, 0.73, -0.05),  # 10: Middle PIP
        (0.50, 0.76, -0.06),  # 11: Middle DIP
        (0.50, 0.74, -0.05),  # 12: Middle TIP (curled)
        (0.54, 0.66, -0.03),  # 13: Ring MCP
        (0.54, 0.73, -0.05),  # 14: Ring PIP
        (0.54, 0.76, -0.06),  # 15: Ring DIP
        (0.54, 0.74, -0.05),  # 16: Ring TIP (curled)
        (0.58, 0.68, -0.03),  # 17: Pinky MCP
        (0.58, 0.74, -0.05),  # 18: Pinky PIP
        (0.58, 0.77, -0.06),  # 19: Pinky DIP
        (0.58, 0.75, -0.05),  # 20: Pinky TIP (curled)
    ]
    
    # 2. Gesture 'B' (Open Palm - all fingers straight up)
    templates['B'] = [
        (0.5, 0.8, 0.0),      # 0: Wrist
        (0.43, 0.77, -0.03),  # 1: Thumb CMC
        (0.40, 0.72, -0.05),  # 2: Thumb MCP
        (0.39, 0.68, -0.07),  # 3: Thumb IP
        (0.38, 0.65, -0.09),  # 4: Thumb TIP
        (0.46, 0.62, -0.04),  # 5: Index MCP
        (0.46, 0.52, -0.07),  # 6: Index PIP
        (0.46, 0.44, -0.09),  # 7: Index DIP
        (0.46, 0.36, -0.11),  # 8: Index TIP (straight)
        (0.50, 0.61, -0.04),  # 9: Middle MCP
        (0.50, 0.49, -0.08),  # 10: Middle PIP
        (0.50, 0.40, -0.10),  # 11: Middle DIP
        (0.50, 0.31, -0.12),  # 12: Middle TIP (straight)
        (0.54, 0.62, -0.04),  # 13: Ring MCP
        (0.54, 0.52, -0.07),  # 14: Ring PIP
        (0.54, 0.44, -0.09),  # 15: Ring DIP
        (0.54, 0.36, -0.11),  # 16: Ring TIP (straight)
        (0.58, 0.64, -0.04),  # 17: Pinky MCP
        (0.58, 0.56, -0.07),  # 18: Pinky PIP
        (0.58, 0.49, -0.09),  # 19: Pinky DIP
        (0.58, 0.42, -0.11),  # 20: Pinky TIP (straight)
    ]
    
    # 3. Gesture 'C' (Curved hand shape forming a C)
    templates['C'] = [
        (0.5, 0.8, 0.0),
        (0.44, 0.76, -0.03), (0.41, 0.71, -0.05), (0.42, 0.66, -0.06), (0.45, 0.63, -0.07),  # Thumb
        (0.46, 0.62, -0.03), (0.44, 0.54, -0.05), (0.46, 0.48, -0.07), (0.50, 0.46, -0.08),  # Index
        (0.50, 0.61, -0.03), (0.48, 0.53, -0.05), (0.50, 0.48, -0.07), (0.53, 0.46, -0.08),  # Middle
        (0.54, 0.62, -0.03), (0.52, 0.54, -0.05), (0.54, 0.49, -0.07), (0.56, 0.48, -0.08),  # Ring
        (0.58, 0.64, -0.03), (0.56, 0.56, -0.05), (0.58, 0.52, -0.07), (0.59, 0.51, -0.08),  # Pinky
    ]
    
    # 4. Gesture 'YES' (Fist nodding - closed fist, thumb in front of fingers)
    templates['YES'] = [
        (0.5, 0.8, 0.0),
        (0.46, 0.75, -0.04), (0.50, 0.74, -0.06), (0.54, 0.73, -0.07), (0.56, 0.73, -0.08),  # Thumb crossed over
        (0.46, 0.65, -0.03), (0.46, 0.72, -0.05), (0.46, 0.75, -0.06), (0.46, 0.73, -0.05),  # Index curled
        (0.50, 0.65, -0.03), (0.50, 0.73, -0.05), (0.50, 0.76, -0.06), (0.50, 0.74, -0.05),  # Middle curled
        (0.54, 0.66, -0.03), (0.54, 0.73, -0.05), (0.54, 0.76, -0.06), (0.54, 0.74, -0.05),  # Ring curled
        (0.58, 0.68, -0.03), (0.58, 0.74, -0.05), (0.58, 0.77, -0.06), (0.58, 0.75, -0.05),  # Pinky curled
    ]
    
    # 5. Gesture 'NO' (Index/Middle pointing straight-forward/downward together, Ring/Pinky curled, Thumb meeting tips)
    templates['NO'] = [
        (0.5, 0.8, 0.0),
        (0.45, 0.75, -0.03), (0.47, 0.70, -0.05), (0.49, 0.65, -0.07), (0.50, 0.61, -0.08),  # Thumb pointing up-right
        (0.46, 0.62, -0.03), (0.46, 0.54, -0.06), (0.47, 0.48, -0.08), (0.48, 0.44, -0.09),  # Index pointing up-right
        (0.50, 0.61, -0.03), (0.50, 0.53, -0.06), (0.50, 0.47, -0.08), (0.50, 0.43, -0.09),  # Middle pointing up
        (0.54, 0.62, -0.03), (0.54, 0.70, -0.05), (0.54, 0.73, -0.06), (0.54, 0.71, -0.05),  # Ring curled
        (0.58, 0.64, -0.03), (0.58, 0.72, -0.05), (0.58, 0.75, -0.06), (0.58, 0.73, -0.05),  # Pinky curled
    ]
    
    # 6. Gesture 'HELLO' (Open Palm tilted slightly, fingers spread out more)
    templates['HELLO'] = [
        (0.5, 0.8, 0.0),
        (0.42, 0.75, -0.03), (0.38, 0.71, -0.05), (0.35, 0.68, -0.07), (0.33, 0.66, -0.08),  # Thumb spread left
        (0.47, 0.61, -0.04), (0.47, 0.50, -0.07), (0.47, 0.42, -0.09), (0.47, 0.34, -0.11),  # Index straight up
        (0.51, 0.60, -0.04), (0.51, 0.48, -0.08), (0.51, 0.39, -0.10), (0.51, 0.30, -0.12),  # Middle straight up
        (0.55, 0.61, -0.04), (0.55, 0.50, -0.07), (0.55, 0.42, -0.09), (0.55, 0.34, -0.11),  # Ring straight up
        (0.59, 0.63, -0.04), (0.59, 0.54, -0.07), (0.59, 0.46, -0.09), (0.59, 0.39, -0.11),  # Pinky straight up
    ]
    
    # 7. Gesture 'THANK YOU' (Flat hand tilted forward, compressed y-axis to simulate perspective projection)
    templates['THANK_YOU'] = [
        (0.5, 0.8, 0.0),
        (0.43, 0.75, -0.02), (0.41, 0.72, -0.04), (0.40, 0.70, -0.05), (0.39, 0.68, -0.06),
        (0.46, 0.68, -0.03), (0.46, 0.62, -0.05), (0.46, 0.58, -0.07), (0.46, 0.54, -0.08),  # Index
        (0.50, 0.67, -0.03), (0.50, 0.61, -0.06), (0.50, 0.56, -0.07), (0.50, 0.52, -0.09),  # Middle
        (0.54, 0.68, -0.03), (0.54, 0.62, -0.05), (0.54, 0.58, -0.07), (0.54, 0.54, -0.08),  # Ring
        (0.58, 0.70, -0.03), (0.58, 0.65, -0.05), (0.58, 0.61, -0.07), (0.58, 0.57, -0.08),  # Pinky
    ]
    
    # Hyperparameters for generation
    samples_per_class = 300
    noise_level = 0.015
    rotation_range = 0.15 # rads (approx 8.5 degrees)
    scale_range = 0.15    # scale variation
    translation_range = 0.1 # translation in X and Y
    
    header = ['label'] + [f'{axis}_{i}' for i in range(21) for axis in ['x', 'y', 'z']]
    
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        
        for label, coords in templates.items():
            base_pts = np.array(coords) # shape (21, 3)
            
            for _ in range(samples_per_class):
                # Apply scaling
                scale = np.random.uniform(1.0 - scale_range, 1.0 + scale_range)
                scaled_pts = base_pts * scale
                
                # Apply 2D Rotation around wrist (index 0)
                wrist = scaled_pts[0]
                theta = np.random.uniform(-rotation_range, rotation_range)
                c, s = np.cos(theta), np.sin(theta)
                R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                
                # Translate to wrist-origin, rotate, translate back
                rotated_pts = np.dot(scaled_pts - wrist, R.T) + wrist
                
                # Apply translation
                tx = np.random.uniform(-translation_range, translation_range)
                ty = np.random.uniform(-translation_range, translation_range)
                tz = np.random.uniform(-translation_range / 2.0, translation_range / 2.0)
                translated_pts = rotated_pts + np.array([tx, ty, tz])
                
                # Add Gaussian noise
                noise = np.random.normal(0, noise_level, translated_pts.shape)
                noisy_pts = translated_pts + noise
                
                # Flatten to 1D feature array
                flat_features = noisy_pts.flatten().tolist()
                
                writer.writerow([label] + flat_features)
                
    print(f"Successfully generated dataset at {csv_path} with {len(templates) * samples_per_class} samples.")

if __name__ == "__main__":
    generate_bootstrap_dataset()
