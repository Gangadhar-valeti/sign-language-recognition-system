import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def normalize_landmarks(landmarks_flat):
    """
    Normalizes a flat list or array of 63 coordinates (21 landmarks x 3 axes).
    Normalization steps:
    1. Reshape to (21, 3).
    2. Subtract wrist coordinate (index 0) from all landmarks (Translation Invariance).
    3. Scale landmarks relative to the distance between wrist (0) and middle MCP (9) (Scale Invariance).
    4. Flatten back to 63 features.
    """
    coords = landmarks_flat.reshape(21, 3)
    
    # 1. Translate wrist to origin (0, 0, 0)
    wrist = coords[0]
    translated = coords - wrist
    
    # 2. Compute scaling factor (distance from wrist to middle finger MCP joint)
    # Middle finger MCP is landmark 9
    scale_factor = np.linalg.norm(translated[9])
    
    if scale_factor == 0:
        scale_factor = 1.0  # Avoid division by zero
        
    # 3. Scale all coordinates
    normalized = translated / scale_factor
    
    # 4. Flatten back to 1D
    return normalized.flatten()

def train_model():
    print("Starting training pipeline...")
    
    csv_path = os.path.join("data", "landmarks.csv")
    model_dir = "model"
    os.makedirs(model_dir, exist_ok=True)
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please run generate_bootstrap_data.py first.")
        
    # Read the dataset
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset with {len(df)} samples and {df.shape[1]} columns.")
    
    labels = df['label'].values
    features_raw = df.iloc[:, 1:].values  # Skip the 'label' column
    
    # Apply normalization to all samples
    print("Normalizing landmark features...")
    features_normalized = np.array([normalize_landmarks(x) for x in features_raw])
    
    # Split into train, validation, and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        features_normalized, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # Initialize and train MLP Classifier
    print("Training Multi-Layer Perceptron (MLP) Classifier...")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Set Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the trained model and label classes
    model_path = os.path.join(model_dir, "model.joblib")
    model_data = {
        'model': model,
        'classes': model.classes_
    }
    joblib.dump(model_data, model_path)
    print(f"\nSaved model files successfully to {model_path}")
    
if __name__ == "__main__":
    train_model()
