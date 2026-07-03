import os
import joblib
import json
import numpy as np

def export():
    model_path = os.path.join("model", "model.joblib")
    if not os.path.exists(model_path):
        print(f"Model path {model_path} does not exist. Please train the model first.")
        return

    print("Loading model from", model_path)
    model_data = joblib.load(model_path)
    model = model_data['model']
    classes = model_data['classes']

    # Extract MLP weights and biases
    weights = [w.tolist() for w in model.coefs_]
    biases = [b.tolist() for b in model.intercepts_]

    output_data = {
        "classes": list(classes),
        "weights": weights,
        "biases": biases
    }

    # Save to static directory as JSON
    static_dir = "static"
    os.makedirs(static_dir, exist_ok=True)
    output_path = os.path.join(static_dir, "model_weights.json")
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    # Also save as JS file to bypass CORS issues on local filesystem
    js_output_path = os.path.join(static_dir, "model_weights.js")
    with open(js_output_path, "w") as f:
        f.write(f"window.modelWeights = {json.dumps(output_data, indent=2)};\n")

    print(f"Successfully exported weights to {output_path} and {js_output_path}")
    print("Classes:", list(classes))
    for i, (w, b) in enumerate(zip(weights, biases)):
        print(f"Layer {i}: Weight shape: ({len(w)}, {len(w[0])}), Bias shape: ({len(b)},)")

if __name__ == "__main__":
    export()
