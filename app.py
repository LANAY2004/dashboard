from flask import Flask, jsonify, request
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Load model and label encoder
MODEL_FILENAME = "soil_model.pkl"
ENCODER_FILENAME = "label_encoder.pkl"

try:
    model = joblib.load(MODEL_FILENAME)
    print(f"Model loaded: {MODEL_FILENAME}")
except Exception as e:
    print("Failed to load model:", e)
    model = None

try:
    encoder = joblib.load(ENCODER_FILENAME)
    print(f"Label encoder loaded: {ENCODER_FILENAME}")
except Exception as e:
    print("Failed to load label encoder:", e)
    encoder = None

@app.route("/")
def home():
    return "Soil API is running!"

# Rule-based simple threshold recommendation
def threshold_recommendation(N, P, K, pH):
    if N >= 10 and P >= 5 and K >= 8 and 6 <= pH <= 7:
        return "Healthy"
    elif 5 <= N < 10 or 3 <= P < 5 or 4 <= K < 8:
        return "Moderate"
    else:
        return "Unhealthy"

@app.route("/api/recommendation", methods=["POST"])
def recommend():
    if model is None or encoder is None:
        return jsonify({"error": "Model or encoder not loaded"}), 500

    data = request.get_json()
    try:
        N = data.get("N", 0)
        P = data.get("P", 0)
        K = data.get("K", 0)
        pH = data.get("pH", 0)
        EC = data.get("EC", 0)
        temperature = data.get("temperature", 0)

        # Model prediction
        features = np.array([N, P, K, pH, EC, temperature]).reshape(1, -1)
        predicted_index = model.predict(features)[0]
        predicted_label = encoder.inverse_transform([predicted_index])[0]

        # Threshold-based recommendation
        threshold_label = threshold_recommendation(N, P, K, pH)

        # Recommendation texts
        recommendation_texts = {
            "Healthy": "Soil is good. Maintain current practices.",
            "Moderate": "Soil is okay. Consider adjusting fertilization and irrigation.",
            "Unhealthy": "Soil requires attention. Follow specific NPK/pH recommendations."
        }

        return jsonify({
            "model_prediction": predicted_label,
            "model_recommendation": recommendation_texts.get(predicted_label, "Unknown"),
            "threshold_recommendation": threshold_label,
            "threshold_text": recommendation_texts.get(threshold_label, "Unknown")
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
