"""
server.py — Flask API for Heart Disease Predictor
POST /predict  — disease probability + binary prediction
GET  /health    — health check
"""
from flask import Flask, request, jsonify
from pathlib import Path
import pickle
import sys

# ── project root on path ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from src.loader import load_data, clean_data
from src.models import HeartDiseaseClassifier

app = Flask(__name__)

MODEL_PATH = Path("models/heart_model.pkl")

# ── lazy-load / train model on startup ───────────────────────────────────────
def load_or_train_model():
    if MODEL_PATH.exists():
        print("[Server] Loading saved model from models/heart_model.pkl")
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    print("[Server] No saved model found — training now …")
    from src.pipeline import HeartDiseasePipeline
    pipeline = HeartDiseasePipeline()
    pipeline.run()
    classifier = pipeline.classifier
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(classifier, f)
    print(f"[Server] Model saved to {MODEL_PATH}")
    return classifier


_classifier = load_or_train_model()

# ── feature list (matches UCI dataset columns, excluding 'target') ───────────
FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


# ── routes ───────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Health check — confirms the service is running."""
    return jsonify({"status": "healthy", "service": "heart-disease-predictor"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict heart disease probability from patient features.

    Expected JSON body:
    {
        "age": 55, "sex": 1, "cp": 2, "trestbps": 130,
        "chol": 240, "fbs": 1, "restecg": 1, "thalach": 160,
        "exang": 0, "oldpeak": 2.5, "slope": 1, "ca": 1, "thal": 2
    }
    """
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Invalid JSON body"}), 400

    missing = [f for f in FEATURE_COLS if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        features = [[float(data[f]) for f in FEATURE_COLS]]
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Non-numeric value in features: {e}"}), 422

    # Scale features with the same scaler used at training time
    X_scaled = _classifier.scaler.transform(features)
    proba = _classifier.model.predict_proba(X_scaled)[0]

    # Binary prediction: class 1 (has disease) probability
    # If 5-class model: use class 1-4 vs 0
    if len(proba) == 2:
        disease_proba = float(proba[1])
    else:
        # Sum probabilities of disease classes (1-4)
        disease_proba = float(sum(proba[1:]))

    binary_pred = 1 if disease_proba >= 0.5 else 0
    label = "disease" if binary_pred == 1 else "no_disease"

    return jsonify({
        "prediction": binary_pred,
        "label": label,
        "probability": round(disease_proba, 4),
        "all_probabilities": {f"class_{i}": round(p, 4) for i, p in enumerate(proba)},
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)
