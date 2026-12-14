
from flask import Flask, render_template, request, jsonify
from pathlib import Path
import joblib
import os
import re

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 128 * 1024

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "truthlens_model.pkl"

# Load trained ML model
model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "success",
        "message": "TruthLensAI API is running",
        "model": "TF-IDF + Logistic Regression"
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid JSON request"
            }), 400

        text = data.get("text", "")

        if not isinstance(text, str):
            return jsonify({
                "error": "Invalid news text"
            }), 400

        text = text.strip()

        if len(text.split()) < 10:
            return jsonify({
                "error": "Enter at least 10 words for analysis"
            }), 400

        if len(text) > 20000:
            return jsonify({
                "error": "Maximum 20000 characters allowed"
            }), 400

        # Apply same source-marker cleaning as training
        cleaned_text = re.sub(
            r"(?i)^.{0,100}?\(Reuters\)\s*[-–—]?\s*",
            "",
            text
        )

        # Model prediction
        prediction = int(model.predict([cleaned_text])[0])

        probabilities = model.predict_proba(
            [cleaned_text]
        )[0]

        scores = dict(zip(model.classes_, probabilities))

        fake_probability = float(scores[0]) * 100
        real_probability = float(scores[1]) * 100

        confidence = max(
            fake_probability,
            real_probability
        )

        if prediction == 0:
            label = "Likely Fake"
            explanation = (
                "The article contains language patterns "
                "similar to fake news in the training dataset."
            )
        else:
            label = "Likely Real"
            explanation = (
                "The article contains language patterns "
                "similar to real news in the training dataset."
            )

        return jsonify({
            "status": "success",
            "prediction": label,
            "confidence": round(confidence, 2),
            "fake_probability": round(fake_probability, 2),
            "real_probability": round(real_probability, 2),
            "word_count": len(text.split()),
            "character_count": len(text),
            "explanation": explanation,
            "disclaimer": (
                "This is an ML-based prediction, "
                "not independent fact verification."
            )
        })

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "An internal error occurred"
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
