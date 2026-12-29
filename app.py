
from flask import Flask, render_template, request, jsonify
import sys
import os
import logging

# ==========================================
# SPAMGUARD AI - FLASK APPLICATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Add src folder to Python path
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from predict import predict_message

app = Flask(__name__)

app.config["JSON_SORT_KEYS"] = False

logging.basicConfig(level=logging.INFO)


# ==========================================
# SAMPLE EMAILS
# ==========================================

SAMPLE_EMAILS = {
    "spam": (
        "Congratulations! You have won a FREE iPhone! "
        "Click here immediately to claim your prize. "
        "Limited offer! Claim your reward now!"
    ),

    "safe": (
        "Hi John, our meeting is scheduled for tomorrow "
        "at 10 AM. Please review the project documents "
        "before attending. Thank you."
    )
}


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template(
        "index.html",
        sample_emails=SAMPLE_EMAILS
    )


# ==========================================
# EMAIL PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Read incoming request
        data = request.get_json(silent=True)

        if not data:
            data = request.form

        # Accept different input field names
        message = data.get(
            "email",
            data.get(
                "message",
                data.get("email_text", "")
            )
        )

        # Validate email content
        if not isinstance(message, str) or not message.strip():
            return jsonify({
                "success": False,
                "error": "Please enter an email message."
            }), 400

        message = message.strip()

        # Run existing ML model
        result, spam_probability, ham_probability = predict_message(
            message
        )

        # Validate prediction
        if result is None:
            raise ValueError("Model returned an empty prediction.")

        spam_probability = float(spam_probability)
        ham_probability = float(ham_probability)

        # Validate probability values
        if not (
            0 <= spam_probability <= 100
            and 0 <= ham_probability <= 100
        ):
            raise ValueError("Invalid probability values returned by model.")

        # Normalize prediction label
        prediction = str(result).strip()

        is_spam = (
            prediction.lower() == "spam"
            or prediction.lower().startswith("spam ")
        )

        final_prediction = "Spam" if is_spam else "Safe"

        # Return prediction to frontend
        return jsonify({
            "success": True,
            "prediction": final_prediction,
            "spam_probability": round(spam_probability, 2),
            "ham_probability": round(ham_probability, 2),
            "confidence": round(
                spam_probability if is_spam else ham_probability,
                2
            ),
            "message": (
                "This email has been classified as spam."
                if is_spam
                else "This email has been classified as safe."
            )
        })

    except Exception as e:

        app.logger.exception("Email prediction failed")

        return jsonify({
            "success": False,
            "error": "Unable to analyze the email. Please check the prediction model."
        }), 500


# ==========================================
# SAMPLE EMAIL API
# ==========================================

@app.route("/samples", methods=["GET"])
def get_samples():

    return jsonify({
        "success": True,
        "samples": SAMPLE_EMAILS
    })


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "online",
        "application": "SpamGuard AI",
        "model": "Naive Bayes + TF-IDF"
    })


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("       SPAMGUARD AI SYSTEM ONLINE")
    print("=" * 50)
    print("Machine Learning: Naive Bayes")
    print("Feature Extraction: TF-IDF")
    print("Server: Flask")
    print("Homepage: http://127.0.0.1:5000")
    print("=" * 50)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
