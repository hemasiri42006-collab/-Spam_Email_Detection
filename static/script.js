from flask import Flask, render_template, request, jsonify

# ... load your model & vectorizer as usual ...

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("email_text") or data.get("message") or request.form.get("email_text", "")
    text = text.strip()

    if not text:
        return jsonify({"error": "Empty message"}), 400

    # Replace with your actual vectorizer and model variables
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = float(max(proba) * 100)

    is_spam = (pred == 1) or (str(pred).lower() == "spam")
    return jsonify({
        "is_spam": bool(is_spam),
        "prediction": "Spam" if is_spam else "Safe",
        "confidence": round(confidence, 1)
    })