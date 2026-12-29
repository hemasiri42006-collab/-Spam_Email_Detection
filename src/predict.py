
import joblib
from pathlib import Path
from preprocess import clean_text

# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model and vectorizer
model = joblib.load(BASE_DIR / "models" / "spam_model.pkl")
vectorizer = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")


def predict_message(message):
    cleaned_message = clean_text(message)

    message_tfidf = vectorizer.transform([cleaned_message])

    prediction = model.predict(message_tfidf)[0]
    probabilities = model.predict_proba(message_tfidf)[0]

    spam_probability = probabilities[1] * 100
    ham_probability = probabilities[0] * 100

    result = "SPAM" if prediction == 1 else "HAM"

    return result, spam_probability, ham_probability
