from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocess import clean_text


# =========================================================
# PROJECT PATHS
# =========================================================

# Project root = SPAM_EMAIL_DETECTION
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "spam.csv"
MODELS_DIR = BASE_DIR / "models"

# Create models folder if it doesn't exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. LOAD DATASET
# =========================================================

print("\nLoading dataset...")

print(f"Dataset path: {DATASET_PATH}")

df = pd.read_csv(
    DATASET_PATH,
    encoding="latin-1"
)

print("\nOriginal columns:")
print(df.columns.tolist())

print("\nOriginal shape:")
print(df.shape)


# =========================================================
# 2. SELECT REQUIRED COLUMNS
# =========================================================

# The SMS Spam Collection normally contains:
# First column  = label
# Second column = message
#
# Some versions contain additional empty columns.
# We only need the first two.

df = df.iloc[:, :2].copy()

df.columns = ["label", "message"]


# =========================================================
# 3. REMOVE MISSING VALUES
# =========================================================

df.dropna(
    subset=["label", "message"],
    inplace=True
)


# =========================================================
# 4. REMOVE DUPLICATES
# =========================================================

df.drop_duplicates(
    subset=["label", "message"],
    inplace=True
)


print("\nCleaned dataset shape:")
print(df.shape)


# =========================================================
# 5. DISPLAY CLASS DISTRIBUTION
# =========================================================

print("\nClass distribution:")
print(df["label"].value_counts())


# =========================================================
# 6. CONVERT LABELS
# =========================================================

df["label"] = df["label"].str.lower().map({
    "ham": 0,
    "spam": 1
})


# Remove rows with unknown labels
df.dropna(
    subset=["label"],
    inplace=True
)

df["label"] = df["label"].astype(int)


# =========================================================
# 7. CLEAN TEXT
# =========================================================

print("\nCleaning messages...")

df["clean_message"] = df["message"].apply(clean_text)


# =========================================================
# 8. INPUT AND OUTPUT
# =========================================================

X = df["clean_message"]
y = df["label"]


# =========================================================
# 9. TRAIN / TEST SPLIT
# =========================================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# =========================================================
# 10. TF-IDF FEATURE EXTRACTION
# =========================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("TF-IDF training shape:", X_train_tfidf.shape)
print("TF-IDF testing shape:", X_test_tfidf.shape)


# =========================================================
# 11. TRAIN NAIVE BAYES MODEL
# =========================================================

print("\nTraining Naive Bayes model...")

model = MultinomialNB()

model.fit(
    X_train_tfidf,
    y_train
)


# =========================================================
# 12. PREDICTION
# =========================================================

print("\nMaking predictions...")

y_pred = model.predict(X_test_tfidf)


# =========================================================
# 13. MODEL EVALUATION
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n")
print("=" * 60)
print("                 MODEL RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"],
        digits=4
    )
)

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


# =========================================================
# 14. SAVE TRAINED MODEL
# =========================================================

model_path = MODELS_DIR / "spam_model.pkl"
vectorizer_path = MODELS_DIR / "tfidf_vectorizer.pkl"

print("\nSaving trained model...")

joblib.dump(
    model,
    model_path
)

print("Saving TF-IDF vectorizer...")

joblib.dump(
    vectorizer,
    vectorizer_path
)


# =========================================================
# 15. VERIFY SAVED FILES
# =========================================================

print("\n")
print("=" * 60)
print("          MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nModel:")
print(model_path)

print("\nVectorizer:")
print(vectorizer_path)

print("\nModel file size:", model_path.stat().st_size, "bytes")
print("Vectorizer file size:", vectorizer_path.stat().st_size, "bytes")

print("\nTraining completed successfully!")