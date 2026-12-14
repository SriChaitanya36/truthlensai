
import pandas as pd
import re
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

print("TruthLensAI - Model Training")
print("Loading datasets...")

# Load datasets
fake = pd.read_csv(BASE_DIR / "dataset" / "Fake.csv")
real = pd.read_csv(BASE_DIR / "dataset" / "True.csv")

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine datasets
data = pd.concat([fake, real], ignore_index=True)

# Remove missing values
data = data.dropna(subset=["text"]).copy()

# Remove common source markers
data["text"] = data["text"].str.replace(
    r"(?i)^.{0,100}?\(Reuters\)\s*[-–—]?\s*",
    "",
    regex=True
)

# Remove empty and duplicate articles
data = data[data["text"].str.strip() != ""]
data = data.drop_duplicates(subset=["text"])

# Shuffle dataset
data = data.sample(frac=1, random_state=42)

print("Total articles:", len(data))

X = data["text"]
y = data["label"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("----------------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Fake", "Real"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save trained model
model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    model,
    model_dir / "truthlens_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/truthlens_model.pkl")
print("TruthLensAI training completed!")
