"""Train and evaluate the educational symptom-condition classifier."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "symptoms.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "symptom_model.joblib"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Make sure data/symptoms.csv exists."
        )

    data = pd.read_csv(DATA_PATH)
    required_columns = {"symptoms", "condition"}
    if not required_columns.issubset(data.columns):
        raise ValueError("Dataset must contain 'symptoms' and 'condition' columns.")
    data = data.dropna(subset=["symptoms", "condition"])
    data["symptoms"] = data["symptoms"].astype(str).str.strip()
    data["condition"] = data["condition"].astype(str).str.strip()
    data = data[(data["symptoms"] != "") & (data["condition"] != "")]

    if data["condition"].nunique() < 3:
        raise ValueError("At least three condition classes are needed.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["symptoms"],
        data["condition"],
        test_size=0.25,
        random_state=42,
        stratify=data["condition"],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Hold-out test accuracy: {accuracy:.3f}")
    print("\nClassification report (mock dataset):")
    print(classification_report(y_test, predictions, zero_division=0))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved trained model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
