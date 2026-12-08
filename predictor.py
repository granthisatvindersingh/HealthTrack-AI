"""Load the trained model and return its three highest-scoring classes."""
from pathlib import Path
import re
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "symptom_model.joblib"

# Words that do not meaningfully identify a symptom.
BASIC_WORDS = {
    "i", "have", "has", "had", "the", "a", "an", "and", "or", "with",
    "of", "to", "my", "is", "am", "are", "feel", "feeling", "experiencing",
    "experiences", "me", "some", "also", "very", "been", "for", "on"
}

def meaningful_tokens(text):
    tokens = re.findall(r"[a-z]+", text.lower())
    return {token for token in tokens if token not in BASIC_WORDS and len(token) > 2}

def predict_conditions(symptoms, top_n=3):
    """Return top_n model classes; raise ValueError for unrecognised input."""
    if not isinstance(symptoms, str) or not symptoms.strip():
        raise ValueError("Please enter at least one symptom.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run train_model.py first.")

    model = joblib.load(MODEL_PATH)
    known_tokens = set(model.named_steps["tfidf"].vocabulary_.keys())
    user_tokens = meaningful_tokens(symptoms)
    if not user_tokens or not (user_tokens & known_tokens):
        raise ValueError("No recognisable symptoms were found in the mock dataset.")

    probabilities = model.predict_proba([symptoms])[0]
    classes = model.classes_
    ranked_indices = probabilities.argsort()[::-1][:min(top_n, len(classes))]

    results = [
        {
            "condition": str(classes[index]),
            "confidence": float(probabilities[index] * 100),
        }
        for index in ranked_indices
    ]
    if not results:
        raise RuntimeError("The model did not return any predictions.")
    return results
