# HealthTrack AI

HealthTrack AI is an educational Streamlit application that accepts symptom text and returns three possible condition labels using a machine-learning model trained on a small synthetic dataset.

> **Medical safety:** This is a software/ML demonstration only. It is not a medical device, diagnosis, or medical advice. The dataset is synthetic and the model is not clinically validated. Users should consult qualified healthcare professionals. Severe or emergency symptoms require urgent medical care.

## Features

- Symptom input form with required-field validation.
- TF-IDF text features and Logistic Regression classifier.
- Top-three model scores for the available mock condition classes.
- Graceful handling of blank and unrecognised input.
- Save and view reports using SQLite.
- Model evaluation using a stratified hold-out test set.

## Requirements

- Python 3.11 or 3.12 recommended.
- pip.

## Setup and run (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

For Command Prompt activation, use `venv\Scripts\activate.bat`.

## Model overview

The training script reads `data/symptoms.csv`, splits the examples into training and hold-out test sets using stratification, and trains a scikit-learn Pipeline:

1. `TfidfVectorizer(ngram_range=(1, 2))` converts symptom text into weighted unigram and bigram features.
2. `LogisticRegression` learns associations between those text features and the mock condition labels.
3. The script prints hold-out accuracy and a classification report, then saves the pipeline with Joblib in `models/symptom_model.joblib`.

The app loads that saved pipeline and displays the three largest class scores. These scores are not calibrated medical probabilities and should not be interpreted as a patient's actual chance of having a condition.

## Dataset

The CSV contains synthetic symptom phrases and mock condition labels. It is intentionally small and designed only to demonstrate an end-to-end ML workflow. It must not be used for clinical decisions. The test split is drawn from the same synthetic dataset, so evaluation does not establish real-world medical performance.

## Example

Input:

```text
fever, headache, body aches
```

Output:

- Three possible mock condition labels.
- A model confidence score for each label.

Exact scores depend on the trained model and dataset.

Blank input displays: `Please enter at least one symptom`.

Input with no recognisable mock-dataset symptom terms displays: `Unable to predict conditions at this time`.

## Save reports

Select **Save these results** below the predictions. Reports are stored locally in `healthtrack.db` using SQLite. This demo does not implement authentication or multi-user privacy controls, so do not enter real personal or medical information.

## Tests

Train the model first, then run:

```powershell
python -m unittest discover -s tests -v
```

## Project structure

```text
HealthTrack-AI/
├── app.py
├── train_model.py
├── predictor.py
├── database.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── symptoms.csv
├── models/
└── tests/
    └── test_app.py
```

## Key design decisions

- Streamlit keeps the UI small and quick to build for a time-boxed prototype.
- TF-IDF and Logistic Regression are lightweight, explainable baseline methods for text classification.
- A scikit-learn Pipeline keeps preprocessing and classification together and avoids training/inference preprocessing drift.
- SQLite provides simple local persistence without a separate database server.
- The model and dataset are deliberately described as synthetic and non-clinical.

## AI usage

Disclose the tools actually used when completing this project. Example wording (edit to match your real work):

- **ChatGPT:** Used for planning, explanations, code review suggestions, and debugging assistance.
- **Human verification:** I reviewed and ran the code, checked the input validation and error paths, trained the model, ran the tests, and verified the UI and SQLite save flow. I corrected any issues found during testing.

Do not claim verification steps that you did not personally complete.
