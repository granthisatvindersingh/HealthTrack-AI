# HealthTrack AI

HealthTrack AI is an educational health application built with Python and Streamlit. It combines a machine-learning symptom prediction system with an additional Retrieval-Augmented Generation (RAG) health education assistant.

The application accepts symptom descriptions and returns three possible condition labels with model confidence scores. It also provides an educational assistant that retrieves relevant information from a curated health knowledge base and generates responses using a Groq-hosted language model.

> **Medical Safety Disclaimer:** HealthTrack AI is a software and machine-learning demonstration only. It is not a medical device and does not provide medical diagnoses or treatment recommendations. Its machine-learning model uses a small synthetic dataset and has not been clinically validated. Predictions must not be used for medical decisions. Consult a qualified healthcare professional for medical concerns. Severe or emergency symptoms require urgent medical attention.
## Live Demo

**Try HealthTrack AI:** https://healthtrack-ai.streamlit.app/

The application is deployed using Streamlit Community Cloud. You can explore the machine-learning symptom prediction feature, view prediction results, save reports, and try the RAG-based health education assistant.

> **Note:** This is an educational demonstration using synthetic data. It is not a medical diagnostic tool and must not be used for medical decisions.

## Features

### Machine Learning Symptom Prediction
- Symptom input form with required-field validation.
- TF-IDF text feature extraction.
- Logistic Regression classification model.
- Top-three possible condition labels with model confidence scores.
- Graceful handling of blank and unrecognised input.
- Model training and evaluation using a stratified hold-out test set.

### RAG-Based Health Education Assistant
- Accepts general health education questions.
- Uses Sentence Transformers to generate text embeddings.
- Retrieves relevant information from a curated health knowledge base.
- Uses cosine similarity for document retrieval.
- Uses the Groq API to generate context-based educational responses.
- Displays the sources used to generate responses.

### Data Storage and Reliability
- SQLite database for saving and viewing prediction reports.
- Input validation and error handling.
- Reusable model pipeline saved with Joblib.
- Separate modules for prediction, database operations, retrieval, and language-model integration.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Machine learning | Scikit-learn |
| Text feature extraction | TF-IDF |
| Classification algorithm | Logistic Regression |
| Model serialization | Joblib |
| Database | SQLite |
| Text embeddings | Sentence Transformers |
| Similarity search | Cosine similarity |
| Language model API | Groq |
| Testing | Python unittest |

## Requirements

- Python 3.11 or 3.12 recommended.
- pip.
- A Groq API key for the RAG health education assistant.

The ML symptom prediction functionality does not require a Groq API key. The Groq key is needed for the RAG assistant.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HealthTrack-AI
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual public GitHub repository URL.

Alternatively, download the repository as a ZIP file and extract it.

### 2. Create a virtual environment

For Windows PowerShell:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

Replace the placeholder with your own Groq API key.

**Important:** Never upload `.env` or your API key to GitHub. The `.env` file should remain excluded through `.gitignore`.

If you are using Streamlit Community Cloud, configure the key through the application's Secrets settings:

```toml
GROQ_API_KEY = "your_actual_groq_api_key"
```

### 5. Train the machine-learning model

Run:

```powershell
python train_model.py
```

This trains the classifier, prints the evaluation results, and saves the trained model to:

```text
models/symptom_model.joblib
```

Run this step before starting the application if the model file is not already available.

### 6. Start the Streamlit application

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal, usually:

```text
http://localhost:8501
```

## Machine Learning Model Overview

The symptom prediction system uses a text-classification pipeline built with Scikit-learn.

### Training workflow

1. The training script loads synthetic symptom descriptions and their corresponding mock condition labels from `data/symptoms.csv`.
2. The dataset is divided into training and hold-out test sets using stratified splitting.
3. `TfidfVectorizer` converts symptom text into numerical features using unigrams and bigrams.
4. `LogisticRegression` learns patterns between the symptom features and mock condition labels.
5. The trained pipeline is evaluated using hold-out accuracy and a classification report.
6. Joblib saves the complete pipeline so that the application can reuse it without retraining every time.

### Prediction workflow

1. The user enters symptoms into the Streamlit interface.
2. The application validates the input.
3. The saved ML pipeline processes the symptom text.
4. The classifier produces scores for the available mock condition classes.
5. The application displays the three highest-scoring condition labels.

The displayed scores are model scores, not calibrated medical probabilities. They must not be interpreted as the actual likelihood that a patient has a particular condition.

## Dataset

The model is trained using a small synthetic dataset containing symptom descriptions and mock condition labels.

The dataset includes these categories:

- Common Cold
- Influenza-like Illness
- Migraine
- Allergic Rhinitis
- Gastroenteritis-like Illness
- Tension-Type Headache

The dataset is intended only to demonstrate an end-to-end machine-learning workflow.

The hold-out test set is drawn from the same synthetic dataset. Therefore, evaluation results do not establish real-world accuracy, clinical reliability, or medical usefulness.

## RAG Health Education Assistant

HealthTrack AI also includes a Retrieval-Augmented Generation pipeline as an additional feature.

Unlike the ML prediction component, which classifies symptom text into predefined mock condition categories, the RAG assistant answers general health education questions using retrieved information.

### RAG workflow

1. The user submits a health-related question.
2. Sentence Transformers, using `all-MiniLM-L6-v2`, converts the question into an embedding.
3. The system compares the question embedding with embeddings of documents in the curated knowledge base.
4. Cosine similarity is used to retrieve relevant information.
5. The retrieved passages are provided as context to a Groq-hosted language model.
6. The model generates an educational response based on the retrieved context.
7. The application displays the response and its supporting sources.

### Technologies used

- Sentence Transformers for text embeddings.
- `all-MiniLM-L6-v2` for semantic representation.
- Cosine similarity for retrieval.
- Groq API for language-model response generation.
- Curated health documents with source references.

The RAG assistant is an educational information feature. Retrieved information and generated responses may be incomplete or incorrect. It does not diagnose conditions or recommend treatment.

## Example Usage

### Symptom prediction

**Example input:**

```text
fever, headache, body aches
```

**Expected output:**

- Three possible mock condition labels.
- A model confidence score for each label.

Exact labels and scores depend on the trained model and dataset.

**Input validation:**

An empty submission displays:

```text
Please enter at least one symptom
```

Input that cannot be used to produce a prediction displays:

```text
Unable to predict conditions at this time
```

### RAG assistant

**Example question:**

```text
What are the common symptoms of the flu?
```

The assistant retrieves relevant health information and generates an educational response with supporting sources.

## Saving Prediction Reports

After receiving predictions, users can select **Save these results** to store a report.

- Reports are stored locally in an SQLite database.
- The default database file is `healthtrack.db`.
- Saved reports can be viewed through the application.

This demonstration does not implement authentication or multi-user privacy controls. Do not enter real personal or medical information.

## Testing

Train the model before running the tests:

```powershell
python train_model.py
```

Run the unit test suite:

```powershell
python -m unittest discover -s tests -v
```

The tests are intended to check the application's implemented functionality and error-handling behaviour.

## Project Structure

```text
HealthTrack-AI/
│
├── app.py
├── train_model.py
├── predictor.py
├── database.py
├── health_rag.py
├── groq_rag.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── symptoms.csv
│
├── models/
│   └── symptom_model.joblib
│
├── knowledge_base/
│   ├── __init__.py
│   └── health_documents.py
│
└── tests/
    └── test_app.py
```

## Key Design Decisions

- **Streamlit:** Selected to build an interactive web interface quickly without requiring a separate frontend framework.
- **TF-IDF:** Converts symptom descriptions into numerical text features suitable for traditional machine-learning classification.
- **Logistic Regression:** Provides a lightweight and interpretable baseline for a multi-class text-classification task.
- **Scikit-learn Pipeline:** Keeps text preprocessing and classification together, reducing the risk of differences between training and prediction.
- **SQLite:** Provides lightweight local persistence without requiring a separate database server.
- **Sentence Transformers:** Generates semantic embeddings for retrieving relevant health information.
- **Groq:** Provides access to a hosted language model for the additional RAG assistant.
- **Modular architecture:** Separates UI, prediction, database, retrieval, and language-model functionality to make the project easier to understand and maintain.

## Limitations and Future Improvements

### Current limitations

- The symptom dataset is small and synthetic.
- The model is not clinically validated.
- Model scores are not calibrated medical probabilities.
- The RAG knowledge base contains a limited collection of educational documents.
- Generated responses may contain inaccuracies.
- The local SQLite database does not provide authentication or multi-user privacy controls.

### Possible future improvements

- Expand the dataset using reliable, appropriately licensed sources.
- Evaluate the model on larger and more representative datasets.
- Improve validation and calibration of prediction scores.
- Expand the curated health knowledge base.
- Add stronger retrieval evaluation and document filtering.
- Implement user authentication and secure database access.
- Add more comprehensive automated tests and deployment monitoring.

## AI Usage

AI tools were used as development assistance during the creation of HealthTrack AI.

### Tools used

- **ChatGPT:** Used for project planning, understanding machine-learning and RAG concepts, implementation guidance, debugging assistance, code explanations, documentation, and presentation preparation.

### Areas where AI assistance was used

- Streamlit application development and interface improvements.
- Machine-learning workflow explanations and implementation guidance.
- Groq API and RAG integration guidance.
- Debugging and resolving development issues.
- README documentation and interview preparation.

### Verification and modifications

- Trained the machine-learning model using the synthetic dataset.
- Tested the Groq API connection and RAG response generation.
- Ran the application locally during development.
- Reviewed and adjusted implementation based on errors encountered during development.

The developer reviewed and tested the implementation during development. AI assistance was used as a development aid, and the project's limitations are documented above.
