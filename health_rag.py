
"""Retrieval component for HealthTrack AI."""

import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

from knowledge_base.health_documents import DOCUMENTS


# Load the embedding model once and reuse it.
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# Convert all knowledge-base documents into embeddings.
@st.cache_resource
def load_document_embeddings():
    model = load_embedding_model()

    texts = [
        document["title"] + ". " + document["text"]
        for document in DOCUMENTS
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


def retrieve_documents(question, top_k=3, min_score=0.25):
    """Retrieve the most relevant educational documents."""

    if not question or not question.strip():
        return []

    model = load_embedding_model()
    document_embeddings = load_document_embeddings()

    question_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Cosine similarity: embeddings are already normalized.
    scores = np.dot(document_embeddings, question_embedding)

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    retrieved = []

    for index in ranked_indices:
        score = float(scores[index])

        if score < min_score:
            continue

        document = DOCUMENTS[int(index)].copy()
        document["score"] = score

        retrieved.append(document)

    return retrieved
