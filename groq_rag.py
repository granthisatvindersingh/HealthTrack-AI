
"""Groq-based answer generation for the HealthTrack AI RAG system."""

import os
import streamlit as st

from dotenv import load_dotenv
from groq import Groq

from health_rag import retrieve_documents


load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"


def generate_rag_answer(question):
    """Retrieve relevant documents and generate a grounded answer."""

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Read API key from Streamlit Cloud Secrets first.
    # If unavailable, fall back to the local .env file.
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Groq API key is not configured.")

    # Step 1: Retrieve relevant documents.
    documents = retrieve_documents(question, top_k=3)

    if not documents:
        return {
            "answer": (
                "I could not find sufficiently relevant information "
                "in the current educational knowledge base. "
                "Please consult a qualified healthcare professional "
                "for guidance."
            ),
            "sources": []
        }

    # Step 2: Prepare grounded context.
    context_parts = []

    for index, document in enumerate(documents, start=1):
        context_parts.append(
            f"[{index}] {document['title']}\n"
            f"{document['text']}"
        )

    context = "\n\n".join(context_parts)

    # Step 3: Create Groq client.
    client = Groq(
        api_key=api_key,
        timeout=30.0,
        max_retries=1
    )

    # Step 4: Ask Groq to answer using retrieved context.
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an educational health information assistant. "
                    "Use only the supplied reference passages to answer "
                    "health-related factual questions. Do not diagnose, "
                    "confirm a condition, prescribe medicines, or recommend "
                    "personalized treatment. If the passages do not answer "
                    "the question, clearly say so. Never invent facts or "
                    "sources. Use citation numbers such as [1] and [2] "
                    "when referring to the supplied passages. Explain "
                    "that the information is educational, not medical advice."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Retrieved reference passages:\n{context}\n\n"
                    "Answer the question using the reference passages."
                )
            }
        ],
        temperature=0.2,
        max_completion_tokens=600
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("Groq returned an empty response.")

    # Step 5: Return the answer and its original sources.
    sources = [
        {
            "title": document["title"],
            "source": document["source"],
            "url": document["url"],
            "score": document["score"]
        }
        for document in documents
    ]

    return {
        "answer": answer,
        "sources": sources
    }
