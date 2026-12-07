from pathlib import Path
import joblib
from langchain_core.tools import tool
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

_RAG_BUNDLE = joblib.load(MODELS_DIR / "rag_retriever.joblib")
_RAG_VECTORIZER = _RAG_BUNDLE["vectorizer"]
_RAG_MATRIX = _RAG_BUNDLE["tfidf_matrix"]
_RAG_DOCS = _RAG_BUNDLE["documents"]


@tool
def search_incident_knowledge_base(query: str, top_k: int = 3) -> dict:
    """Retrieve the most relevant SRE runbooks and historical log cluster summaries
    using TF-IDF + cosine similarity. Pass symptoms, failing metrics, or error messages.
    """
    query_vec = _RAG_VECTORIZER.transform([query])
    scores = cosine_similarity(query_vec, _RAG_MATRIX).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    matches = []
    for idx in top_indices:
        doc = _RAG_DOCS[int(idx)]
        matches.append(
            {
                "doc_id": doc["doc_id"],
                "source_type": doc["source_type"],
                "title": doc["title"],
                "similarity_score": round(float(scores[idx]), 4),
                "content": doc["content"],
            }
        )

    return {"query": query, "top_matches": matches}
