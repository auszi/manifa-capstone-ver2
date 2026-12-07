from pathlib import Path
from typing import Optional
import joblib
from langchain_core.tools import tool
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import pandas as pd

# Resolves to manifa-capstone/models/ from inside agents/tools.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# 1. Load NLP Artifacts
_VECTORIZER = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
_KMEANS = joblib.load(MODELS_DIR / "kmeans_model.joblib")
_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()

# 2. Load KPI Forecaster Bundle
_KPI_BUNDLE = joblib.load(MODELS_DIR / "kpi_forecaster.joblib")
_KPI_MODEL = _KPI_BUNDLE["model"]
_TARGET_KPIS = _KPI_BUNDLE["target_kpis"]
_TARGET_COLUMNS = _KPI_BUNDLE["target_columns"]
_FEATURE_COLUMNS = _KPI_BUNDLE["feature_columns"]
_HORIZON = _KPI_BUNDLE["horizon"]
_KPI_METRICS = _KPI_BUNDLE["metrics"]
_LATEST_BUFFER: pd.DataFrame = _KPI_BUNDLE["latest_feature_buffer"]


def _get_wordnet_pos(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def _clean_log(text: str) -> str:
    tokens = nltk.word_tokenize(str(text).lower())
    filtered = [w for w in tokens if w.isalnum() and w not in _STOP_WORDS]
    tagged = nltk.pos_tag(filtered)
    return " ".join(
        _LEMMATIZER.lemmatize(w, _get_wordnet_pos(t)) for w, t in tagged
    )


@tool
def classify_log_message(log_message: str) -> dict:
    """Classify a raw application log message into its trained K-Means incident cluster."""
    cleaned = _clean_log(log_message)
    vec = _VECTORIZER.transform([cleaned])
    cluster_id = int(_KMEANS.predict(vec)[0])
    return {
        "raw_log": log_message,
        "cleaned_tokens": cleaned,
        "cluster_id": cluster_id,
    }


