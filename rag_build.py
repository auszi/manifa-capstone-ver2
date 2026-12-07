import json
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def find_runbook_file(raw_dir: Path) -> Path:
    """Locate the runbook text file inside data/raw/."""
    # Check common filenames first, then any .txt / .md file in data/raw/
    candidates = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".text"}
    ]
    if not candidates:
        found_all = [p.name for p in raw_dir.iterdir() if p.is_file()]
        raise FileNotFoundError(
            f"No .txt or .md runbook file found in {raw_dir}.\n"
            f"Files currently in {raw_dir}: {found_all}"
        )

    # Prefer a file with 'runbook' in its name if multiple text files exist
    for path in candidates:
        if "runbook" in path.stem.lower():
            return path
    return candidates[0]


def parse_runbook_sections(runbook_path: Path) -> list[dict]:
    """Parse TITLE: / CONTENT: blocks separated by '====' lines into individual documents."""
    raw_text = runbook_path.read_text(encoding="utf-8", errors="replace").strip()

    # Split on horizontal separator lines (e.g., ====...====)
    blocks = [
        b.strip()
        for b in re.split(r"\n?={10,}\n?", raw_text)
        if b.strip()
    ]

    docs = []
    for idx, block in enumerate(blocks):
        title_match = re.search(
            r"^TITLE:\s*(.+)$", block, flags=re.IGNORECASE | re.MULTILINE
        )
        content_match = re.search(
            r"CONTENT:\s*(.+)$", block, flags=re.IGNORECASE | re.DOTALL
        )

        title = (
            title_match.group(1).strip()
            if title_match
            else f"{runbook_path.stem} Section {idx + 1}"
        )
        content = (
            content_match.group(1).strip() if content_match else block.strip()
        )

        docs.append(
            {
                "doc_id": f"runbook::{runbook_path.name}::{idx}",
                "source_type": "runbook",
                "title": title,
                "source_file": runbook_path.name,
                "content": content,
            }
        )

    if not docs:
        raise ValueError(f"Parsed 0 runbook sections from {runbook_path}.")

    return docs


def load_clustered_log_documents(clustered_logs_path: Path) -> list[dict]:
    """Convert clustered_logs.csv into searchable cluster summary & sample documents."""
    if not clustered_logs_path.exists():
        raise FileNotFoundError(
            f"Missing {clustered_logs_path}. Run 'py nlp_train.py' first."
        )

    df = pd.read_csv(clustered_logs_path)
    if "cluster" not in df.columns or "log_message" not in df.columns:
        raise ValueError(
            "clustered_logs.csv must contain 'cluster' and 'log_message' columns."
        )

    sev_col = "severity" if "severity" in df.columns else "log_level"
    docs = []

    for cluster_id, group in df.groupby("cluster"):
        total_count = len(group)
        sev_breakdown = (
            group[sev_col].value_counts().to_dict()
            if sev_col in group.columns
            else {}
        )
        top_messages = (
            group["log_message"]
            .dropna()
            .astype(str)
            .value_counts()
            .head(8)
            .index.tolist()
        )
        clean_terms = (
            group["clean_log"]
            .dropna()
            .astype(str)
            .value_counts()
            .head(8)
            .index.tolist()
            if "clean_log" in group.columns
            else []
        )

        summary_text = (
            f"Historical Log Cluster {cluster_id} (Total occurrences: {total_count}). "
            f"Severity breakdown: {sev_breakdown}. "
            f"Key normalized terms: {' | '.join(clean_terms)}. "
            f"Representative raw log messages: {' || '.join(top_messages)}"
        )

        docs.append(
            {
                "doc_id": f"log_cluster::{int(cluster_id)}",
                "source_type": "clustered_logs",
                "title": f"Log Cluster {int(cluster_id)} ({total_count} events)",
                "source_file": clustered_logs_path.name,
                "cluster_id": int(cluster_id),
                "event_count": int(total_count),
                "severity_breakdown": sev_breakdown,
                "content": summary_text,
            }
        )

    return docs


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    runbook_path = find_runbook_file(raw_dir)
    clustered_logs_path = processed_dir / "clustered_logs.csv"

    print(f"1. Parsing runbook sections from {runbook_path}...")
    runbook_docs = parse_runbook_sections(runbook_path)
    for rb in runbook_docs:
        print(f"     - {rb['title']}")

    print(f"\n2. Loading clustered log summaries from {clustered_logs_path}...")
    cluster_docs = load_clustered_log_documents(clustered_logs_path)

    all_docs = runbook_docs + cluster_docs
    corpus = [f"{d['title']}\n{d['content']}" for d in all_docs]

    print(
        f"\n3. Fitting TF-IDF + Cosine Similarity index ({len(runbook_docs)} runbooks + {len(cluster_docs)} log clusters = {len(all_docs)} docs)..."
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # 4. Sanity Retrieval Check
    sample_query = "database connection pool exhausted NEFT failure"
    query_vec = vectorizer.transform([sample_query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:3]

    print(f"\n--- Sample RAG Retrieval Check ('{sample_query}') ---")
    for rank, idx in enumerate(top_indices, start=1):
        doc = all_docs[idx]
        print(
            f"  {rank}. [{doc['source_type']}] {doc['title']} | cosine_score={scores[idx]:.4f}"
        )

    # 5. Save Self-Contained RAG Retriever Bundle
    rag_bundle = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "documents": all_docs,
    }
    bundle_path = models_dir / "rag_retriever.joblib"
    joblib.dump(rag_bundle, bundle_path)

    meta_path = models_dir / "rag_retriever_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "retrieval_method": "TF-IDF + Cosine Similarity",
                "runbook_source": runbook_path.name,
                "num_documents": len(all_docs),
                "num_runbooks": len(runbook_docs),
                "num_log_clusters": len(cluster_docs),
                "vocab_size": len(vectorizer.vocabulary_),
                "document_ids": [d["doc_id"] for d in all_docs],
            },
            f,
            indent=2,
        )

    print("\nSaved RAG retrieval artifacts:")
    print(f"  Retriever bundle -> {bundle_path}")
    print(f"  Metadata         -> {meta_path}")


if __name__ == "__main__":
    main()
