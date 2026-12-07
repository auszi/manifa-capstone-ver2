from pathlib import Path
import joblib
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def setup_nltk() -> None:
    resources = [
        "punkt",
        "punkt_tab",
        "omw-1.4",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
        "stopwords",
        "wordnet",
    ]
    for resource in resources:
        nltk.download(resource, quiet=True)


def get_wordnet_pos(treebank_tag: str) -> str:
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("N"):
        return wordnet.NOUN
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_nltk(
    text: str, stop_words_set: set, lemmatizer: WordNetLemmatizer
) -> str:
    tokens = nltk.word_tokenize(str(text).lower())

    filtered_tokens = [
        word for word in tokens if word.isalnum() and word not in stop_words_set
    ]

    tagged = nltk.pos_tag(filtered_tokens)

    lemmas = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in tagged
    ]

    return " ".join(lemmas)


def main() -> None:
    # Points directly to: C:\Users\AusM\Desktop\manifa-capstone1-ver2\manifa-capstone
    project_root = Path(__file__).resolve().parent

    processed_data_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"

    processed_data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    input_csv = processed_data_dir / "processed_logs.csv"
    if not input_csv.exists():
        raise FileNotFoundError(
            f"Input dataset not found at: {input_csv}\n"
            "Run 'py data_preprocessing.py' first to generate it."
        )

    setup_nltk()
    stop_words_set = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    dataset = pd.read_csv(input_csv)

    raw_logs = dataset["log_message"].fillna("").astype(str)
    dataset["word_tokens"] = raw_logs.apply(nltk.word_tokenize)
    dataset["sentences"] = raw_logs.apply(nltk.sent_tokenize)
    dataset["clean_log"] = raw_logs.apply(
        lambda text: preprocess_nltk(text, stop_words_set, lemmatizer)
    )

    vectorizer = TfidfVectorizer(max_features=1000)
    tfidf_matrix = vectorizer.fit_transform(dataset["clean_log"])

    num_clusters = 5
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto")
    dataset["cluster"] = kmeans.fit_predict(tfidf_matrix)

    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(kmeans, models_dir / "kmeans_model.joblib")

    dataset.to_csv(processed_data_dir / "clustered_logs.csv", index=False)
    joblib.dump(dataset, processed_data_dir / "clustered_logs.joblib")

    print("NLP training complete:")
    print(f"  Input  <- {input_csv}")
    print(f"  Models -> {models_dir}")
    print(f"  Data   -> {processed_data_dir}")
    print(dataset[["log_message", "cluster"]].head())


if __name__ == "__main__":
    main()
