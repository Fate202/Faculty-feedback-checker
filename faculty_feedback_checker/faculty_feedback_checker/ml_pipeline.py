"""Train and run the persisted TF-IDF sentiment classifier."""
import json
import math
import os
import re
import unicodedata
from collections import Counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_FILE = "sentiment_pipeline.joblib"
METRICS_FILE = "evaluation.json"
LABELS = ("negative", "neutral", "positive")


def clean_text(text):
    """Normalize feedback consistently before vectorization."""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    normalized = re.sub(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w-]+\.[\w.-]+", " ", normalized)
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _training_rows(rows):
    deduplicated = {}
    for row in rows:
        text = clean_text(row["comment"])
        label = str(row["sentiment_label"]).lower()
        if text and label in LABELS:
            deduplicated.setdefault(text, label)
    return list(deduplicated.items())


def _metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "labels": list(LABELS),
        "test_size": len(y_true),
    }


def train_and_evaluate(rows, model_dir=MODEL_DIR):
    """Evaluate on a stratified holdout, then fit the application model on all rows."""
    examples = _training_rows(rows)
    counts = Counter(label for _, label in examples)
    if any(counts[label] < 2 for label in LABELS):
        raise ValueError("At least two unique, labeled comments per sentiment are required.")

    texts, labels = zip(*examples)
    test_count = max(len(LABELS), math.ceil(len(texts) * 0.25))
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        list(texts), list(labels), test_size=test_count, random_state=42,
        stratify=list(labels))

    results = {}
    for name, estimator in (
        ("logistic_regression", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                   random_state=42)),
        ("multinomial_naive_bayes", MultinomialNB(alpha=0.6)),
    ):
        vectorizer = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", stop_words="english",
            ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
        train_features = vectorizer.fit_transform(train_texts)
        estimator.fit(train_features, train_labels)
        results[name] = _metrics(test_labels, estimator.predict(
            vectorizer.transform(test_texts)))

    final_vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", stop_words="english",
        ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    final_features = final_vectorizer.fit_transform(texts)
    final_model = LogisticRegression(max_iter=1000, class_weight="balanced",
                                     random_state=42)
    final_model.fit(final_features, labels)

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump({"vectorizer": final_vectorizer, "model": final_model,
                 "labels": list(LABELS)}, os.path.join(model_dir, MODEL_FILE))
    report = {
        "application_model": "Logistic Regression",
        "evaluation_method": "stratified 75/25 holdout; vectorizer fit on training split only",
        "label_source": "Existing stored sentiment labels; historical labels may be rule-generated, so metrics measure agreement, not human-validated accuracy.",
        "unique_examples": len(examples),
        "class_counts": {label: counts[label] for label in LABELS},
        "models": results,
    }
    with open(os.path.join(model_dir, METRICS_FILE), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def load_model(model_dir=MODEL_DIR):
    path = os.path.join(model_dir, MODEL_FILE)
    if os.path.isfile(path):
        return joblib.load(path)
    legacy_path = os.path.join(model_dir, "sentiment_model.joblib")
    if not os.path.isfile(legacy_path):
        return None
    legacy_pipeline = joblib.load(legacy_path)
    classifier = getattr(legacy_pipeline, "named_steps", {}).get("classifier")
    vectorizer = getattr(legacy_pipeline, "named_steps", {}).get("tfidf")
    if (classifier is None or vectorizer is None or not hasattr(legacy_pipeline, "predict_proba")
            or set(map(str, getattr(classifier, "classes_", ()))) != set(LABELS)):
        return None
    return {"pipeline": legacy_pipeline, "model": classifier, "vectorizer": vectorizer,
            "labels": list(LABELS), "legacy_pipeline": True}


def predict_sentiment(text, pipeline=None):
    """Return the strongest model class and its estimated class probability."""
    normalized = clean_text(text)
    if not normalized:
        return None
    pipeline = pipeline if pipeline is not None else load_model()
    if pipeline is None:
        return None
    if pipeline.get("legacy_pipeline"):
        probabilities = pipeline["pipeline"].predict_proba([normalized])[0]
        classes = pipeline["pipeline"].classes_
    else:
        features = pipeline["vectorizer"].transform([normalized])
        probabilities = pipeline["model"].predict_proba(features)[0]
        classes = pipeline["model"].classes_
    best_index = int(probabilities.argmax())
    return {
        "label": str(classes[best_index]),
        "confidence": round(float(probabilities[best_index]), 4),
        "probabilities": {
            str(label): round(float(probability), 4)
            for label, probability in zip(classes, probabilities)
        },
    }