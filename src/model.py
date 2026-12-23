from __future__ import annotations
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from .config import RANDOM_STATE, TEST_SIZE, MAX_FEATURES, N_ESTIMATORS, LABEL_MAP


def clean_text(value: str) -> str:
    value = str(value or "").lower()
    value = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", value)
    value = re.sub(r"[^a-z0-9@._$%!?\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def train_model(df: pd.DataFrame):
    work = df.copy()
    work["clean_text"] = work["text"].map(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        work["clean_text"], work["label"], test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=work["label"]
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2), stop_words="english", min_df=2, sublinear_tf=True)),
        ("classifier", RandomForestClassifier(n_estimators=N_ESTIMATORS, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=1))
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    labels = sorted(work["label"].unique().tolist())
    metrics = {
        "accuracy": accuracy_score(y_test, pred), "macro_precision": precision,
        "macro_recall": recall, "macro_f1": f1, "test_records": len(y_test),
        "labels": labels, "label_names": [LABEL_MAP.get(int(x), str(x)) for x in labels],
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "classification_report": classification_report(y_test, pred, labels=labels,
            target_names=[LABEL_MAP.get(int(x), str(x)) for x in labels], output_dict=True, zero_division=0)
    }
    return pipeline, metrics


def predict_email(model, text: str) -> dict:
    cleaned = clean_text(text)
    probabilities = model.predict_proba([cleaned])[0]
    classes = model.named_steps["classifier"].classes_
    ranked = sorted([(int(c), float(p)) for c, p in zip(classes, probabilities)], key=lambda x: x[1], reverse=True)
    top_label, top_probability = ranked[0]
    return {
        "label_id": top_label,
        "label": LABEL_MAP.get(top_label, "Unknown"),
        "confidence": top_probability,
        "probabilities": {LABEL_MAP.get(int(c), str(c)): float(p) for c, p in zip(classes, probabilities)}
    }
