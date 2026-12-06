"""
Standalone baseline training script for multi-label toxic comment classification.
Trains a TF-IDF + Logistic Regression (One-vs-Rest) baseline and saves metrics.
"""

import argparse
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

TARGET_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


def basic_clean(text: str) -> str:
    """Lowercase text and collapse repeated whitespace."""
    if pd.isna(text):
        return ""
    cleaned = str(text).lower()
    return re.sub(r"\s+", " ", cleaned).strip()


def train_and_evaluate(
    data_path: Path,
    output_dir: Path,
    max_features: int = 50000,
    test_size: float = 0.2,
    val_size: float = 0.125,
    random_seed: int = 42,
) -> dict:
    """Train TF-IDF + Logistic Regression baseline and persist test metrics."""
    df = pd.read_csv(data_path)

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_seed,
        stratify=df["toxic"],
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=random_seed,
        stratify=train_val_df["toxic"],
    )

    x_train = [basic_clean(t) for t in train_df["comment_text"].values]
    y_train = train_df[TARGET_COLUMNS].values

    x_val = [basic_clean(t) for t in val_df["comment_text"].values]
    y_val = val_df[TARGET_COLUMNS].values

    x_test = [basic_clean(t) for t in test_df["comment_text"].values]
    y_test = test_df[TARGET_COLUMNS].values

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        strip_accents="unicode",
    )

    start_time = time.time()
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_val_tfidf = vectorizer.transform(x_val)
    x_test_tfidf = vectorizer.transform(x_test)

    classifier = OneVsRestClassifier(
        LogisticRegression(
            C=4.0,
            solver="saga",
            max_iter=100,
            random_state=random_seed,
            n_jobs=-1,
        ),
        n_jobs=1,
    )
    classifier.fit(x_train_tfidf, y_train)
    training_time = time.time() - start_time

    y_val_pred = classifier.predict(x_val_tfidf)
    y_test_pred = classifier.predict(x_test_tfidf)

    per_label_f1_test = f1_score(y_test, y_test_pred, average=None, zero_division=0)
    results = {
        "model": "Baseline (TF-IDF + Logistic Regression)",
        "train_samples": len(x_train),
        "val_samples": len(x_val),
        "test_samples": len(x_test),
        "training_time_minutes": training_time / 60.0,
        "val_macro_f1": f1_score(y_val, y_val_pred, average="macro", zero_division=0),
        "val_micro_f1": f1_score(y_val, y_val_pred, average="micro", zero_division=0),
        "test_macro_f1": f1_score(y_test, y_test_pred, average="macro", zero_division=0),
        "test_micro_f1": f1_score(y_test, y_test_pred, average="micro", zero_division=0),
        "test_weighted_f1": f1_score(y_test, y_test_pred, average="weighted", zero_division=0),
    }
    for label, score in zip(TARGET_COLUMNS, per_label_f1_test):
        results[f"test_f1_{label}"] = float(score)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([results]).to_csv(output_dir / "baseline_metrics.csv", index=False)

    print(
        f"Baseline evaluation complete | "
        f"Macro F1: {results['test_macro_f1']:.4f} | "
        f"Micro F1: {results['test_micro_f1']:.4f}"
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        data_path=args.data_path,
        output_dir=args.output_dir,
        max_features=args.max_features,
        random_seed=args.random_seed,
    )
