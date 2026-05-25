#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.io import write_json
from medreadmission.metrics import binary_metrics
from medreadmission.paths import FULL_DATA_PATH, MODELS_DIR, RUNS_DIR


csv.field_size_limit(sys.maxsize)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a streaming text baseline with HashingVectorizer.")
    parser.add_argument("--data", default=str(FULL_DATA_PATH))
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="text_hashing_sgd")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--n-features", type=int, default=2**20)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--max-eval-rows", type=int, default=None)
    return parser.parse_args()


def iter_split_batches(path: Path, split: str, label: str, batch_size: int):
    texts, labels = [], []
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["split"] != split:
                continue
            texts.append(row["text"])
            labels.append(int(row[label]))
            if len(texts) >= batch_size:
                yield texts, np.asarray(labels, dtype=np.int64)
                texts, labels = [], []
    if texts:
        yield texts, np.asarray(labels, dtype=np.int64)


def collect_scores(path: Path, split: str, label: str, vectorizer, classifier, batch_size: int, max_rows=None):
    y_true, y_score = [], []
    seen = 0
    for texts, labels in iter_split_batches(path, split, label, batch_size):
        if max_rows is not None and seen >= max_rows:
            break
        if max_rows is not None and seen + len(labels) > max_rows:
            keep = max_rows - seen
            texts = texts[:keep]
            labels = labels[:keep]
        x = vectorizer.transform(texts)
        score = expit(classifier.decision_function(x))
        y_true.extend(labels.tolist())
        y_score.extend(score.tolist())
        seen += len(labels)
    return np.asarray(y_true), np.asarray(y_score)


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    vectorizer = HashingVectorizer(
        n_features=args.n_features,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
        stop_words="english",
        ngram_range=(1, args.ngram_max),
    )
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=1e-5,
        l1_ratio=0.15,
        class_weight="balanced",
        random_state=2026,
    )

    classes = np.asarray([0, 1], dtype=np.int64)
    for epoch in range(args.epochs):
        rows = 0
        for texts, labels in iter_split_batches(data_path, "train", args.label, args.batch_size):
            x = vectorizer.transform(texts)
            classifier.partial_fit(x, labels, classes=classes)
            rows += len(labels)
        print(f"epoch={epoch + 1} train_rows={rows}")

    val_y, val_score = collect_scores(
        data_path, "val", args.label, vectorizer, classifier, args.batch_size, args.max_eval_rows
    )
    test_y, test_score = collect_scores(
        data_path, "test", args.label, vectorizer, classifier, args.batch_size, args.max_eval_rows
    )
    metrics = {
        "label": args.label,
        "model": "HashingVectorizer + SGDClassifier(log_loss)",
        "n_features": args.n_features,
        "ngram_range": [1, args.ngram_max],
        "epochs": args.epochs,
        "val": binary_metrics(val_y, val_score),
        "test": binary_metrics(test_y, test_score),
    }

    run_dir = RUNS_DIR / args.run_name
    model_path = MODELS_DIR / f"{args.run_name}.joblib"
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, model_path)
    write_json(run_dir / "metrics.json", metrics)

    print(f"Saved model to {model_path}")
    print(f"Saved metrics to {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()

