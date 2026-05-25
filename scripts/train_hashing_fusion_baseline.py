#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.io import write_json
from medreadmission.metrics import binary_metrics
from medreadmission.paths import MODELS_DIR, RUNS_DIR
from medreadmission.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


csv.field_size_limit(sys.maxsize)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a text-hashing + structured linear baseline.")
    parser.add_argument("--text-data", default="data/processed/readmission_notes_text_128w.csv.gz")
    parser.add_argument("--metadata", default="data/processed/readmission_notes_metadata.csv")
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="hashing_fusion_sgd_128w")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--n-features", type=int, default=2**20)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=3e-6)
    parser.add_argument("--l1-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def safe_float(value: str):
    try:
        if value == "":
            return np.nan
        return float(value)
    except ValueError:
        return np.nan


def clean_category(value: str):
    value = (value or "").strip()
    return value if value else "<MISSING>"


def iter_text_rows(path: Path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def load_metadata(path: Path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows[row["hadm_id"]] = row
    return rows


def build_numeric_stats(metadata: dict):
    train = [row for row in metadata.values() if row["split"] == "train"]
    mat = np.asarray(
        [[safe_float(row.get(col, "")) for col in NUMERIC_FEATURES] for row in train],
        dtype=np.float32,
    )
    medians = np.nanmedian(mat, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    imputed = np.where(np.isnan(mat), medians, mat)
    means = imputed.mean(axis=0)
    stds = imputed.std(axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    return medians, means, stds


def structured_dict(row: dict, medians, means, stds):
    features = {}
    for idx, col in enumerate(NUMERIC_FEATURES):
        value = safe_float(row.get(col, ""))
        if np.isnan(value):
            value = medians[idx]
        features[f"num:{col}"] = float((value - means[idx]) / stds[idx])
    for col in CATEGORICAL_FEATURES:
        features[f"cat:{col}={clean_category(row.get(col, ''))}"] = 1.0
    return features


def fit_structured_vectorizer(metadata: dict, medians, means, stds):
    train_dicts = [
        structured_dict(row, medians, means, stds)
        for row in metadata.values()
        if row["split"] == "train"
    ]
    vectorizer = DictVectorizer(sparse=True)
    vectorizer.fit(train_dicts)
    return vectorizer


def iter_batches(text_path: Path, metadata: dict, text_vectorizer, structured_vectorizer, medians, means, stds, split: str, label: str, batch_size: int):
    texts, structs, labels = [], [], []
    for text_row in iter_text_rows(text_path):
        if text_row["split"] != split:
            continue
        meta = metadata.get(text_row["hadm_id"])
        if meta is None:
            continue
        texts.append(text_row["text"])
        structs.append(structured_dict(meta, medians, means, stds))
        labels.append(int(text_row[label]))
        if len(texts) >= batch_size:
            x_text = text_vectorizer.transform(texts)
            x_struct = structured_vectorizer.transform(structs)
            yield hstack([x_text, x_struct], format="csr"), np.asarray(labels, dtype=np.int64)
            texts, structs, labels = [], [], []
    if texts:
        x_text = text_vectorizer.transform(texts)
        x_struct = structured_vectorizer.transform(structs)
        yield hstack([x_text, x_struct], format="csr"), np.asarray(labels, dtype=np.int64)


def collect_scores(text_path: Path, metadata: dict, text_vectorizer, structured_vectorizer, classifier, medians, means, stds, split: str, label: str, batch_size: int):
    y_true, y_score = [], []
    for x, y in iter_batches(text_path, metadata, text_vectorizer, structured_vectorizer, medians, means, stds, split, label, batch_size):
        y_true.extend(y.tolist())
        y_score.extend(expit(classifier.decision_function(x)).tolist())
    return np.asarray(y_true), np.asarray(y_score)


def main():
    args = parse_args()
    text_path = resolve_path(args.text_data)
    metadata_path = resolve_path(args.metadata)
    run_dir = RUNS_DIR / args.run_name
    model_path = MODELS_DIR / f"{args.run_name}.joblib"
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("loading metadata...", flush=True)
    metadata = load_metadata(metadata_path)
    medians, means, stds = build_numeric_stats(metadata)
    structured_vectorizer = fit_structured_vectorizer(metadata, medians, means, stds)
    print(f"metadata_rows={len(metadata)} structured_features={len(structured_vectorizer.feature_names_)}", flush=True)

    text_vectorizer = HashingVectorizer(
        n_features=args.n_features,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
        ngram_range=(1, args.ngram_max),
    )
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=args.alpha,
        l1_ratio=args.l1_ratio,
        random_state=args.seed,
        average=True,
    )

    train_pos = sum(int(row[args.label]) for row in iter_text_rows(text_path) if row["split"] == "train")
    train_total = sum(1 for row in iter_text_rows(text_path) if row["split"] == "train")
    pos_weight = (train_total - train_pos) / max(train_pos, 1)
    classes = np.asarray([0, 1], dtype=np.int64)
    print(f"train_rows={train_total} train_pos={train_pos} pos_weight={pos_weight:.4f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        rows = 0
        for x, y in iter_batches(text_path, metadata, text_vectorizer, structured_vectorizer, medians, means, stds, "train", args.label, args.batch_size):
            weights = np.where(y == 1, pos_weight, 1.0)
            classifier.partial_fit(x, y, classes=classes, sample_weight=weights)
            rows += len(y)
        val_y, val_score = collect_scores(
            text_path, metadata, text_vectorizer, structured_vectorizer, classifier,
            medians, means, stds, "val", args.label, args.batch_size
        )
        test_y, test_score = collect_scores(
            text_path, metadata, text_vectorizer, structured_vectorizer, classifier,
            medians, means, stds, "test", args.label, args.batch_size
        )
        record = {
            "epoch": epoch,
            "train_rows": rows,
            "val": binary_metrics(val_y, val_score),
            "test": binary_metrics(test_y, test_score),
        }
        print(record, flush=True)
        write_json(run_dir / "latest_metrics.json", record)

    metrics = {
        "args": vars(args),
        "text_features": args.n_features,
        "structured_features": len(structured_vectorizer.feature_names_),
        "final": record,
    }
    write_json(run_dir / "metrics.json", metrics)
    joblib.dump(
        {
            "text_vectorizer": text_vectorizer,
            "structured_vectorizer": structured_vectorizer,
            "classifier": classifier,
            "numeric_medians": medians,
            "numeric_means": means,
            "numeric_stds": stds,
        },
        model_path,
    )
    print(f"saved_metrics={run_dir / 'metrics.json'}", flush=True)
    print(f"saved_model={model_path}", flush=True)


if __name__ == "__main__":
    main()

