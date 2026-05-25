#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.io import write_json
from medreadmission.metrics import binary_metrics
from medreadmission.paths import METADATA_PATH, MODELS_DIR, RUNS_DIR
from medreadmission.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def parse_args():
    parser = argparse.ArgumentParser(description="Train a structured-feature baseline.")
    parser.add_argument("--metadata", default=str(METADATA_PATH))
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="structured_logreg")
    parser.add_argument("--max-iter", type=int, default=1000)
    return parser.parse_args()


def split_xy(df: pd.DataFrame, split: str, label: str):
    sub = df[df["split"] == split].copy()
    x = sub[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = sub[label].astype(int)
    return x, y


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.metadata)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )
    model = LogisticRegression(
        max_iter=args.max_iter,
        class_weight="balanced",
        solver="saga",
        n_jobs=-1,
    )
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    x_train, y_train = split_xy(df, "train", args.label)
    x_val, y_val = split_xy(df, "val", args.label)
    x_test, y_test = split_xy(df, "test", args.label)

    pipeline.fit(x_train, y_train)

    metrics = {
        "label": args.label,
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "val": binary_metrics(y_val, pipeline.predict_proba(x_val)[:, 1]),
        "test": binary_metrics(y_test, pipeline.predict_proba(x_test)[:, 1]),
    }

    run_dir = RUNS_DIR / args.run_name
    model_path = MODELS_DIR / f"{args.run_name}.joblib"
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    write_json(run_dir / "metrics.json", metrics)

    print(f"Saved model to {model_path}")
    print(f"Saved metrics to {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()

