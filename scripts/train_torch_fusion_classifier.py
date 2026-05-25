#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.io import write_json
from medreadmission.metrics import binary_metrics
from medreadmission.paths import MODELS_DIR, RUNS_DIR
from medreadmission.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


csv.field_size_limit(sys.maxsize)
TOKEN_RE = re.compile(r"[A-Za-z0-9_./+-]+")
PAD_ID = 0
UNK_ID = 1


class FusionReadmissionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        categorical_cardinalities: list[int],
        numeric_dim: int,
        text_embed_dim: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.text_embedding = nn.Embedding(vocab_size, text_embed_dim, padding_idx=PAD_ID)
        self.cat_embeddings = nn.ModuleList()
        cat_out_dim = 0
        for cardinality in categorical_cardinalities:
            dim = min(24, max(4, int(math.sqrt(cardinality)) + 1))
            self.cat_embeddings.append(nn.Embedding(cardinality, dim, padding_idx=0))
            cat_out_dim += dim

        self.numeric_encoder = nn.Sequential(
            nn.LayerNorm(numeric_dim),
            nn.Linear(numeric_dim, 32),
            nn.GELU(),
        )
        in_dim = text_embed_dim + cat_out_dim + 32
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, input_ids: torch.Tensor, numeric: torch.Tensor, categorical: torch.Tensor):
        mask = input_ids.ne(PAD_ID).unsqueeze(-1)
        embedded = self.text_embedding(input_ids)
        text_pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        cat_parts = [
            emb(categorical[:, idx])
            for idx, emb in enumerate(self.cat_embeddings)
        ]
        cat_pooled = torch.cat(cat_parts, dim=1) if cat_parts else torch.empty((input_ids.size(0), 0), device=input_ids.device)
        numeric_repr = self.numeric_encoder(numeric)
        features = torch.cat([text_pooled, numeric_repr, cat_pooled], dim=1)
        return self.classifier(features).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CUDA text + structured fusion model.")
    parser.add_argument("--text-data", default="data/processed/readmission_notes_text_128w.csv.gz")
    parser.add_argument("--metadata", default="data/processed/readmission_notes_metadata.csv")
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="torch_fusion_128w")
    parser.add_argument("--max-vocab", type=int, default=60000)
    parser.add_argument("--min-cat-count", type=int, default=20)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--text-embed-dim", type=int, default=160)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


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


def build_vocab(text_path: Path, max_vocab: int, label: str):
    counts = Counter()
    train_rows = 0
    train_pos = 0
    for row in iter_text_rows(text_path):
        if row["split"] != "train":
            continue
        counts.update(tokenize(row["text"]))
        train_rows += 1
        train_pos += int(row[label])
    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    for token, _ in counts.most_common(max_vocab):
        vocab[token] = len(vocab)
    return vocab, train_rows, train_pos


def clean_category(value: str) -> str:
    value = (value or "").strip()
    return value if value else "<MISSING>"


def safe_float(value: str):
    try:
        if value == "":
            return np.nan
        return float(value)
    except ValueError:
        return np.nan


def build_structured_encoders(metadata: dict, min_cat_count: int):
    train_rows = [row for row in metadata.values() if row["split"] == "train"]

    numeric_matrix = []
    for row in train_rows:
        numeric_matrix.append([safe_float(row.get(col, "")) for col in NUMERIC_FEATURES])
    numeric_matrix = np.asarray(numeric_matrix, dtype=np.float32)
    medians = np.nanmedian(numeric_matrix, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    imputed = np.where(np.isnan(numeric_matrix), medians, numeric_matrix)
    means = imputed.mean(axis=0)
    stds = imputed.std(axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)

    cat_counts = {col: Counter() for col in CATEGORICAL_FEATURES}
    for row in train_rows:
        for col in CATEGORICAL_FEATURES:
            cat_counts[col][clean_category(row.get(col, ""))] += 1

    cat_maps = {}
    for col in CATEGORICAL_FEATURES:
        mapping = {"<PAD>": 0, "<UNK>": 1}
        for value, count in cat_counts[col].most_common():
            if count >= min_cat_count and value not in mapping:
                mapping[value] = len(mapping)
        cat_maps[col] = mapping

    return {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_medians": medians.tolist(),
        "numeric_means": means.tolist(),
        "numeric_stds": stds.tolist(),
        "categorical_maps": cat_maps,
    }


def encode_text(text: str, vocab: dict, max_len: int):
    ids = [vocab.get(token, UNK_ID) for token in tokenize(text)[:max_len]]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    return ids


def encode_numeric(row: dict, encoders: dict):
    values = np.asarray([safe_float(row.get(col, "")) for col in NUMERIC_FEATURES], dtype=np.float32)
    medians = np.asarray(encoders["numeric_medians"], dtype=np.float32)
    means = np.asarray(encoders["numeric_means"], dtype=np.float32)
    stds = np.asarray(encoders["numeric_stds"], dtype=np.float32)
    values = np.where(np.isnan(values), medians, values)
    return ((values - means) / stds).astype(np.float32)


def encode_categorical(row: dict, encoders: dict):
    ids = []
    for col in CATEGORICAL_FEATURES:
        mapping = encoders["categorical_maps"][col]
        ids.append(mapping.get(clean_category(row.get(col, "")), 1))
    return ids


def load_encoded_datasets(text_path: Path, metadata: dict, vocab: dict, encoders: dict, max_len: int, label: str):
    split_data = {
        split: {"text": [], "numeric": [], "categorical": [], "labels": []}
        for split in ["train", "val", "test"]
    }
    missing_metadata = 0
    for text_row in iter_text_rows(text_path):
        meta = metadata.get(text_row["hadm_id"])
        if meta is None:
            missing_metadata += 1
            continue
        split = text_row["split"]
        if split not in split_data:
            continue
        split_data[split]["text"].append(encode_text(text_row["text"], vocab, max_len))
        split_data[split]["numeric"].append(encode_numeric(meta, encoders))
        split_data[split]["categorical"].append(encode_categorical(meta, encoders))
        split_data[split]["labels"].append(int(text_row[label]))

    datasets = {}
    for split, payload in split_data.items():
        datasets[split] = TensorDataset(
            torch.tensor(np.asarray(payload["text"], dtype=np.int64), dtype=torch.long),
            torch.tensor(np.asarray(payload["numeric"], dtype=np.float32), dtype=torch.float32),
            torch.tensor(np.asarray(payload["categorical"], dtype=np.int64), dtype=torch.long),
            torch.tensor(np.asarray(payload["labels"], dtype=np.float32), dtype=torch.float32),
        )
    return datasets, missing_metadata


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_scores = [], []
    losses = []
    loss_fn = nn.BCEWithLogitsLoss()
    for input_ids, numeric, categorical, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        numeric = numeric.to(device, non_blocking=True)
        categorical = categorical.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(input_ids, numeric, categorical)
        losses.append(loss_fn(logits, labels).item())
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    metrics = binary_metrics(all_labels, all_scores)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    text_path = resolve_path(args.text_data)
    metadata_path = resolve_path(args.metadata)
    run_dir = RUNS_DIR / args.run_name
    model_dir = MODELS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)

    print("loading metadata...", flush=True)
    metadata = load_metadata(metadata_path)
    print(f"metadata_rows={len(metadata)}", flush=True)

    print("building text vocabulary...", flush=True)
    vocab, train_rows, train_pos = build_vocab(text_path, args.max_vocab, args.label)
    print(f"vocab_size={len(vocab)} train_rows={train_rows} train_pos={train_pos}", flush=True)

    print("building structured encoders...", flush=True)
    encoders = build_structured_encoders(metadata, args.min_cat_count)
    categorical_cardinalities = [
        len(encoders["categorical_maps"][col])
        for col in CATEGORICAL_FEATURES
    ]
    print(f"categorical_cardinalities={dict(zip(CATEGORICAL_FEATURES, categorical_cardinalities))}", flush=True)

    print("encoding datasets...", flush=True)
    datasets, missing_metadata = load_encoded_datasets(
        text_path=text_path,
        metadata=metadata,
        vocab=vocab,
        encoders=encoders,
        max_len=args.max_len,
        label=args.label,
    )
    print(
        "dataset_sizes="
        + json.dumps({split: len(ds) for split, ds in datasets.items()})
        + f" missing_metadata={missing_metadata}",
        flush=True,
    )

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets.items()
    }

    train_labels = datasets["train"].tensors[-1]
    pos = float(train_labels.sum().item())
    neg = float(len(train_labels) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)

    model = FusionReadmissionClassifier(
        vocab_size=len(vocab),
        categorical_cardinalities=categorical_cardinalities,
        numeric_dim=len(NUMERIC_FEATURES),
        text_embed_dim=args.text_embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auprc = -1.0
    best_record = None
    best_path = model_dir / "best_model.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, (input_ids, numeric, categorical, labels) in enumerate(loaders["train"], start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            numeric = numeric.to(device, non_blocking=True)
            categorical = categorical.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, numeric, categorical)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % 100 == 0:
                print(f"epoch={epoch} step={step} train_loss={np.mean(losses[-100:]):.4f}", flush=True)

        val_metrics = evaluate(model, loaders["val"], device)
        test_metrics = evaluate(model, loaders["test"], device)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val": val_metrics,
            "test": test_metrics,
        }
        history.append(record)
        write_json(run_dir / "history.json", {"history": history})
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if val_metrics.get("auprc", -1.0) > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            best_record = record
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "vocab_size": len(vocab),
                    "categorical_cardinalities": categorical_cardinalities,
                    "best_epoch": epoch,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                },
                best_path,
            )

    joblib.dump(vocab, model_dir / "vocab.joblib")
    joblib.dump(encoders, model_dir / "structured_encoders.joblib")
    summary = {
        "args": vars(args),
        "device": str(device),
        "vocab_size": len(vocab),
        "categorical_cardinalities": dict(zip(CATEGORICAL_FEATURES, categorical_cardinalities)),
        "best_val_auprc": best_val_auprc,
        "best": best_record,
        "final": history[-1],
        "best_model": str(best_path),
    }
    write_json(run_dir / "metrics.json", summary)
    print(f"saved_metrics={run_dir / 'metrics.json'}", flush=True)
    print(f"saved_model={best_path}", flush=True)


if __name__ == "__main__":
    main()

