#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from collections import Counter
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


csv.field_size_limit(sys.maxsize)
TOKEN_RE = re.compile(r"[A-Za-z0-9_./+-]+")
PAD_ID = 0
UNK_ID = 1


class MeanPoolTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids.ne(PAD_ID).unsqueeze(-1)
        embedded = self.embedding(input_ids)
        pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.classifier(pooled).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CUDA PyTorch text classifier.")
    parser.add_argument("--data", default="data/processed/readmission_notes_text_128w.csv.gz")
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="torch_text_meanpool_128w")
    parser.add_argument("--max-vocab", type=int, default=50000)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def iter_rows(path: Path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def build_vocab(path: Path, max_vocab: int):
    counts = Counter()
    rows = 0
    positives = 0
    for row in iter_rows(path):
        if row["split"] != "train":
            continue
        counts.update(tokenize(row["text"]))
        positives += int(row["readmit_30d"])
        rows += 1
    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    for token, _ in counts.most_common(max_vocab):
        vocab[token] = len(vocab)
    return vocab, rows, positives


def encode(text: str, vocab: dict, max_len: int):
    ids = [vocab.get(token, UNK_ID) for token in tokenize(text)[:max_len]]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    return ids


def load_encoded_data(path: Path, vocab: dict, max_len: int, label: str):
    xs = {"train": [], "val": [], "test": []}
    ys = {"train": [], "val": [], "test": []}
    for row in iter_rows(path):
        split = row["split"]
        if split not in xs:
            continue
        xs[split].append(encode(row["text"], vocab, max_len))
        ys[split].append(int(row[label]))

    out = {}
    for split in xs:
        x = torch.tensor(np.asarray(xs[split], dtype=np.int64), dtype=torch.long)
        y = torch.tensor(np.asarray(ys[split], dtype=np.float32), dtype=torch.float32)
        out[split] = TensorDataset(x, y)
    return out


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_scores = [], []
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for input_ids, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(input_ids)
        loss = loss_fn(logits, labels)
        losses.append(loss.item())
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    metrics = binary_metrics(all_labels, all_scores)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RUNS_DIR / args.run_name
    model_dir = MODELS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)

    print("building vocabulary from train split...", flush=True)
    vocab, train_rows, train_pos = build_vocab(data_path, args.max_vocab)
    print(f"vocab_size={len(vocab)} train_rows={train_rows} train_pos={train_pos}", flush=True)

    print("encoding datasets...", flush=True)
    datasets = load_encoded_data(data_path, vocab, args.max_len, args.label)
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

    train_labels = datasets["train"].tensors[1]
    pos = float(train_labels.sum().item())
    neg = float(len(train_labels) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)

    model = MeanPoolTextClassifier(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_auprc = -1.0
    best_path = model_dir / "best_model.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, (input_ids, labels) in enumerate(loaders["train"], start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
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
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "vocab_size": len(vocab),
                    "best_epoch": epoch,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                },
                best_path,
            )

    joblib.dump(vocab, model_dir / "vocab.joblib")
    summary = {
        "args": vars(args),
        "device": str(device),
        "vocab_size": len(vocab),
        "best_val_auprc": best_val_auprc,
        "best_model": str(best_path),
        "final": history[-1],
    }
    write_json(run_dir / "metrics.json", summary)
    print(f"saved_metrics={run_dir / 'metrics.json'}", flush=True)
    print(f"saved_model={best_path}", flush=True)


if __name__ == "__main__":
    main()

