#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.io import write_json
from medreadmission.paths import MODELS_DIR, RUNS_DIR


csv.field_size_limit(sys.maxsize)


DEFAULT_SECTION_KEYWORDS = [
    "brief hospital course",
    "hospital course",
    "discharge medications",
    "discharge medication",
    "medications on admission",
    "discharge instructions",
    "followup instructions",
    "follow-up instructions",
    "follow up",
    "followup",
    "discharge disposition",
    "disposition",
    "discharge condition",
    "pertinent results",
]


def word_start_offsets(text: str) -> list[int]:
    return [match.start() for match in re.finditer(r"\S+", text)]


def section_word_indices(text: str, starts: list[int], keywords: list[str]) -> list[int]:
    if not text or not starts:
        return []
    lowered = text.lower()
    indices = []
    for keyword in keywords:
        keyword = keyword.strip().lower()
        if not keyword:
            continue
        pattern = re.compile(r"\b" + re.escape(keyword).replace(r"\ ", r"\s+") + r"\b")
        for match in pattern.finditer(lowered):
            idx = int(np.searchsorted(starts, match.start(), side="right") - 1)
            indices.append(max(0, idx))
    return sorted(set(indices))


def ordered_unique_starts(starts: list[int], max_start: int, min_gap: int) -> list[int]:
    selected = []
    for start in starts:
        start = max(0, min(int(start), max_start))
        if all(abs(start - existing) >= min_gap for existing in selected):
            selected.append(start)
    return sorted(selected)


def uniform_starts(num_words: int, num_chunks: int, chunk_words: int) -> list[int]:
    max_start = max(0, num_words - chunk_words)
    return np.linspace(0, max_start, num_chunks).round().astype(int).tolist()


def chunk_starts(
    text: str,
    words: list[str],
    num_chunks: int,
    chunk_words: int,
    chunk_selection: str,
    section_keywords: list[str],
) -> list[int]:
    max_start = len(words) - chunk_words
    if chunk_selection == "uniform":
        return uniform_starts(len(words), num_chunks, chunk_words)

    if chunk_selection == "section_uniform":
        starts = word_start_offsets(text)
        section_indices = section_word_indices(text, starts, section_keywords)
        section_starts = [idx - chunk_words // 5 for idx in section_indices]
        anchored = [0, max_start] + section_starts
        min_gap = max(1, chunk_words // 3)
        selected = ordered_unique_starts(anchored, max_start, min_gap)
        if len(selected) < num_chunks:
            selected = ordered_unique_starts(
                selected + uniform_starts(len(words), num_chunks * 2, chunk_words),
                max_start,
                min_gap,
            )
        return selected[:num_chunks]

    raise ValueError(f"Unsupported chunk selection: {chunk_selection}")


def split_note_chunks(
    text: str,
    num_chunks: int,
    chunk_words: int,
    chunk_selection: str,
    section_keywords: list[str],
) -> tuple[list[str], list[int]]:
    words = text.split()
    if not words:
        return [""] * num_chunks, [0] * num_chunks
    if len(words) <= chunk_words:
        return [" ".join(words)] + [""] * (num_chunks - 1), [1] + [0] * (num_chunks - 1)

    unique_starts = []
    seen = set()
    for start in chunk_starts(text, words, num_chunks, chunk_words, chunk_selection, section_keywords):
        if start not in seen:
            unique_starts.append(start)
            seen.add(start)

    chunks = [" ".join(words[start : start + chunk_words]) for start in unique_starts[:num_chunks]]
    mask = [1] * len(chunks)
    while len(chunks) < num_chunks:
        chunks.append("")
        mask.append(0)
    return chunks, mask


class ChunkReadmissionDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        label: str,
        num_chunks: int,
        chunk_words: int,
        chunk_max_length: int,
        chunk_selection: str,
        section_keywords: list[str],
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.label = label
        self.num_chunks = num_chunks
        self.chunk_words = chunk_words
        self.chunk_max_length = chunk_max_length
        self.chunk_selection = chunk_selection
        self.section_keywords = section_keywords

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        chunks, chunk_mask = split_note_chunks(
            row["text"],
            self.num_chunks,
            self.chunk_words,
            self.chunk_selection,
            self.section_keywords,
        )
        encoded = self.tokenizer(
            chunks,
            truncation=True,
            max_length=self.chunk_max_length,
            padding="max_length",
            return_tensors=None,
        )
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "chunk_mask": torch.tensor(chunk_mask, dtype=torch.bool),
            "labels": torch.tensor(int(row[self.label]), dtype=torch.long),
        }


class ChunkPoolingBertClassifier(nn.Module):
    def __init__(self, model_name: str, pooling: str, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.pooling = pooling
        hidden = self.encoder.config.hidden_size
        if pooling in {"attention", "attention_mean_max"}:
            self.attention = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            classifier_in = hidden * 3 if pooling == "attention_mean_max" else hidden
        elif pooling == "mean_max":
            self.attention = None
            classifier_in = hidden * 2
        else:
            self.attention = None
            classifier_in = hidden

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def encode_chunks(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        batch_size, num_chunks, max_length = input_ids.shape
        flat_input_ids = input_ids.reshape(batch_size * num_chunks, max_length)
        flat_attention_mask = attention_mask.reshape(batch_size * num_chunks, max_length)
        out = self.encoder(input_ids=flat_input_ids, attention_mask=flat_attention_mask)
        cls = out.last_hidden_state[:, 0]
        return cls.reshape(batch_size, num_chunks, -1)

    def pool(self, chunk_embeddings: torch.Tensor, chunk_mask: torch.Tensor):
        mask = chunk_mask.unsqueeze(-1).to(chunk_embeddings.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)

        if self.pooling == "mean":
            return (chunk_embeddings * mask).sum(dim=1) / denom

        if self.pooling == "max":
            masked = chunk_embeddings.masked_fill(~chunk_mask.unsqueeze(-1), -1e4)
            return masked.max(dim=1).values

        if self.pooling == "mean_max":
            mean_pooled = (chunk_embeddings * mask).sum(dim=1) / denom
            max_pooled = chunk_embeddings.masked_fill(~chunk_mask.unsqueeze(-1), -1e4).max(dim=1).values
            return torch.cat([mean_pooled, max_pooled], dim=1)

        if self.pooling == "attention":
            scores = self.attention(chunk_embeddings).squeeze(-1)
            scores = scores.masked_fill(~chunk_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            return (chunk_embeddings * weights).sum(dim=1)

        if self.pooling == "attention_mean_max":
            scores = self.attention(chunk_embeddings).squeeze(-1)
            scores = scores.masked_fill(~chunk_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            attention_pooled = (chunk_embeddings * weights).sum(dim=1)
            mean_pooled = (chunk_embeddings * mask).sum(dim=1) / denom
            max_pooled = chunk_embeddings.masked_fill(~chunk_mask.unsqueeze(-1), -1e4).max(dim=1).values
            return torch.cat([attention_pooled, mean_pooled, max_pooled], dim=1)

        raise ValueError(f"Unsupported pooling mode: {self.pooling}")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, chunk_mask: torch.Tensor):
        chunk_embeddings = self.encode_chunks(input_ids, attention_mask)
        pooled = self.pool(chunk_embeddings, chunk_mask)
        return self.classifier(pooled)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune ClinicalBERT over multiple note chunks with pooling.")
    parser.add_argument("--data", default="data/processed/readmission_notes.csv.gz")
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="clinicalbert_chunk_attention_6x256")
    parser.add_argument("--model-name", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--num-chunks", type=int, default=6)
    parser.add_argument("--chunk-words", type=int, default=320)
    parser.add_argument("--chunk-max-length", type=int, default=256)
    parser.add_argument("--chunk-selection", choices=["uniform", "section_uniform"], default="uniform")
    parser.add_argument(
        "--section-keywords",
        default="|".join(DEFAULT_SECTION_KEYWORDS),
        help="Case-insensitive section keywords separated by '|', used by section_uniform chunk selection.",
    )
    parser.add_argument(
        "--pooling",
        choices=["mean", "max", "mean_max", "attention", "attention_mean_max"],
        default="attention",
    )
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--eval-batch-size", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save validation/test probability scores for later ensembling and error analysis.",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="none",
        help="Use balanced class weights in CrossEntropyLoss or plain unweighted CrossEntropyLoss.",
    )
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_rows(path: Path, label: str, max_train_rows=None, max_val_rows=None, max_test_rows=None):
    limits = {"train": max_train_rows, "val": max_val_rows, "test": max_test_rows}
    rows = {"train": [], "val": [], "test": []}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = row["split"]
            if split not in rows:
                continue
            if limits[split] is not None and len(rows[split]) >= limits[split]:
                continue
            rows[split].append(
                {
                    "hadm_id": row["hadm_id"],
                    "text": row["text"],
                    label: row[label],
                }
            )
    return rows


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(rows: list[dict], label: str, device):
    labels = np.asarray([int(row[label]) for row in rows])
    pos = labels.sum()
    neg = len(labels) - pos
    return torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)


def metrics_from_scores(y_true, y_score, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "threshold": threshold,
        "positive_rate": float(y_true.mean()),
        "predicted_positive_rate": float(y_pred.mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
    }


@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    losses, labels, scores = [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        chunk_mask = batch["chunk_mask"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, chunk_mask=chunk_mask)
        loss = loss_fn(logits, y)
        losses.append(float(loss.item()))
        probs = torch.softmax(logits, dim=-1)[:, 1]
        labels.extend(y.detach().cpu().numpy().tolist())
        scores.extend(probs.detach().cpu().numpy().tolist())
    metrics = metrics_from_scores(labels, scores)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        chunk_mask = batch["chunk_mask"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, chunk_mask=chunk_mask)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        labels.extend(y.detach().cpu().numpy().tolist())
        scores.extend(probs.detach().cpu().numpy().tolist())
    return labels, scores


def write_predictions(path: Path, rows: Iterable[dict], labels: list[int], scores: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["hadm_id", "label", "score"])
        writer.writeheader()
        for row, label, score in zip(rows, labels, scores):
            writer.writerow({"hadm_id": row["hadm_id"], "label": int(label), "score": float(score)})


def save_checkpoint(model, tokenizer, path: Path, args, best_record: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
    tokenizer.save_pretrained(path / "tokenizer")
    torch.save(
        {
            "model_state_dict": model_to_save.state_dict(),
            "args": vars(args),
            "best": best_record,
            "encoder_model_name": args.model_name,
        },
        path / "checkpoint.pt",
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    data_path = resolve_path(args.data)
    run_dir = RUNS_DIR / args.run_name
    model_dir = MODELS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)
        print(f"visible_cuda_devices={torch.cuda.device_count()}", flush=True)

    print(f"loading tokenizer/model: {args.model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = ChunkPoolingBertClassifier(args.model_name, pooling=args.pooling, dropout=args.dropout)
    model.to(device)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"data_parallel_devices={list(range(torch.cuda.device_count()))}", flush=True)

    print("loading rows...", flush=True)
    rows = load_rows(
        data_path,
        args.label,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        max_test_rows=args.max_test_rows,
    )
    print(json.dumps({k: len(v) for k, v in rows.items()}), flush=True)
    print(
        json.dumps(
            {
                "num_chunks": args.num_chunks,
                "chunk_words": args.chunk_words,
                "chunk_max_length": args.chunk_max_length,
                "chunk_selection": args.chunk_selection,
                "pooling": args.pooling,
            }
        ),
        flush=True,
    )
    section_keywords = [item.strip() for item in args.section_keywords.split("|") if item.strip()]

    datasets = {
        split: ChunkReadmissionDataset(
            split_rows,
            tokenizer=tokenizer,
            label=args.label,
            num_chunks=args.num_chunks,
            chunk_words=args.chunk_words,
            chunk_max_length=args.chunk_max_length,
            chunk_selection=args.chunk_selection,
            section_keywords=section_keywords,
        )
        for split, split_rows in rows.items()
    }
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    pos_weight = compute_pos_weight(rows["train"], args.label, device)
    if args.class_weight == "balanced":
        class_weight = torch.tensor([1.0, float(pos_weight.item())], device=device)
    else:
        class_weight = None
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight)
    print(
        f"loss_fn=CrossEntropyLoss class_weight={class_weight.detach().cpu().tolist() if class_weight is not None else None}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(loaders["train"]) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and torch.cuda.is_available())

    best_val_auprc = -1.0
    best_record = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, batch in enumerate(loaders["train"], start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            chunk_mask = batch["chunk_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.fp16 and torch.cuda.is_available()):
                logits = model(input_ids=input_ids, attention_mask=attention_mask, chunk_mask=chunk_mask)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.item()))
            if step % 500 == 0:
                print(f"epoch={epoch} step={step}/{len(loaders['train'])} loss={np.mean(losses[-500:]):.4f}", flush=True)

        val_metrics = evaluate(model, loaders["val"], device, loss_fn)
        test_metrics = evaluate(model, loaders["test"], device, loss_fn)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val": val_metrics,
            "test": test_metrics,
        }
        history.append(record)
        write_json(run_dir / "history.json", {"history": history})
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if val_metrics["auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            best_record = record
            save_checkpoint(model, tokenizer, model_dir / "best", args, best_record)
            if args.save_predictions:
                for split in ["val", "test"]:
                    labels, scores = predict_scores(model, loaders[split], device)
                    write_predictions(run_dir / f"predictions_best_{split}.csv", rows[split], labels, scores)

    summary = {
        "args": vars(args),
        "device": str(device),
        "best_val_auprc": best_val_auprc,
        "best": best_record,
        "final": history[-1],
        "best_model_dir": str(model_dir / "best"),
    }
    write_json(run_dir / "metrics.json", summary)
    if args.save_predictions:
        for split in ["val", "test"]:
            labels, scores = predict_scores(model, loaders[split], device)
            write_predictions(run_dir / f"predictions_final_{split}.csv", rows[split], labels, scores)
    print(f"saved_metrics={run_dir / 'metrics.json'}", flush=True)
    print(f"saved_model_dir={model_dir / 'best'}", flush=True)


if __name__ == "__main__":
    main()
