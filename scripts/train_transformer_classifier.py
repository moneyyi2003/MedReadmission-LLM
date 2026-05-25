#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.io import write_json
from medreadmission.paths import MODELS_DIR, RUNS_DIR


csv.field_size_limit(sys.maxsize)


class ReadmissionTextDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int, label: str):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label = label

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors=None,
        )
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(int(row[self.label]), dtype=torch.long),
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a HuggingFace transformer for readmission prediction.")
    parser.add_argument("--data", default="data/processed/readmission_notes_text_128w.csv.gz")
    parser.add_argument("--label", default="readmit_30d", choices=["readmit_30d", "readmit_30d_unplanned"])
    parser.add_argument("--run-name", default="clinicalbert_128w")
    parser.add_argument("--model-name", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--freeze-encoder-epochs", type=int, default=0)
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced",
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
        y = batch["labels"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out.logits
        loss = loss_fn(logits, y)
        losses.append(float(loss.item()))
        probs = torch.softmax(logits, dim=-1)[:, 1]
        labels.extend(y.detach().cpu().numpy().tolist())
        scores.extend(probs.detach().cpu().numpy().tolist())
    metrics = metrics_from_scores(labels, scores)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def set_encoder_trainable(model, trainable: bool):
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base = getattr(model, "base_model", None)
    if base is None:
        return
    for param in base.parameters():
        param.requires_grad = trainable


def save_model(model, tokenizer, path: Path) -> None:
    model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
    model_to_save.save_pretrained(path)
    tokenizer.save_pretrained(path)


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
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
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

    datasets = {
        split: ReadmissionTextDataset(split_rows, tokenizer, args.max_length, args.label)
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
        if epoch <= args.freeze_encoder_epochs:
            set_encoder_trainable(model, False)
        elif epoch == args.freeze_encoder_epochs + 1:
            set_encoder_trainable(model, True)

        model.train()
        losses = []
        for step, batch in enumerate(loaders["train"], start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.fp16 and torch.cuda.is_available()):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(out.logits, y)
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
            save_model(model, tokenizer, model_dir / "best")

    summary = {
        "args": vars(args),
        "device": str(device),
        "best_val_auprc": best_val_auprc,
        "best": best_record,
        "final": history[-1],
        "best_model_dir": str(model_dir / "best"),
    }
    write_json(run_dir / "metrics.json", summary)
    print(f"saved_metrics={run_dir / 'metrics.json'}", flush=True)
    print(f"saved_model_dir={model_dir / 'best'}", flush=True)


if __name__ == "__main__":
    main()
