#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "runs"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pick_best_record(run_dir: Path, metrics: dict):
    history_path = run_dir / "history.json"
    if "best" in metrics and isinstance(metrics["best"], dict):
        return "best", metrics["best"]
    if history_path.exists():
        history = load_json(history_path).get("history", [])
        if history:
            best = max(history, key=lambda item: item.get("val", {}).get("auprc", float("-inf")))
            return "best_from_history", best
    if "final" in metrics and isinstance(metrics["final"], dict):
        return "final", metrics["final"]
    return "metrics", metrics


def fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main():
    rows = []
    for metrics_path in sorted(RUNS_DIR.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        metrics = load_json(metrics_path)
        selection, record = pick_best_record(run_dir, metrics)
        val = record.get("val", {})
        test = record.get("test", {})
        rows.append(
            {
                "run": run_dir.name,
                "selection": selection,
                "epoch": record.get("epoch", ""),
                "val_auprc": val.get("auprc", ""),
                "val_auroc": val.get("auroc", ""),
                "val_f1": val.get("f1", ""),
                "test_auprc": test.get("auprc", ""),
                "test_auroc": test.get("auroc", ""),
                "test_f1": test.get("f1", ""),
            }
        )

    headers = ["run", "selection", "epoch", "val_auprc", "val_auroc", "val_f1", "test_auprc", "test_auroc", "test_f1"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in sorted(rows, key=lambda x: x.get("val_auprc") if isinstance(x.get("val_auprc"), float) else -1, reverse=True):
        print("| " + " | ".join(fmt(row[h]) for h in headers) + " |")


if __name__ == "__main__":
    main()

