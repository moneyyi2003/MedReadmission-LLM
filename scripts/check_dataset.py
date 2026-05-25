#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medreadmission.paths import METADATA_PATH, SUMMARY_PATH


def parse_args():
    parser = argparse.ArgumentParser(description="Check processed readmission data.")
    parser.add_argument("--metadata", default=str(METADATA_PATH))
    parser.add_argument("--summary", default=str(SUMMARY_PATH))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = Path(args.metadata)
    subject_splits = defaultdict(set)
    labels = Counter()
    unplanned_labels = Counter()
    splits = Counter()
    split_labels = defaultdict(Counter)
    rows = 0

    with metadata_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows += 1
            subject_splits[row["subject_id"]].add(row["split"])
            labels[row["readmit_30d"]] += 1
            unplanned_labels[row["readmit_30d_unplanned"]] += 1
            splits[row["split"]] += 1
            split_labels[row["split"]][row["readmit_30d"]] += 1

    leaked = [subject_id for subject_id, values in subject_splits.items() if len(values) > 1]
    report = {
        "rows": rows,
        "unique_subjects": len(subject_splits),
        "leaked_subjects": len(leaked),
        "label_counts": dict(labels),
        "unplanned_label_counts": dict(unplanned_labels),
        "split_counts": dict(splits),
        "split_label_counts": {k: dict(v) for k, v in split_labels.items()},
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    summary_path = Path(args.summary)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("rows") != rows:
            raise RuntimeError(f"Summary rows {summary.get('rows')} != metadata rows {rows}")
    if leaked:
        raise RuntimeError("Patient leakage detected across train/val/test splits.")


if __name__ == "__main__":
    main()

