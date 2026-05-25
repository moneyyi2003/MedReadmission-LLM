#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path


csv.field_size_limit(sys.maxsize)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "readmission_notes.csv.gz"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "readmission_notes_text_256w.csv.gz"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a lighter text-training file by truncating discharge notes."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-words", type=int, default=256)
    return parser.parse_args()


def truncate_words(text: str, max_words: int) -> str:
    return " ".join(text.split()[:max_words])


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "split",
        "subject_id",
        "hadm_id",
        "note_id",
        "readmit_30d",
        "readmit_30d_unplanned",
        "text",
    ]
    rows = 0
    with gzip.open(input_path, "rt", newline="", encoding="utf-8") as src, gzip.open(
        output_path, "wt", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=fields)
        writer.writeheader()
        for row in reader:
            out = {field: row[field] for field in fields if field != "text"}
            out["text"] = truncate_words(row["text"], args.max_words)
            writer.writerow(out)
            rows += 1
    print(f"Wrote {rows:,} rows to {output_path}")


if __name__ == "__main__":
    main()

