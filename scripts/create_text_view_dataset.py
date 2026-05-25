#!/usr/bin/env python3
"""Create controlled text views from the full readmission note dataset.

This script keeps the original row-level labels and splits intact while
replacing the text column with a deterministic view of the discharge summary.
It is meant for ablations such as first-N words, last-N words, head+tail, and
section-focused windows.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "readmission_notes.csv.gz"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "readmission_notes_text_head_tail_1024w.csv.gz"


csv.field_size_limit(sys.maxsize)

DEFAULT_SECTION_KEYWORDS = [
    "discharge diagnosis",
    "principal diagnosis",
    "secondary diagnosis",
    "brief hospital course",
    "hospital course",
    "pertinent results",
    "discharge condition",
    "discharge disposition",
    "discharge medications",
    "discharge instructions",
    "followup instructions",
    "follow-up instructions",
    "follow up",
    "followup",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a deterministic text-view dataset from full discharge summaries."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--mode",
        choices=["full", "head", "tail", "middle", "head_tail", "section", "section_or_head_tail"],
        default="head_tail",
    )
    parser.add_argument("--max-words", type=int, default=1024)
    parser.add_argument(
        "--head-words",
        type=int,
        default=None,
        help="Words to keep from the beginning for head_tail mode. Defaults to half of max_words.",
    )
    parser.add_argument(
        "--tail-words",
        type=int,
        default=None,
        help="Words to keep from the end for head_tail mode. Defaults to the remaining max_words.",
    )
    parser.add_argument(
        "--section-window-words",
        type=int,
        default=192,
        help="Words to keep around each matched section heading.",
    )
    parser.add_argument(
        "--min-section-words",
        type=int,
        default=256,
        help="Fallback threshold for section_or_head_tail mode.",
    )
    parser.add_argument(
        "--section-keywords",
        default="|".join(DEFAULT_SECTION_KEYWORDS),
        help="Case-insensitive section keywords separated by '|'.",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row limit.")
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional JSON summary path. Defaults to <output>.summary.json.",
    )
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def words_with_spans(text: str):
    return [(match.group(0), match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def join_words(words: list[str]) -> str:
    return " ".join(words)


def cap_words(words: list[str], max_words: int) -> list[str]:
    if max_words <= 0:
        return []
    return words[:max_words]


def head_tail_view(words: list[str], max_words: int, head_words: int | None, tail_words: int | None) -> str:
    if len(words) <= max_words:
        return join_words(words)

    if head_words is None and tail_words is None:
        head_words = max_words // 2
        tail_words = max_words - head_words
    elif head_words is None:
        tail_words = min(tail_words or 0, max_words)
        head_words = max_words - tail_words
    elif tail_words is None:
        head_words = min(head_words, max_words)
        tail_words = max_words - head_words

    head_words = max(0, min(head_words or 0, max_words))
    tail_words = max(0, min(tail_words or 0, max_words - head_words))
    selected = words[:head_words]
    if tail_words:
        selected.extend(words[-tail_words:])
    return join_words(selected)


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def section_view(text: str, max_words: int, section_window_words: int, keywords: list[str]) -> str:
    spans = words_with_spans(text)
    if not spans:
        return ""
    words = [item[0] for item in spans]
    starts = [item[1] for item in spans]
    lowered = text.lower()

    intervals = []
    for keyword in keywords:
        keyword = keyword.strip().lower()
        if not keyword:
            continue
        pattern = re.compile(r"\b" + re.escape(keyword).replace(r"\ ", r"\s+") + r"\b")
        for match in pattern.finditer(lowered):
            idx = bisect.bisect_right(starts, match.start()) - 1
            idx = max(0, idx)
            half = max(1, section_window_words // 2)
            intervals.append((max(0, idx - half), min(len(words), idx + section_window_words)))

    selected = []
    for start, end in merge_intervals(intervals):
        selected.extend(words[start:end])
        if len(selected) >= max_words:
            break
    return join_words(cap_words(selected, max_words))


def make_view(text: str, args, keywords: list[str]) -> str:
    words = text.split()
    if args.mode == "full":
        return text
    if args.mode == "head":
        return join_words(words[: args.max_words])
    if args.mode == "tail":
        return join_words(words[-args.max_words :])
    if args.mode == "middle":
        if len(words) <= args.max_words:
            return join_words(words)
        start = max(0, (len(words) - args.max_words) // 2)
        return join_words(words[start : start + args.max_words])
    if args.mode == "head_tail":
        return head_tail_view(words, args.max_words, args.head_words, args.tail_words)
    if args.mode in {"section", "section_or_head_tail"}:
        selected = section_view(text, args.max_words, args.section_window_words, keywords)
        if args.mode == "section_or_head_tail" and len(selected.split()) < args.min_section_words:
            return head_tail_view(words, args.max_words, args.head_words, args.tail_words)
        return selected
    raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    summary_path = resolve_path(args.summary_output) if args.summary_output else Path(str(output_path) + ".summary.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    keywords = [item.strip() for item in args.section_keywords.split("|") if item.strip()]
    counts = {
        "rows": 0,
        "source_words_total": 0,
        "view_words_total": 0,
        "truncated_rows": 0,
        "empty_view_rows": 0,
        "split_counts": {},
    }

    with gzip.open(input_path, "rt", newline="", encoding="utf-8") as src, gzip.open(
        output_path, "wt", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        if reader.fieldnames is None:
            raise RuntimeError(f"No header found in {input_path}")
        fieldnames = list(reader.fieldnames)
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()

        for row_idx, row in enumerate(reader, start=1):
            if args.max_rows is not None and row_idx > args.max_rows:
                break
            source_text = row.get("text", "")
            source_words = source_text.split()
            view_text = make_view(source_text, args, keywords)
            view_words = view_text.split()

            row["text"] = view_text
            if "text_char_len" in row:
                row["text_char_len"] = str(len(view_text))
            if "text_word_len" in row:
                row["text_word_len"] = str(len(view_words))
            writer.writerow(row)

            counts["rows"] += 1
            counts["source_words_total"] += len(source_words)
            counts["view_words_total"] += len(view_words)
            counts["truncated_rows"] += int(len(view_words) < len(source_words))
            counts["empty_view_rows"] += int(len(view_words) == 0)
            split = row.get("split", "")
            counts["split_counts"][split] = counts["split_counts"].get(split, 0) + 1

    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "args": vars(args),
        "rows": counts["rows"],
        "split_counts": counts["split_counts"],
        "average_source_words": counts["source_words_total"] / max(counts["rows"], 1),
        "average_view_words": counts["view_words_total"] / max(counts["rows"], 1),
        "truncated_rows": counts["truncated_rows"],
        "empty_view_rows": counts["empty_view_rows"],
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
