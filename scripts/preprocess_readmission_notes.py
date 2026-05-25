#!/usr/bin/env python3
"""Build a MIMIC-IV-Note discharge-summary readmission dataset.

The output is one row per hospitalization with a discharge summary. Labels are
derived from MIMIC-IV admissions: whether the next hospital admission for the
same patient occurs within a configurable window after discharge.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional


csv.field_size_limit(sys.maxsize)


DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
PLANNED_ADMISSION_TYPES = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION"}


@dataclass
class AdmissionLabel:
    subject_id: str
    hadm_id: str
    admittime: str
    dischtime: str
    admission_type: str
    admission_location: str
    discharge_location: str
    insurance: str
    language: str
    marital_status: str
    race: str
    edregtime: str
    edouttime: str
    los_days: Optional[float]
    next_hadm_id: str
    next_admittime: str
    next_admission_type: str
    days_to_next_admit: Optional[float]
    readmit_30d: int
    readmit_30d_unplanned: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a discharge-note 30-day readmission dataset."
    )
    parser.add_argument("--mimic-iv-dir", default="mimic-iv-3.1")
    parser.add_argument(
        "--note-dir",
        default="mimic-iv-note-deidentified-free-text-clinical-notes-2.2",
    )
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--window-days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument(
        "--max-notes",
        type=int,
        default=None,
        help="Optional smoke-test limit for the number of discharge notes read.",
    )
    parser.add_argument(
        "--keep-newlines",
        action="store_true",
        help="Keep paragraph newlines in cleaned text instead of flattening them.",
    )
    return parser.parse_args()


def open_gzip_csv(path: Path) -> Iterable[dict]:
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def parse_datetime(value: str) -> Optional[datetime]:
    if not value:
        return None
    return datetime.strptime(value, DATETIME_FORMAT)


def round_optional(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return ""
    return str(round(value, digits))


def clean_text(text: str, keep_newlines: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if not keep_newlines:
        text = re.sub(r"\s+", " ", text)
    return text


def stable_subject_hash(subject_id: str) -> str:
    return hashlib.md5(subject_id.encode("utf-8")).hexdigest()


def load_patients(patients_path: Path) -> Dict[str, dict]:
    patients = {}
    for row in open_gzip_csv(patients_path):
        patients[row["subject_id"]] = row
    return patients


def load_admissions(admissions_path: Path, window_days: int) -> Dict[str, AdmissionLabel]:
    by_subject = defaultdict(list)
    for row in open_gzip_csv(admissions_path):
        admittime = parse_datetime(row["admittime"])
        dischtime = parse_datetime(row["dischtime"])
        if admittime is None or dischtime is None:
            continue
        row["_admittime_dt"] = admittime
        row["_dischtime_dt"] = dischtime
        by_subject[row["subject_id"]].append(row)

    labels = {}
    for subject_id, rows in by_subject.items():
        rows.sort(key=lambda item: (item["_admittime_dt"], item["hadm_id"]))
        for i, row in enumerate(rows):
            if row.get("hospital_expire_flag") == "1" or row.get("deathtime"):
                continue

            dischtime = row["_dischtime_dt"]
            next_row = None
            for candidate in rows[i + 1 :]:
                if candidate["_admittime_dt"] > dischtime:
                    next_row = candidate
                    break

            days_to_next = None
            readmit = 0
            readmit_unplanned = 0
            next_hadm_id = ""
            next_admittime = ""
            next_admission_type = ""
            if next_row is not None:
                delta = next_row["_admittime_dt"] - dischtime
                days_to_next = delta.total_seconds() / 86400
                next_hadm_id = next_row["hadm_id"]
                next_admittime = next_row["admittime"]
                next_admission_type = next_row.get("admission_type", "")
                if 0 <= days_to_next <= window_days:
                    readmit = 1
                    if next_admission_type not in PLANNED_ADMISSION_TYPES:
                        readmit_unplanned = 1

            los_days = (dischtime - row["_admittime_dt"]).total_seconds() / 86400
            labels[row["hadm_id"]] = AdmissionLabel(
                subject_id=subject_id,
                hadm_id=row["hadm_id"],
                admittime=row["admittime"],
                dischtime=row["dischtime"],
                admission_type=row.get("admission_type", ""),
                admission_location=row.get("admission_location", ""),
                discharge_location=row.get("discharge_location", ""),
                insurance=row.get("insurance", ""),
                language=row.get("language", ""),
                marital_status=row.get("marital_status", ""),
                race=row.get("race", ""),
                edregtime=row.get("edregtime", ""),
                edouttime=row.get("edouttime", ""),
                los_days=los_days,
                next_hadm_id=next_hadm_id,
                next_admittime=next_admittime,
                next_admission_type=next_admission_type,
                days_to_next_admit=days_to_next,
                readmit_30d=readmit,
                readmit_30d_unplanned=readmit_unplanned,
            )
    return labels


def build_splits(subject_ids: Iterable[str], seed: int, train_frac: float, val_frac: float):
    subject_ids = sorted(set(subject_ids), key=stable_subject_hash)
    rng = random.Random(seed)
    rng.shuffle(subject_ids)

    n = len(subject_ids)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    split = {}
    for subject_id in subject_ids[:n_train]:
        split[subject_id] = "train"
    for subject_id in subject_ids[n_train : n_train + n_val]:
        split[subject_id] = "val"
    for subject_id in subject_ids[n_train + n_val :]:
        split[subject_id] = "test"
    return split


def patient_age_at_admit(patient: Optional[dict], admittime: str) -> str:
    if not patient:
        return ""
    try:
        anchor_age = int(patient["anchor_age"])
        anchor_year = int(patient["anchor_year"])
        admit_year = parse_datetime(admittime).year
    except (KeyError, TypeError, ValueError, AttributeError):
        return patient.get("anchor_age", "")
    return str(anchor_age + admit_year - anchor_year)


def write_outputs(
    labels: Dict[str, AdmissionLabel],
    patients: Dict[str, dict],
    discharge_path: Path,
    out_dir: Path,
    split_by_subject: Dict[str, str],
    max_notes: Optional[int],
    keep_newlines: bool,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "readmission_notes.csv.gz"
    metadata_path = out_dir / "readmission_notes_metadata.csv"

    fieldnames = [
        "split",
        "subject_id",
        "hadm_id",
        "note_id",
        "note_seq",
        "charttime",
        "storetime",
        "admittime",
        "dischtime",
        "los_days",
        "admission_type",
        "admission_location",
        "discharge_location",
        "insurance",
        "language",
        "marital_status",
        "race",
        "gender",
        "anchor_age",
        "age_at_admit",
        "next_hadm_id",
        "next_admittime",
        "next_admission_type",
        "days_to_next_admit",
        "readmit_30d",
        "readmit_30d_unplanned",
        "text_char_len",
        "text_word_len",
        "text",
    ]
    metadata_fieldnames = [name for name in fieldnames if name != "text"]

    summary = {
        "dataset_path": str(dataset_path),
        "metadata_path": str(metadata_path),
        "rows": 0,
        "skipped_notes_without_label": 0,
        "label_counts": Counter(),
        "unplanned_label_counts": Counter(),
        "split_counts": Counter(),
        "split_label_counts": defaultdict(Counter),
    }

    with gzip.open(dataset_path, "wt", newline="", encoding="utf-8") as dataset_file, open(
        metadata_path, "w", newline="", encoding="utf-8"
    ) as metadata_file:
        dataset_writer = csv.DictWriter(dataset_file, fieldnames=fieldnames)
        metadata_writer = csv.DictWriter(metadata_file, fieldnames=metadata_fieldnames)
        dataset_writer.writeheader()
        metadata_writer.writeheader()

        for i, note in enumerate(open_gzip_csv(discharge_path), start=1):
            if max_notes is not None and i > max_notes:
                break

            label = labels.get(note["hadm_id"])
            if label is None:
                summary["skipped_notes_without_label"] += 1
                continue

            patient = patients.get(note["subject_id"])
            text = clean_text(note.get("text", ""), keep_newlines=keep_newlines)
            split = split_by_subject.get(note["subject_id"], "test")
            output_row = {
                "split": split,
                "subject_id": note["subject_id"],
                "hadm_id": note["hadm_id"],
                "note_id": note["note_id"],
                "note_seq": note.get("note_seq", ""),
                "charttime": note.get("charttime", ""),
                "storetime": note.get("storetime", ""),
                "admittime": label.admittime,
                "dischtime": label.dischtime,
                "los_days": round_optional(label.los_days),
                "admission_type": label.admission_type,
                "admission_location": label.admission_location,
                "discharge_location": label.discharge_location,
                "insurance": label.insurance,
                "language": label.language,
                "marital_status": label.marital_status,
                "race": label.race,
                "gender": patient.get("gender", "") if patient else "",
                "anchor_age": patient.get("anchor_age", "") if patient else "",
                "age_at_admit": patient_age_at_admit(patient, label.admittime),
                "next_hadm_id": label.next_hadm_id,
                "next_admittime": label.next_admittime,
                "next_admission_type": label.next_admission_type,
                "days_to_next_admit": round_optional(label.days_to_next_admit),
                "readmit_30d": label.readmit_30d,
                "readmit_30d_unplanned": label.readmit_30d_unplanned,
                "text_char_len": len(text),
                "text_word_len": len(text.split()),
                "text": text,
            }

            dataset_writer.writerow(output_row)
            metadata_writer.writerow({k: output_row[k] for k in metadata_fieldnames})

            summary["rows"] += 1
            summary["label_counts"][str(label.readmit_30d)] += 1
            summary["unplanned_label_counts"][str(label.readmit_30d_unplanned)] += 1
            summary["split_counts"][split] += 1
            summary["split_label_counts"][split][str(label.readmit_30d)] += 1

    return summary


def serialize_summary(summary: dict, args: argparse.Namespace, out_dir: Path) -> None:
    serializable = {
        "config": vars(args),
        "outputs": {
            "dataset_path": summary["dataset_path"],
            "metadata_path": summary["metadata_path"],
        },
        "rows": summary["rows"],
        "skipped_notes_without_label": summary["skipped_notes_without_label"],
        "label_counts": dict(summary["label_counts"]),
        "unplanned_label_counts": dict(summary["unplanned_label_counts"]),
        "split_counts": dict(summary["split_counts"]),
        "split_label_counts": {
            split: dict(counter)
            for split, counter in summary["split_label_counts"].items()
        },
    }
    path = out_dir / "readmission_notes_summary.json"
    path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()

    mimic_iv_dir = Path(args.mimic_iv_dir)
    note_dir = Path(args.note_dir)
    out_dir = Path(args.out_dir)

    admissions_path = mimic_iv_dir / "hosp" / "admissions.csv.gz"
    patients_path = mimic_iv_dir / "hosp" / "patients.csv.gz"
    discharge_path = note_dir / "note" / "discharge.csv.gz"

    for path in [admissions_path, patients_path, discharge_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading patients...")
    patients = load_patients(patients_path)
    print(f"Loaded {len(patients):,} patients.")

    print("Loading admissions and deriving readmission labels...")
    labels = load_admissions(admissions_path, window_days=args.window_days)
    print(f"Derived labels for {len(labels):,} alive-discharge admissions.")

    print("Building patient-level train/val/test splits...")
    split_by_subject = build_splits(
        (label.subject_id for label in labels.values()),
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )

    print("Streaming discharge notes and writing outputs...")
    summary = write_outputs(
        labels=labels,
        patients=patients,
        discharge_path=discharge_path,
        out_dir=out_dir,
        split_by_subject=split_by_subject,
        max_notes=args.max_notes,
        keep_newlines=args.keep_newlines,
    )
    serialize_summary(summary, args, out_dir)

    print("Done.")
    print(f"Rows: {summary['rows']:,}")
    print(f"30-day readmission label counts: {dict(summary['label_counts'])}")
    print(f"Split counts: {dict(summary['split_counts'])}")
    print(f"Dataset: {summary['dataset_path']}")
    print(f"Metadata: {summary['metadata_path']}")


if __name__ == "__main__":
    main()
