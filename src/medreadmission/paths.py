from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RUNS_DIR = PROJECT_ROOT / "runs"
MODELS_DIR = PROJECT_ROOT / "models"

FULL_DATA_PATH = PROCESSED_DIR / "readmission_notes.csv.gz"
METADATA_PATH = PROCESSED_DIR / "readmission_notes_metadata.csv"
SUMMARY_PATH = PROCESSED_DIR / "readmission_notes_summary.json"

