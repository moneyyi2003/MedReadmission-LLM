# MedReadmission-LLM

MedReadmission-LLM builds and benchmarks 30-day hospital readmission prediction
models from MIMIC-IV discharge summaries. The code creates patient-level splits,
derives readmission labels from admissions metadata, and trains structured,
bag-of-words, PyTorch, and ClinicalBERT baselines.

## Important Data Notice

This repository does not include MIMIC-IV, MIMIC-IV-Note, processed datasets, or
model checkpoints. MIMIC data requires credentialed access through PhysioNet and
must not be redistributed through GitHub.

Expected local data layout after downloading the source datasets:

```text
MedReadmission-LLM/
  mimic-iv-3.1/
    hosp/admissions.csv.gz
    hosp/patients.csv.gz
  mimic-iv-note-deidentified-free-text-clinical-notes-2.2/
    note/discharge.csv.gz
```

The project `.gitignore` excludes these directories, `data/`, and `models/` so
large or restricted artifacts are not accidentally committed.

## Project Structure

```text
src/medreadmission/        Shared paths, schema, I/O, and metrics helpers
scripts/                   Preprocessing, dataset views, training, summaries
docs/                      Experiment notes and remote-work notes
runs/experiment_summary.md  Checked-in summary of completed runs
requirements.txt           Pip environment
environment.yml            Conda environment
```

## Environment

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate medreadmission
```

Or install with pip:

```bash
pip install -r requirements.txt
```

GPU transformer experiments also require a CUDA-compatible PyTorch install that
matches the target machine.

## Preprocessing

Build the readmission dataset from local MIMIC-IV and MIMIC-IV-Note files:

```bash
python scripts/preprocess_readmission_notes.py --out-dir data/processed
```

The preprocessing step:

- creates one row per hospitalization with a discharge summary
- excludes admissions where the patient died in hospital
- derives `readmit_30d` from the next admission for the same patient
- derives `readmit_30d_unplanned` by excluding elective and surgical same-day
  next admissions
- creates patient-level train/validation/test splits with seed `2026`

Label definition:

```text
readmit_30d = 1 if the next admission for the same subject occurs within
30 days after the current discharge time; otherwise 0.
```

Do not use `next_hadm_id`, `next_admittime`, `next_admission_type`, or
`days_to_next_admit` as model features because they contain future information.

Validate the processed metadata:

```bash
python scripts/check_dataset.py
```

## Processed Outputs

Preprocessing writes these local files under `data/processed/`:

```text
readmission_notes.csv.gz             Full modeling dataset with cleaned text
readmission_notes_metadata.csv       Same rows without text for quick checks
readmission_notes_summary.json       Counts and preprocessing configuration
```

Optional text-view helpers create smaller or strategically truncated datasets:

```bash
python scripts/create_truncated_text_dataset.py \
  --output data/processed/readmission_notes_text_128w.csv.gz \
  --max-words 128

python scripts/create_text_view_dataset.py \
  --input data/processed/readmission_notes.csv.gz \
  --output data/processed/readmission_notes_text_head_tail_1024w.csv.gz \
  --mode head_tail \
  --max-words 1024
```

## Training Examples

Structured logistic-regression baseline:

```bash
python scripts/train_structured_baseline.py \
  --metadata data/processed/readmission_notes_metadata.csv \
  --label readmit_30d \
  --run-name structured_logreg
```

Streaming text hashing baseline:

```bash
python scripts/train_text_hashing_baseline.py \
  --data data/processed/readmission_notes.csv.gz \
  --label readmit_30d \
  --run-name text_hashing_sgd \
  --epochs 2
```

Bio_ClinicalBERT with truncated discharge-summary text:

```bash
python scripts/train_transformer_classifier.py \
  --data data/processed/readmission_notes_text_128w.csv.gz \
  --label readmit_30d \
  --run-name clinicalbert_128w \
  --model-name emilyalsentzer/Bio_ClinicalBERT \
  --max-length 256 \
  --batch-size 32 \
  --eval-batch-size 64 \
  --epochs 2 \
  --lr 2e-5 \
  --fp16
```

Chunk-pooling ClinicalBERT over the full note:

```bash
python scripts/train_transformer_chunk_pooling_classifier.py \
  --data data/processed/readmission_notes.csv.gz \
  --label readmit_30d \
  --run-name clinicalbert_chunk_attention_6x256 \
  --model-name emilyalsentzer/Bio_ClinicalBERT \
  --num-chunks 6 \
  --chunk-words 320 \
  --chunk-max-length 256 \
  --pooling attention \
  --batch-size 32 \
  --eval-batch-size 64 \
  --epochs 3 \
  --lr 2e-5 \
  --fp16
```

The chunk-pooling script samples evenly spaced windows across each full note,
encodes every chunk with the same ClinicalBERT encoder, and aggregates chunk
representations with `mean`, `max`, `mean_max`, or `attention` pooling.

## Current Local Experiment Summary

The checked-in [runs/experiment_summary.md](runs/experiment_summary.md) records
the current experiment table. At the time of the latest local summary, the best
validation AUPRC came from:

```text
clinicalbert_chunk_attention_6x256_ce_unweighted
```

with validation AUPRC `0.4444` and test AUPRC `0.4621`.

## Reproducibility Notes

- Patient-level splits are deterministic with seed `2026`.
- The full processed dataset used locally contained 323,595 rows and 142,060
  unique patients.
- Large artifacts are intentionally local-only: `data/`, `models/`, MIMIC
  source directories, and most `runs/` outputs are ignored by Git.
