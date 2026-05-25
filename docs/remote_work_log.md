# MedReadmission-LLM Remote Work Log

## 2026-05-24

### Goal

Improve the experiment framework before launching new GPU training. The first
priority is to stop relying only on the first 128 words of each discharge
summary, because the full processed dataset has a median discharge-summary
length of about 1,504 words.

### Current Understanding

- Task: 30-day hospital readmission prediction from MIMIC-IV-Note discharge
  summaries.
- Main label: `readmit_30d`.
- Split design: patient-level train/validation/test split with no patient
  leakage detected by `scripts/check_dataset.py`.
- Current remote data only includes `readmission_notes_text_128w.csv.gz` and
  metadata. The local project has the full `readmission_notes.csv.gz`.
- Existing strong ClinicalBERT runs used the 128-word text file, even when
  model `max_length` was set to 192 or 256.

### Changes Started

- Added `scripts/create_text_view_dataset.py`.
- Purpose: create deterministic text-view datasets from the full discharge
  summaries while preserving row labels and splits.
- Supported views:
  - `head`: first N words.
  - `tail`: last N words.
  - `middle`: centered N words.
  - `head_tail`: first part plus last part.
  - `section`: windows around clinically relevant section headings.
  - `section_or_head_tail`: section-focused view with fallback to head+tail.
  - `full`: original full text.

### Near-Term Experiment Plan

Before training, generate controlled datasets on the remote server:

```bash
source /home/mamingyi/miniconda3/etc/profile.d/conda.sh
conda activate misshyper
cd /home/mamingyi/MedReadmission-LLM

python scripts/create_text_view_dataset.py \
  --input data/processed/readmission_notes.csv.gz \
  --output data/processed/readmission_notes_text_head_512w.csv.gz \
  --mode head \
  --max-words 512

python scripts/create_text_view_dataset.py \
  --input data/processed/readmission_notes.csv.gz \
  --output data/processed/readmission_notes_text_head_tail_1024w.csv.gz \
  --mode head_tail \
  --max-words 1024

python scripts/create_text_view_dataset.py \
  --input data/processed/readmission_notes.csv.gz \
  --output data/processed/readmission_notes_text_section_or_head_tail_1024w.csv.gz \
  --mode section_or_head_tail \
  --max-words 1024
```

Training should start only after these files are generated and checked. Use GPU
7 for single-GPU jobs, or physical GPUs 3 and 7 for faster multi-GPU training.

### Completed Setup

- Synced the full local processed file to the remote project:
  `data/processed/readmission_notes.csv.gz`.
- Verified the synced full file hash matched the local file:
  `31b2799d219a547efee90376f08df1b6283455a83ded62cb8bf9282f1eb6e70d`.
- Verified the existing metadata/split check still passes:
  323,595 rows, 142,060 unique patients, and 0 leaked patients across splits.
- Generated a 100-row smoke file:
  `data/processed/readmission_notes_text_smoke_section_or_head_tail_128w.csv.gz`.
- Generated formal text-view datasets from the full discharge summaries:

| File | Rows | Avg source words | Avg view words | Empty views |
| --- | ---: | ---: | ---: | ---: |
| `readmission_notes_text_head_512w.csv.gz` | 323,595 | 1603.58 | 510.85 | 0 |
| `readmission_notes_text_tail_512w.csv.gz` | 323,595 | 1603.58 | 510.85 | 0 |
| `readmission_notes_text_head_tail_1024w.csv.gz` | 323,595 | 1603.58 | 984.71 | 0 |
| `readmission_notes_text_section_or_head_tail_1024w.csv.gz` | 323,595 | 1603.58 | 870.50 | 0 |

### Notes

- No GPU training was started during this setup pass.
- Remote disk had about 21G available after syncing the full file and generating
  the formal views.
- The jump-host SSH connection can close during long silent commands. For long
  data-generation or training jobs, prefer `nohup`/log files or commands that
  emit periodic progress.

### Training Started

- Started the first formal long-view transformer run:
  `clinicalbert_head_tail_512w_ce_unweighted`.
- Data:
  `data/processed/readmission_notes_text_head_tail_512w.csv.gz`.
- Reason for using the 512-word head+tail view: Bio_ClinicalBERT has a 512-token
  input limit, so a 1024-word head+tail file would mostly be truncated from the
  front by the tokenizer and would not reliably expose the tail information.
- Command settings:
  - `CUDA_VISIBLE_DEVICES=3,7`
  - `--max-length 512`
  - `--batch-size 48`
  - `--eval-batch-size 96`
  - `--epochs 3`
  - `--lr 2e-5`
  - `--fp16`
  - `--class-weight none`
- The transformer script was updated to use `torch.nn.DataParallel` when more
  than one CUDA device is visible. With `CUDA_VISIBLE_DEVICES=3,7`, the script
  logs `data_parallel_devices=[0, 1]`, corresponding to physical GPUs 3 and 7.
- Training log:
  `runs/clinicalbert_head_tail_512w_ce_unweighted/train.log`.

### Training Completed

- `clinicalbert_head_tail_512w_ce_unweighted` completed 3 epochs.
- Best checkpoint was selected from epoch 2 by validation AUPRC.
- Best checkpoint:
  `models/clinicalbert_head_tail_512w_ce_unweighted/best`.
- Metrics:

| Epoch | Val AUPRC | Val AUROC | Val F1 | Test AUPRC | Test AUROC | Test F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4072 | 0.6983 | 0.1756 | 0.4175 | 0.7032 | 0.1903 |
| 2 | 0.4148 | 0.7048 | 0.2380 | 0.4291 | 0.7095 | 0.2543 |
| 3 | 0.4120 | 0.7011 | 0.2533 | 0.4250 | 0.7050 | 0.2601 |

### Result Compared With Previous Best

- Previous best run by validation AUPRC:
  `clinicalbert_256w_ce_unweighted`.
- Previous best: val AUPRC 0.4059, test AUPRC 0.4206, test AUROC 0.7004.
- New best: val AUPRC 0.4148, test AUPRC 0.4291, test AUROC 0.7095.
- Absolute gain:
  - Val AUPRC: +0.0089.
  - Test AUPRC: +0.0085.
  - Test AUROC: +0.0090.

### Information-Use Analysis

- Simply increasing the number of words did not give a large jump because
  Bio_ClinicalBERT still has a 512-token limit. A word-level `head_tail_512w`
  view can still be truncated after WordPiece tokenization, so the tail section
  is not guaranteed to reach the encoder.
- The next improvement was to force separate token budgets for different parts
  of the note. Added `scripts/train_transformer_head_tail_classifier.py`, which
  uses the same ClinicalBERT encoder on note head and note tail separately, then
  concatenates the two representations for classification.

### Two-Tower Training Completed

- Run:
  `clinicalbert_head_tail_twotower_256x2_ce_unweighted`.
- Data:
  `data/processed/readmission_notes.csv.gz`.
- Settings:
  - `CUDA_VISIBLE_DEVICES=3,7`
  - head: first 384 words, tokenized to 256 tokens.
  - tail: last 384 words, tokenized to 256 tokens.
  - `--batch-size 64`
  - `--eval-batch-size 128`
  - `--epochs 3`
  - `--fp16`
  - `--class-weight none`
- Best checkpoint:
  `models/clinicalbert_head_tail_twotower_256x2_ce_unweighted/best`.

| Epoch | Val AUPRC | Val AUROC | Val F1 | Test AUPRC | Test AUROC | Test F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4103 | 0.7021 | 0.1782 | 0.4222 | 0.7066 | 0.1925 |
| 2 | 0.4199 | 0.7084 | 0.2535 | 0.4308 | 0.7123 | 0.2686 |
| 3 | 0.4135 | 0.7053 | 0.2773 | 0.4271 | 0.7075 | 0.2931 |

### New Best Result

- Current best run:
  `clinicalbert_head_tail_twotower_256x2_ce_unweighted`.
- Current best: val AUPRC 0.4199, test AUPRC 0.4308, test AUROC 0.7123.
- Compared with the old 128-word/256-token ClinicalBERT best
  (`clinicalbert_256w_ce_unweighted`):
  - Val AUPRC: +0.0140.
  - Test AUPRC: +0.0102.
  - Test AUROC: +0.0119.

### Next Recommended Improvement

The remaining bottleneck is that only two note regions are encoded. To exploit
the median 1,504-word note length more fully, the next model should encode
multiple 256- or 512-token chunks and aggregate them with max/mean/attention
pooling. This would let the model inspect hospital course, discharge
medications, follow-up instructions, and other middle sections instead of only
head and tail.

## 2026-05-25

### Chunk-Level ClinicalBERT Framework

- Added `scripts/train_transformer_chunk_pooling_classifier.py`.
- The script reads the full processed discharge-summary file:
  `data/processed/readmission_notes.csv.gz`.
- Each note is split into evenly spaced word windows before tokenization. This
  keeps coverage across the beginning, middle, and end of long notes instead of
  relying on tokenizer truncation from the front.
- The default experiment uses 6 chunks, 320 words per chunk, and 256 ClinicalBERT
  tokens per chunk.
- All chunks share one Bio_ClinicalBERT encoder. The note-level classifier can
  aggregate chunk `[CLS]` embeddings with:
  - `mean`
  - `max`
  - `mean_max`
  - `attention`
- Checkpoints store the custom model `state_dict`, tokenizer files, run args,
  and the best validation-AUPRC record under `models/<run_name>/best`.

### Smoke Test Completed

- Run:
  `clinicalbert_chunk_attention_smoke_2x64`.
- Command used physical GPUs 4 and 7:
  `CUDA_VISIBLE_DEVICES=4,7`.
- The script logged `visible_cuda_devices=2` and
  `data_parallel_devices=[0, 1]`, corresponding to physical GPUs 4 and 7.
- Smoke settings:
  - 2 chunks.
  - 80 words per chunk.
  - 64 tokens per chunk.
  - 32 train rows, 128 validation rows, 128 test rows.
  - 1 epoch.
- The smoke run completed successfully and wrote metrics/checkpoint files.

### Formal Chunk-Pooling Training Started

- Run:
  `clinicalbert_chunk_attention_6x256_ce_unweighted`.
- Data:
  `data/processed/readmission_notes.csv.gz`.
- Settings:
  - `CUDA_VISIBLE_DEVICES=4,7`
  - 6 evenly spaced chunks per note.
  - 320 words per chunk, tokenized to 256 tokens.
  - attention pooling over chunk `[CLS]` embeddings.
  - `--batch-size 32`
  - `--eval-batch-size 64`
  - `--epochs 3`
  - `--lr 2e-5`
  - `--fp16`
  - `--class-weight none`
- Training log:
  `runs/clinicalbert_chunk_attention_6x256_ce_unweighted/train.log`.
- Initial GPU check showed both physical GPUs 4 and 7 active without an
  immediate out-of-memory failure.

### Chunk-Pooling Training Completed

- `clinicalbert_chunk_attention_6x256_ce_unweighted` completed 3 epochs.
- Best checkpoint was selected from epoch 2 by validation AUPRC.
- Best checkpoint:
  `models/clinicalbert_chunk_attention_6x256_ce_unweighted/best`.

| Epoch | Val AUPRC | Val AUROC | Val F1 | Test AUPRC | Test AUROC | Test F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.4444 | 0.7263 | 0.1966 | 0.4621 | 0.7311 | 0.2054 |
| 3 | 0.4370 | 0.7223 | 0.3119 | 0.4528 | 0.7272 | 0.3208 |

### New Best Result

- Current best run:
  `clinicalbert_chunk_attention_6x256_ce_unweighted`.
- Current best: val AUPRC 0.4444, test AUPRC 0.4621, test AUROC 0.7311.
- Compared with the previous best
  (`clinicalbert_head_tail_twotower_256x2_ce_unweighted`):
  - Val AUPRC: +0.0245.
  - Test AUPRC: +0.0313.
  - Test AUROC: +0.0188.
- Compared with the old 128-word/256-token ClinicalBERT best
  (`clinicalbert_256w_ce_unweighted`):
  - Val AUPRC: +0.0385.
  - Test AUPRC: +0.0415.
  - Test AUROC: +0.0307.

### Follow-Up Chunk-Pooling Sweep Started

Started a sequential sweep on physical GPUs 4 and 7 to try to improve beyond
`clinicalbert_chunk_attention_6x256_ce_unweighted`.

- Queue script:
  `scripts/run_chunk_pooling_sweep_20260525.sh`.
- Sweep log:
  `runs/chunk_pooling_sweep_20260525/sweep.log`.
- The script runs one experiment at a time to avoid GPU memory contention.

Planned runs:

| Run | Purpose |
| --- | --- |
| `clinicalbert_chunk_attention_8x256_ce_unweighted` | Increase note coverage density with 8 shorter word windows. |
| `clinicalbert_chunk_attention_4x512_ce_unweighted` | Give each chunk a longer 512-token ClinicalBERT context. |
| `clinicalbert_chunk_meanmax_6x256_ce_unweighted` | Test a non-parametric mean+max pooling alternative to attention. |
