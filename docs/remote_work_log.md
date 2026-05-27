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

### Follow-Up Chunk-Pooling Sweep Completed

- The 2026-05-25 sweep completed all three runs.
- Best follow-up run:
  `clinicalbert_chunk_attention_8x256_ce_unweighted`.
- Best checkpoint:
  `models/clinicalbert_chunk_attention_8x256_ce_unweighted/best`.

| Run | Best Epoch | Val AUPRC | Val AUROC | Test AUPRC | Test AUROC | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clinicalbert_chunk_attention_8x256_ce_unweighted` | 2 | 0.4614 | 0.7367 | 0.4703 | 0.7373 | 0.2381 |
| `clinicalbert_chunk_meanmax_6x256_ce_unweighted` | 2 | 0.4462 | 0.7271 | 0.4586 | 0.7307 | 0.2834 |
| `clinicalbert_chunk_attention_4x512_ce_unweighted` | 2 | 0.4412 | 0.7244 | 0.4553 | 0.7275 | 0.2019 |

Interpretation:

- Increasing coverage from 6 to 8 chunks improved AUPRC substantially.
- Longer 512-token chunks with only 4 coverage points did not help, suggesting
  note-region coverage matters more than per-chunk context length for this
  task.
- `mean_max` pooling improved F1 compared with attention but did not beat
  attention on validation AUPRC.

Compared with the previous best
`clinicalbert_chunk_attention_6x256_ce_unweighted`:

- Val AUPRC: +0.0170.
- Test AUPRC: +0.0082.
- Test AUROC: +0.0062.

### Second Follow-Up Sweep Started

Started a new sequential sweep on physical GPUs 4 and 7 to try to improve
beyond `clinicalbert_chunk_attention_8x256_ce_unweighted`.

- Queue script:
  `scripts/run_chunk_pooling_sweep_20260526.sh`.
- Sweep log:
  `runs/chunk_pooling_sweep_20260526/sweep.log`.

Planned runs:

| Run | Purpose |
| --- | --- |
| `clinicalbert_chunk_attention_10x256_ce_unweighted` | Test whether even denser note coverage improves beyond 8 chunks. |
| `clinicalbert_chunk_attention_8x256_lr1e5_ce_unweighted` | Reduce learning rate to see whether epoch-3 overfitting softens. |
| `clinicalbert_chunk_attention_8x256_dropout02_ce_unweighted` | Increase classifier/dropout regularization around the current best setup. |

### Second Follow-Up Sweep Partial Result

- `clinicalbert_chunk_attention_10x256_ce_unweighted` completed and became the
  new best run.
- Best checkpoint:
  `models/clinicalbert_chunk_attention_10x256_ce_unweighted/best`.

| Run | Best Epoch | Val AUPRC | Val AUROC | Test AUPRC | Test AUROC | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clinicalbert_chunk_attention_10x256_ce_unweighted` | 2 | 0.4653 | 0.7394 | 0.4765 | 0.7406 | 0.2452 |
| `clinicalbert_chunk_attention_8x256_ce_unweighted` | 2 | 0.4614 | 0.7367 | 0.4703 | 0.7373 | 0.2381 |

Compared with `clinicalbert_chunk_attention_8x256_ce_unweighted`:

- Val AUPRC: +0.0039.
- Test AUPRC: +0.0062.
- Test AUROC: +0.0033.

The 8x256 low-learning-rate run is still active. A separate follow-up queue was
prepared to run after the current sweep completes.

Update:

- `clinicalbert_chunk_attention_8x256_lr1e5_ce_unweighted` completed.
- Best epoch was 2, with val AUPRC 0.4576, test AUPRC 0.4674, and test AUROC
  0.7341.
- This did not beat either `10x256` or the original `8x256`, so lowering the
  learning rate is not the next best direction.
- `clinicalbert_chunk_attention_8x256_dropout02_ce_unweighted` is running. At
  epoch 2 it reached val AUPRC 0.4604 and test AUPRC 0.4704, close to but not
  above the original `8x256`, and below `10x256`.

Update:

- `clinicalbert_chunk_attention_8x256_dropout02_ce_unweighted` completed.
- Best epoch was 2, with val AUPRC 0.4604, test AUPRC 0.4704, and test AUROC
  0.7369.
- It did not beat `clinicalbert_chunk_attention_10x256_ce_unweighted`.
- The section-aware queue has started
  `clinicalbert_chunk_section_attention_10x256_ce_unweighted`.

For future ensemble and error-analysis work, `scripts/train_transformer_chunk_pooling_classifier.py`
now writes best-epoch and final validation/test prediction scores for runs that
start after this change:

- `predictions_best_val.csv`
- `predictions_best_test.csv`
- `predictions_final_val.csv`
- `predictions_final_test.csv`

## 2026-05-27

### Overnight Status

- `clinicalbert_chunk_attention_8x256_dropout02_ce_unweighted` completed and
  did not beat `clinicalbert_chunk_attention_10x256_ce_unweighted`.
- The section-aware queue started
  `clinicalbert_chunk_section_attention_10x256_ce_unweighted`.
- Early section-aware results were below the uniform 10x256 baseline:

| Run | Epoch | Val AUPRC | Test AUPRC | Test AUROC |
| --- | ---: | ---: | ---: | ---: |
| `clinicalbert_chunk_section_attention_10x256_ce_unweighted` | 1 | 0.4215 | 0.4337 | 0.7180 |
| `clinicalbert_chunk_section_attention_10x256_ce_unweighted` | 2 | 0.4398 | 0.4556 | 0.7275 |
| `clinicalbert_chunk_attention_10x256_ce_unweighted` | 2 | 0.4653 | 0.4765 | 0.7406 |

Interpretation:

- The simple section-anchor heuristic appears worse than uniform coverage, at
  least for 10 chunks. Continue the queued section/12x experiments for a clean
  comparison, but the strongest direction remains uniform dense coverage.

### Additional Follow-Up Queue Started

Started another wait-queue that will run after the seed/dropout queue finishes.

- Queue script:
  `scripts/run_chunk_pooling_sweep_20260527.sh`.
- Sweep log:
  `runs/chunk_pooling_sweep_20260527/sweep.log`.

Planned runs:

| Run | Purpose |
| --- | --- |
| `clinicalbert_chunk_attnmeanmax_10x256_ce_unweighted` | Combine attention, mean, and max pooling at the current best 10x256 setting. |
| `clinicalbert_chunk_attention_10x256_words160_ce_unweighted` | Test narrower word windows with less token truncation. |
| `clinicalbert_chunk_attention_10x256_words240_ce_unweighted` | Test wider word windows with more local context per chunk. |

### Section-Aware Follow-Up Queue Started

- Added section-aware chunk selection to
  `scripts/train_transformer_chunk_pooling_classifier.py` with
  `--chunk-selection section_uniform`.
- Default selection remains `uniform`, so existing runs are unchanged.
- Queue script:
  `scripts/run_chunk_pooling_sweep_20260526b.sh`.
- The script waits for the active 2026-05-26 sweep to finish, then runs:

| Run | Purpose |
| --- | --- |
| `clinicalbert_chunk_section_attention_10x256_ce_unweighted` | Combine 10-chunk coverage with section anchors around hospital course, meds, follow-up, and disposition. |
| `clinicalbert_chunk_section_attention_8x256_ce_unweighted` | Test whether section anchors help at the previous 8-chunk size. |
| `clinicalbert_chunk_attention_12x256_ce_unweighted` | Test whether uniform coverage continues improving beyond 10 chunks. |

### Latest Remote Results

Checked on 2026-05-27. The best completed run is now:

- `clinicalbert_chunk_attnmeanmax_12x256_ce_unweighted`
- Best checkpoint:
  `models/clinicalbert_chunk_attnmeanmax_12x256_ce_unweighted/best`.

Top completed chunk-pooling runs:

| Run | Best Epoch | Val AUPRC | Val AUROC | Val F1 | Test AUPRC | Test AUROC | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clinicalbert_chunk_attnmeanmax_12x256_ce_unweighted` | 2 | 0.4727 | 0.7420 | 0.3136 | 0.4800 | 0.7428 | 0.3252 |
| `clinicalbert_chunk_attention_14x256_ce_unweighted` | 2 | 0.4704 | 0.7421 | 0.3446 | 0.4788 | 0.7417 | 0.3570 |
| `clinicalbert_chunk_attention_12x256_ce_unweighted` | 2 | 0.4678 | 0.7404 | 0.3451 | 0.4749 | 0.7405 | 0.3597 |
| `clinicalbert_chunk_attention_10x256_dropout02_ce_unweighted` | 2 | 0.4672 | 0.7401 | 0.3466 | 0.4757 | 0.7402 | 0.3575 |
| `clinicalbert_chunk_attention_10x256_seed2027_ce_unweighted` | 2 | 0.4668 | 0.7392 | 0.3445 | 0.4775 | 0.7405 | 0.3543 |
| `clinicalbert_chunk_attention_10x256_ce_unweighted` | 2 | 0.4653 | 0.7394 | 0.2325 | 0.4765 | 0.7406 | 0.2452 |

Compared with the earlier `10x256` best:

- Val AUPRC: +0.0074.
- Test AUPRC: +0.0035.
- Test AUROC: +0.0022.
- Test F1: +0.0800.

Interpretation:

- Dense uniform coverage still dominates the section-aware heuristic.
- Going from 10 to 12-14 chunks improves validation AUPRC.
- Combining attention, mean, and max pooling at 12 chunks is the strongest
  completed configuration so far.

Active remote work:

- 4/7 GPUs are running `clinicalbert_chunk_attention_10x256_seed2028_ce_unweighted`.
- 2/3 GPUs are running `clinicalbert_chunk_attention_12x256_seed2027_ce_unweighted`.
- `scripts/run_chunk_pooling_sweep_20260527.sh` is waiting for the 10x seed
  queue, then will run 10x attention+mean+max and word-window ablations.
- `scripts/run_chunk_pooling_sweep_20260527b.sh` used free GPUs 2/3 because
  GPUs 4/7 were occupied, and already completed 14x attention and 12x
  attention+mean+max before starting the 12x seed run.
