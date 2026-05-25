#!/usr/bin/env bash
set -u

PROJECT_DIR=${PROJECT_DIR:-/home/mamingyi/MedReadmission-LLM}
MODEL_PATH=${MODEL_PATH:-/home/mamingyi/.cache/huggingface/hub/models--emilyalsentzer--Bio_ClinicalBERT/snapshots/d5892b39a4adaed74b92212a44081509db72f87b}
CUDA_DEVICES=${CUDA_DEVICES:-4,7}

cd "$PROJECT_DIR" || exit 1
mkdir -p runs/chunk_pooling_sweep_20260525
SWEEP_LOG="runs/chunk_pooling_sweep_20260525/sweep.log"

run_one() {
  local run_name=$1
  shift
  local run_dir="runs/${run_name}"
  mkdir -p "$run_dir"

  if [[ -f "${run_dir}/metrics.json" ]]; then
    echo "[$(date '+%F %T')] skip ${run_name}: metrics.json already exists" | tee -a "$SWEEP_LOG"
    return 0
  fi

  echo "[$(date '+%F %T')] start ${run_name}" | tee -a "$SWEEP_LOG"
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python scripts/train_transformer_chunk_pooling_classifier.py \
    --data data/processed/readmission_notes.csv.gz \
    --label readmit_30d \
    --run-name "$run_name" \
    --model-name "$MODEL_PATH" \
    "$@" > "${run_dir}/train.log" 2>&1
  local status=$?

  if [[ $status -eq 0 ]]; then
    echo "[$(date '+%F %T')] done ${run_name}" | tee -a "$SWEEP_LOG"
  else
    echo "[$(date '+%F %T')] failed ${run_name} status=${status}" | tee -a "$SWEEP_LOG"
  fi
  return 0
}

run_one clinicalbert_chunk_attention_8x256_ce_unweighted \
  --num-chunks 8 \
  --chunk-words 240 \
  --chunk-max-length 256 \
  --pooling attention \
  --batch-size 24 \
  --eval-batch-size 48 \
  --epochs 3 \
  --lr 2e-5 \
  --weight-decay 0.01 \
  --warmup-ratio 0.06 \
  --dropout 0.1 \
  --num-workers 6 \
  --fp16 \
  --class-weight none

run_one clinicalbert_chunk_attention_4x512_ce_unweighted \
  --num-chunks 4 \
  --chunk-words 640 \
  --chunk-max-length 512 \
  --pooling attention \
  --batch-size 12 \
  --eval-batch-size 24 \
  --epochs 3 \
  --lr 2e-5 \
  --weight-decay 0.01 \
  --warmup-ratio 0.06 \
  --dropout 0.1 \
  --num-workers 6 \
  --fp16 \
  --class-weight none

run_one clinicalbert_chunk_meanmax_6x256_ce_unweighted \
  --num-chunks 6 \
  --chunk-words 320 \
  --chunk-max-length 256 \
  --pooling mean_max \
  --batch-size 32 \
  --eval-batch-size 64 \
  --epochs 3 \
  --lr 2e-5 \
  --weight-decay 0.01 \
  --warmup-ratio 0.06 \
  --dropout 0.1 \
  --num-workers 6 \
  --fp16 \
  --class-weight none

echo "[$(date '+%F %T')] sweep complete" | tee -a "$SWEEP_LOG"
