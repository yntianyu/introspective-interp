#!/bin/bash
# Clio entry point for evaluate.py on runpod-california (see clio/eval_base_131k.yaml).
# Scores an explainer on base_131k's held-out SAE features with the gpt-4.1-mini judge.
# MODEL is a Hugging Face id already in the shared cache (HF_HUB_OFFLINE=1 comes from
# secrets.env), or a model directory on /workspace.
set -euo pipefail
: "${MODEL:?set MODEL in the config env}"
echo "[clio-eval] start: $(date -Iseconds) job=$CLIO_JOB_ID attempt=$CLIO_ATTEMPT model=$MODEL"
trap 'echo "[clio-eval] end: $(date -Iseconds) job=$CLIO_JOB_ID attempt=$CLIO_ATTEMPT"' EXIT

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
# Predictions land in CLIO_OUTPUT_DIR, so they upload with the record; the score is in the log.
python evaluate.py \
  --config config/feature_descriptions/base_131k_runpod.yaml \
  --target_model_path meta-llama/Llama-3.1-8B \
  --task features_explain \
  --model_path "$MODEL" \
  --output_dir "$CLIO_OUTPUT_DIR" \
  --batch_size 64
