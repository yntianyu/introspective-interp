#!/bin/bash
# Clio entry point for train.py on runpod-california (see clio/train_base_131k.yaml).
# Clio runs it from the unpacked snapshot, with CLIO_JOB_ID, CLIO_ATTEMPT and CLIO_OUTPUT_DIR
# set, the venv built from uv.lock on PATH, and env/secrets.env already sourced.
set -euo pipefail
echo "[clio-train] start: $(date -Iseconds) job=$CLIO_JOB_ID attempt=$CLIO_ATTEMPT max_steps=${MAX_STEPS:-config}"
trap 'echo "[clio-train] end: $(date -Iseconds) job=$CLIO_JOB_ID attempt=$CLIO_ATTEMPT"' EXIT

# CLIO_OUTPUT_DIR is per attempt, so checkpoints live on /workspace under the job id: a
# `clio workload resume` (or a Slurm requeue) finds them and train.py resumes from the newest
# complete one. At ~45 GB each they are far past the 5 GiB outputs upload anyway.
# `resume` only restarts a FAILED or CANCELLED job. To continue another job's run (for example a
# SUCCEEDED one with more steps), `clio workload rerun <id> --set env.CKPT_DIR=<its dir>`.
CKPT_ROOT=${CKPT_ROOT:-/workspace/users/elizabeth-yan/repos/introspective-interp/outputs}
CKPT=${CKPT_DIR:-$CKPT_ROOT/clio-$CLIO_JOB_ID}
mkdir -p "$(dirname "$CKPT")"
echo "[clio-train] checkpoints: $CKPT"

# Clio already sets WANDB_RUN_ID=<job id> and WANDB_RESUME=allow, so attempts share one W&B run.
# Its run files go with the record; without a key W&B logs offline (upload later with wandb sync).
export WANDB_DIR="$CLIO_OUTPUT_DIR"
if [ -z "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE=offline
  echo "[clio-train] WANDB_API_KEY is blank: W&B logs offline under $WANDB_DIR"
fi

ARGS=(--config_path config/feature_descriptions/base_131k_runpod.yaml --output_dir "$CKPT")
if [ -n "${MAX_STEPS:-}" ]; then
  ARGS+=(--max_steps "$MAX_STEPS")
fi

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python train.py "${ARGS[@]}"

# The small results go into the record (outputs.tar.gz); the weights stay in $CKPT.
shopt -s nullglob
preds=("$CKPT"/*_predictions.json)
if [ ${#preds[@]} -gt 0 ]; then
  cp "${preds[@]}" "$CLIO_OUTPUT_DIR"/
fi
ckpts=("$CKPT"/checkpoint-*)
if [ ${#ckpts[@]} -gt 0 ]; then
  last=$(printf '%s\n' "${ckpts[@]##*/}" | sort -V | tail -1)
  cp "$CKPT/$last/trainer_state.json" "$CLIO_OUTPUT_DIR/"
fi
echo "$CKPT" > "$CLIO_OUTPUT_DIR/checkpoint_dir.txt"
