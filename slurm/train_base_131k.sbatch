#!/bin/bash
# Full base_131k training: Llama-3.1-8B learns to explain its SAE features, on one B200.
# make_model loads with device_map="auto" and the code has no DDP path, so the run is
# single-process; giving it more GPUs would split layers across them, not speed it up.
#
# Preemption-safe: when a gpu-high job needs the node, Slurm requeues this job (same job
# ID) and train.py resumes from the newest complete checkpoint in OUT (one every
# save_steps). If it hits --time instead, submit it again and it resumes the same way.
#
# Submit from the repo:
#   mkdir -p /workspace/users/elizabeth-yan/logs && sbatch slurm/train_base_131k.sbatch
# Timing run first, into its own folder (delete that folder afterwards, about 60 GB):
#   sbatch --time=02:00:00 --export=ALL,MAX_STEPS=300,OUT=/workspace/users/elizabeth-yan/repos/introspective-interp/outputs/base_131k_timing slurm/train_base_131k.sbatch
# Discard existing checkpoints in OUT and start over:
#   sbatch --export=ALL,FROM_SCRATCH=1 slurm/train_base_131k.sbatch
#SBATCH --job-name=iinterp-train-1node-1gpu
#SBATCH --partition=gpu-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/workspace/users/elizabeth-yan/logs/%x-%j.out
#SBATCH --error=/workspace/users/elizabeth-yan/logs/%x-%j.err

# Profile first: secrets.env, shared download caches, per-user TMPDIR/compile caches.
source /workspace/users/elizabeth-yan/env/activate.sh
set -euo pipefail

REPO=/workspace/users/elizabeth-yan/repos/introspective-interp
CONFIG=config/feature_descriptions/base_131k_runpod.yaml
OUT=${OUT:-$REPO/outputs/base_131k}

echo "[slurm] start: $(date -Iseconds) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) out=$OUT"
trap 'echo "[slurm] end: $(date -Iseconds) job=$SLURM_JOB_ID"' EXIT

cd "$REPO"
# Repo .env holds no secrets (PYTHONPATH, NLTK_DATA); keys come from secrets.env via activate.sh.
set -a; source .env; set +a

# W&B logs under WANDB_ENTITY (patronusai, set in secrets.env). Per the cluster book ch.5,
# keep run files out of the repo root and upload staging out of the shared /root.
# WANDB_DIR is not OUT itself because train.py deletes OUT when starting fresh.
export WANDB_DIR="$REPO/outputs/wandb"
export WANDB_DATA_DIR=/workspace/users/elizabeth-yan/.cache/wandb-data
mkdir -p "$WANDB_DIR" "$WANDB_DATA_DIR"
if [ -z "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE=offline
  echo "[slurm] WANDB_API_KEY is blank: W&B logs offline under $WANDB_DIR (upload later with wandb sync)"
fi

ARGS=(--config_path "$CONFIG" --output_dir "$OUT")
if [ -n "${MAX_STEPS:-}" ]; then
  ARGS+=(--max_steps "$MAX_STEPS")
fi
# Only on the first start: a requeued restart must resume, not wipe its checkpoints.
if [ "${FROM_SCRATCH:-0}" = 1 ] && [ "${SLURM_RESTART_COUNT:-0}" = 0 ]; then
  ARGS+=(--from_scratch)
fi

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
"$REPO/.venv/bin/python" train.py "${ARGS[@]}"
