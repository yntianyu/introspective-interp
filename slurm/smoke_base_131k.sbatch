#!/bin/bash
# Smoke test: base_131k in --debug mode (100 samples, no W&B) on 1 GPU.
# Shape follows the-training-cluster-book ch.7 (single-node batch job) and
# ch.11 runpod-california "interactive smoke test" sizing (1/8 of a node).
# Submit from the repo:  mkdir -p /workspace/users/elizabeth-yan/logs && sbatch slurm/smoke_base_131k.sbatch
#SBATCH --job-name=iinterp-debug-1node-1gpu
#SBATCH --partition=gpu-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=/workspace/users/elizabeth-yan/logs/%x-%j.out
#SBATCH --error=/workspace/users/elizabeth-yan/logs/%x-%j.err

# Profile first: secrets.env, shared download caches, per-user TMPDIR/compile caches.
source /workspace/users/elizabeth-yan/env/activate.sh
set -euo pipefail

echo "[slurm] start: $(date -Iseconds) job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
trap 'echo "[slurm] end: $(date -Iseconds) job=$SLURM_JOB_ID"' EXIT

REPO=/workspace/users/elizabeth-yan/repos/introspective-interp
cd "$REPO"
# Repo .env holds no secrets (PYTHONPATH, NLTK_DATA); keys come from secrets.env via activate.sh.
set -a; source .env; set +a

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
# Separate output dir: a debug checkpoint in outputs/base_131k would be picked up
# and resumed by the real training run (slurm/train_base_131k.sbatch).
"$REPO/.venv/bin/python" train.py --config_path config/feature_descriptions/base_131k_runpod.yaml \
  --output_dir "$REPO/outputs/base_131k_debug" --debug
