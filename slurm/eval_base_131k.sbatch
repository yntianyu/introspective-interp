#!/bin/bash
# Evaluate a released (or local) explainer on base_131k's 1,600 held-out SAE features,
# scored by the LM judge (gpt-4.1-mini). Shape follows the-training-cluster-book ch.7
# (single-node batch job) and ch.11 runpod-california 1-GPU sizing.
# Submit from the repo:
#   mkdir -p /workspace/users/elizabeth-yan/logs && sbatch slurm/eval_base_131k.sbatch
# Another model:
#   sbatch --export=ALL,MODEL=Transluce/features_explain_llama3.1_8b_llama3_8b slurm/eval_base_131k.sbatch
# The model must already be in the shared HF cache (the profile sets HF_HUB_OFFLINE=1).
#SBATCH --job-name=iinterp-eval-1node-1gpu
#SBATCH --partition=gpu-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/workspace/users/elizabeth-yan/logs/%x-%j.out
#SBATCH --error=/workspace/users/elizabeth-yan/logs/%x-%j.err

# Profile first: secrets.env, shared download caches, per-user TMPDIR/compile caches.
source /workspace/users/elizabeth-yan/env/activate.sh
set -euo pipefail

MODEL=${MODEL:-Transluce/features_explain_llama3.1_8b_llama3.1_8b}
REPO=/workspace/users/elizabeth-yan/repos/introspective-interp
OUT="$REPO/outputs/eval/base_131k/${MODEL##*/}"

echo "[slurm] start: $(date -Iseconds) job=$SLURM_JOB_ID node=$(hostname) model=$MODEL out=$OUT"
trap 'echo "[slurm] end: $(date -Iseconds) job=$SLURM_JOB_ID"' EXIT

cd "$REPO"
# Repo .env holds no secrets (PYTHONPATH, NLTK_DATA); keys come from secrets.env via activate.sh.
set -a; source .env; set +a

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
"$REPO/.venv/bin/python" evaluate.py \
  --config config/feature_descriptions/base_131k_runpod.yaml \
  --target_model_path meta-llama/Llama-3.1-8B \
  --task features_explain \
  --model_path "$MODEL" \
  --output_dir "$OUT" \
  --batch_size 64
