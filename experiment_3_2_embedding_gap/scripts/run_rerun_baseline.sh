#!/bin/bash
#SBATCH --job-name=exp32_baseline_rerun
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --nodelist=pat-t4
#SBATCH --output=/NAS2/jiholee/typo/logs/exp32_baseline_rerun_%j.out
#SBATCH --error=/NAS2/jiholee/typo/logs/exp32_baseline_rerun_%j.err

# Experiment 3.2 full rerun — adds baseline_gap / span_context_gap / relative_gap
# then runs post-hoc analysis (tokenizer + attention + new baseline plots) for both models

ROOT=/home/jiholee/workspace2/typo/experiment_3_2_embedding_gap
DATA=$ROOT/data/korean_typo_synthetic_8cat_4000.jsonl

export HF_HOME=/home/jiholee/workspace2/huggingface_cache
export HF_HUB_CACHE=/home/jiholee/workspace2/huggingface_cache/hub
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

source /NAS2/jiholee/miniforge3/bin/activate pca_qwen

cd $ROOT

set -e  # abort on first error

# ── 1. Qwen3-1.7B experiment ──────────────────────────────────────────────────
echo "================================================================"
echo "[1/4] Qwen3-1.7B — embedding gap experiment (with baseline_gap)"
echo "================================================================"
python run_exp32.py \
  --config configs/exp32_qwen.yaml \
  --data_path $DATA \
  --output_dir outputs/qwen3_1_7b

# ── 2. KLUE-RoBERTa experiment ────────────────────────────────────────────────
echo ""
echo "================================================================"
echo "[2/4] KLUE-RoBERTa — embedding gap experiment (with baseline_gap)"
echo "================================================================"
python run_exp32.py \
  --config configs/exp32_klue.yaml \
  --data_path $DATA \
  --output_dir outputs/klue_roberta_base

# ── 3. Qwen3 analysis (plots + tokenizer + attention + baseline plots) ─────────
echo ""
echo "================================================================"
echo "[3/4] Qwen3-1.7B — post-hoc analysis"
echo "================================================================"
python run_analysis.py \
  --config configs/exp32_qwen.yaml \
  --output_dir outputs/qwen3_1_7b \
  --data_path $DATA \
  --run_attention \
  --attention_samples_per_category 20

# ── 4. KLUE analysis ──────────────────────────────────────────────────────────
echo ""
echo "================================================================"
echo "[4/4] KLUE-RoBERTa — post-hoc analysis"
echo "================================================================"
python run_analysis.py \
  --config configs/exp32_klue.yaml \
  --output_dir outputs/klue_roberta_base \
  --data_path $DATA \
  --run_attention \
  --attention_samples_per_category 20

echo ""
echo "================================================================"
echo "All done. Results:"
echo "  outputs/qwen3_1_7b/plots_advanced/"
echo "  outputs/klue_roberta_base/plots_advanced/"
echo "================================================================"
