#!/bin/bash
#SBATCH --job-name=exp32_analysis
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --nodelist=pat-t7
#SBATCH --output=/NAS2/jiholee/typo/logs/exp32_analysis_%j.out
#SBATCH --error=/NAS2/jiholee/typo/logs/exp32_analysis_%j.err

# Experiment 3.2: Post-hoc analysis — advanced plots, tokenizer, attention
# Usage:
#   sbatch scripts/run_analysis.sh               # plots + tokenizer only
#   sbatch scripts/run_analysis.sh --run_attention  # + attention (slower)

ROOT=/home/jiholee/workspace2/typo/experiment_3_2_embedding_gap

export HF_HOME=/home/jiholee/workspace2/huggingface_cache
export HF_HUB_CACHE=/home/jiholee/workspace2/huggingface_cache/hub
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

source /NAS2/jiholee/miniforge3/bin/activate pca_qwen

cd $ROOT

echo "=== Qwen3-1.7B analysis ==="
python run_analysis.py \
  --config configs/exp32_qwen.yaml \
  --output_dir outputs/qwen3_1_7b \
  --data_path data/korean_typo_synthetic_8cat_4000.jsonl \
  "$@"

echo ""
echo "=== KLUE-RoBERTa analysis ==="
python run_analysis.py \
  --config configs/exp32_klue.yaml \
  --output_dir outputs/klue_roberta_base \
  --data_path data/korean_typo_synthetic_8cat_4000.jsonl \
  "$@"
