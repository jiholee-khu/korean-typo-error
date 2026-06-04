#!/bin/bash
#SBATCH --job-name=exp32_qwen3_1_7b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --nodelist=pat-t2
#SBATCH --output=/NAS2/jiholee/typo/logs/exp32_qwen_%j.out
#SBATCH --error=/NAS2/jiholee/typo/logs/exp32_qwen_%j.err

# Experiment 3.2: Embedding Gap Analysis — Qwen/Qwen3-1.7B

ROOT=/home/jiholee/workspace2/typo/experiment_3_2_embedding_gap
DATA=$ROOT/data/korean_typo_synthetic_8cat_4000.jsonl
OUTPUT_DIR=$ROOT/outputs/qwen3_1_7b

export HF_HOME=/home/jiholee/workspace2/huggingface_cache
export HF_HUB_CACHE=/home/jiholee/workspace2/huggingface_cache/hub
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

source /NAS2/jiholee/miniforge3/bin/activate pca_qwen

cd $ROOT

python run_exp32.py \
  --config configs/exp32_qwen.yaml \
  --data_path $DATA \
  --output_dir $OUTPUT_DIR \
  "$@"
