#!/bin/bash
#SBATCH --job-name=exp32_klue_roberta
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --nodelist=pat-t2
#SBATCH --output=/NAS2/jiholee/typo/logs/exp32_klue_%j.out
#SBATCH --error=/NAS2/jiholee/typo/logs/exp32_klue_%j.err

# Experiment 3.2: Embedding Gap Analysis — klue/roberta-base (sanity check)

ROOT=/home/jiholee/workspace2/typo/experiment_3_2_embedding_gap
DATA=$ROOT/data/korean_typo_synthetic_8cat_4000.jsonl
OUTPUT_DIR=$ROOT/outputs/klue_roberta_base

export HF_HOME=/home/jiholee/workspace2/huggingface_cache
export HF_HUB_CACHE=/home/jiholee/workspace2/huggingface_cache/hub
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

source /NAS2/jiholee/miniforge3/bin/activate pca_qwen

cd $ROOT

python run_exp32.py \
  --config configs/exp32_klue.yaml \
  --data_path $DATA \
  --output_dir $OUTPUT_DIR \
  "$@"
