#!/bin/bash
#SBATCH --job-name=exp32_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --nodelist=pat-t2
#SBATCH --output=/NAS2/jiholee/typo/logs/exp32_smoke_%j.out
#SBATCH --error=/NAS2/jiholee/typo/logs/exp32_smoke_%j.err

# Experiment 3.2: Smoke test — category별 2개씩, 양쪽 모델

ROOT=/home/jiholee/workspace2/typo/experiment_3_2_embedding_gap
DATA=${1:-$ROOT/data/korean_typo_synthetic_8cat_4000.jsonl}

export HF_HOME=/home/jiholee/workspace2/huggingface_cache
export HF_HUB_CACHE=/home/jiholee/workspace2/huggingface_cache/hub
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

source /NAS2/jiholee/miniforge3/bin/activate pca_qwen

cd $ROOT

mkdir -p /NAS2/jiholee/typo/logs

echo "============================================================"
echo "Smoke test — Qwen3-1.7B (2 samples per category)"
echo "============================================================"
python run_exp32.py \
  --config configs/exp32_qwen.yaml \
  --data_path $DATA \
  --max_samples_per_category 2 \
  --output_dir outputs/smoke_qwen

echo ""
echo "============================================================"
echo "Smoke test — KLUE-RoBERTa (2 samples per category)"
echo "============================================================"
python run_exp32.py \
  --config configs/exp32_klue.yaml \
  --data_path $DATA \
  --max_samples_per_category 2 \
  --output_dir outputs/smoke_klue

echo ""
echo "============================================================"
echo "Results"
echo "============================================================"

for MODEL in smoke_qwen smoke_klue; do
  OUT="outputs/$MODEL"
  echo ""
  echo "── $MODEL ──"

  if [ -f "$OUT/skipped_samples.csv" ]; then
    SKIPPED=$(python -c "import pandas as pd; df=pd.read_csv('$OUT/skipped_samples.csv'); print(len(df))" 2>/dev/null || echo "?")
    echo "  Skipped samples: $SKIPPED"
  fi

  if [ -f "$OUT/category_summary_last_layer.csv" ]; then
    echo "  category_summary_last_layer.csv (first 10 rows):"
    python -c "
import pandas as pd
df = pd.read_csv('$OUT/category_summary_last_layer.csv')
pd.set_option('display.max_columns', 8)
pd.set_option('display.width', 120)
print(df.head(10).to_string(index=False))
"
  else
    echo "  [WARNING] category_summary_last_layer.csv not found"
  fi

  if [ -f "$OUT/layerwise_gaps.parquet" ]; then
    echo "  layerwise_gaps.parquet: OK"
  else
    echo "  [WARNING] layerwise_gaps.parquet not found"
  fi

  if ls "$OUT/plots/"*.png &>/dev/null 2>&1; then
    echo "  Plots: $(ls "$OUT/plots/"*.png | wc -l) files"
  else
    echo "  [WARNING] No plots found in $OUT/plots/"
  fi
done

echo ""
echo "Smoke test complete."
