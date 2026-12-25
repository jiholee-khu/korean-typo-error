#!/bin/bash
# Exp 3.3 전체 실행. GPU가 있으면 자동 사용하고, CPU 4코어에서는 약 2시간 걸린다.
# 다시 계산하려면 해당 outputs 파일을 지우고 실행한다.
# Usage: bash scripts/run_all.sh   (HF_HOME은 원하는 캐시 경로로 미리 export)
set -e
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
[ -f data/stimuli.jsonl ] || python -m src.build_stimuli

declare -A OUT=([run_behavior]=behavior.csv [run_lexicon]=lexicon.parquet [run_patching]=patching.csv)
NAMES=(qwen3_0_6b qwen3_1_7b kanana_2_1b)
IDS=(Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B kakaocorp/kanana-1.5-2.1b-base)
for stage in run_behavior run_lexicon run_patching; do
  for i in 0 1 2; do
    [ -f "outputs/${NAMES[$i]}/${OUT[$stage]}" ] && continue   # 중단 지점부터 재개
    echo "[$(date +%T)] $stage ${NAMES[$i]}"
    python -m src.$stage --model "${IDS[$i]}" --out_dir "outputs/${NAMES[$i]}"
  done
  if [ $stage = run_lexicon ]; then
    python -m src.run_lexicon --model klue/roberta-base --encoder --out_dir outputs/klue_roberta_base
  fi
done

# 후속 1: 경음 통제 (PLAN.md 참고)
[ -f data/stimuli_tense.jsonl ] || python -m src.build_tense_control
for i in 0 1 2; do
  [ -f "outputs/tense/${NAMES[$i]}/lexicon.parquet" ] && continue
  python -m src.run_lexicon --model "${IDS[$i]}" --stimuli data/stimuli_tense.jsonl --out_dir "outputs/tense/${NAMES[$i]}"
done

python -m src.analyze
python -m src.explore
python -m src.analyze_tense
echo "[$(date +%T)] done"
