#!/bin/bash
# Exp 3.3 전체 실행. GPU가 있으면 자동 사용하고, CPU 4코어에서는 약 10시간 걸린다 (모델 디스크 약 45GB).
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

# 후속 2: 뜻을 통제한 이웃 단어, base 모델 4개 (PLAN.md 참고). 8B는 레이어를 하나씩 올려 실행하며 각각 약 1시간, 디스크 16GB가 든다
[ -f data/semantics.npz ] || python -m src.build_semantics
[ -f data/stimuli_lexicality.jsonl ] || python -m src.build_lexicality
for m in "kakaocorp/kanana-1.5-2.1b-base kanana_2_1b" "Qwen/Qwen3-1.7B-Base qwen3_1_7b_base" \
         "kakaocorp/kanana-1.5-8b-base kanana_8b" "Qwen/Qwen3-8B-Base qwen3_8b_base"; do
  set -- $m
  [ -f "outputs/lexicality/$2/sentence_gaps.parquet" ] || python -m src.run_layerwise --model "$1" --out_dir "outputs/lexicality/$2"
done

# 후속 3: 영어 (PLAN.md 참고). 후속 2와 같은 모델 4개
[ -f data/stimuli_english.jsonl ] || python -m src.build_english
for m in "kakaocorp/kanana-1.5-2.1b-base kanana_2_1b" "Qwen/Qwen3-1.7B-Base qwen3_1_7b_base" \
         "kakaocorp/kanana-1.5-8b-base kanana_8b" "Qwen/Qwen3-8B-Base qwen3_8b_base"; do
  set -- $m
  [ -f "outputs/english/$2/retrieval.parquet" ] || python -m src.run_layerwise --model "$1" --stimuli data/stimuli_english.jsonl --lens \
    --conds clean nonword1 neighbor unrelated unrel_typo neighbor_split unrelated_split --out_dir "outputs/english/$2"
done

# 후속 4: 사람이 실제로 낸 오타 (PLAN.md 참고). 위키백과 두 시점을 비교하므로 약 4GB를 더 내려받는다
for l in ko en; do
  [ -f data/wiki_counts_$l.json ] || python -m src.mine_wiki_typos $l $([ $l = en ] && echo "--old 12 28 --new 6 7 22 23")
  [ -f data/stimuli_real_$l.jsonl ] || python -m src.build_real $l
  for m in "kakaocorp/kanana-1.5-2.1b-base kanana_2_1b" "Qwen/Qwen3-1.7B-Base qwen3_1_7b_base" \
           "kakaocorp/kanana-1.5-8b-base kanana_8b" "Qwen/Qwen3-8B-Base qwen3_8b_base"; do
    set -- $m
    [ -f "outputs/real/$l/$2/behavior.csv" ] || python -m src.run_layerwise --model "$1" --stimuli data/stimuli_real_$l.jsonl \
      --conds clean real synth garble --out_dir "outputs/real/$l/$2"
  done
done

# 후속 5: 헷갈리는 글자로 바뀐 실제 단어 (PLAN.md 참고). 후속 2와 같은 모델 4개
[ -f data/stimuli_confusable.jsonl ] || python -m src.build_confusable
for m in "kakaocorp/kanana-1.5-2.1b-base kanana_2_1b" "Qwen/Qwen3-1.7B-Base qwen3_1_7b_base" \
         "kakaocorp/kanana-1.5-8b-base kanana_8b" "Qwen/Qwen3-8B-Base qwen3_8b_base"; do
  set -- $m
  [ -f "outputs/confusable/$2/behavior.csv" ] || python -m src.run_layerwise --model "$1" --stimuli data/stimuli_confusable.jsonl \
    --conds clean similar random unrelated --out_dir "outputs/confusable/$2"
done

python -m src.analyze
python -m src.explore
python -m src.analyze_tense
python -m src.analyze_lexicality
python -m src.posthoc_lexicality
python -m src.analyze_english
python -m src.posthoc_english
python -m src.analyze_real
python -m src.posthoc_real
python -m src.analyze_confusable
python -m src.posthoc_confusable
echo "[$(date +%T)] done"
