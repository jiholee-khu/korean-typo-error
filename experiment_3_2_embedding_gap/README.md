# Experiment 3.2: Embedding Gap Analysis

## 목적

정상 문장(`clean_sentence`)과 오타 문장(`typo_sentence`)을 동일한 모델에 입력하고,
target span의 hidden representation 차이를 **layer-wise**로 측정한다.

```
Gap_l = 1 - cosine(h_l(clean span), h_l(typo span))
```

Intra-token 오류 category 1–5를 대상으로 한다.

| category_id | 의미 |
|---|---|
| 1 | 자모 교란 |
| 2 | 음운 변동 |
| 3 | 시각적 유사/오타자 |
| 4 | 구어체 축약 |
| 5 | 음성인식/자동생성 오류 |

---

## 모델

### Main model: Qwen/Qwen3-1.7B

**중요 — Qwen gap 해석 주의점:**

> Qwen은 decoder-only causal LM이므로, 본 실험의 embedding gap은 encoder-style bidirectional
> semantic representation gap이 아니라, clean input과 typo input이 target LLM 내부에서 유도하는
> causal hidden representation의 변화량이다.  
> 즉, "모델이 해당 token을 처리할 때 앞의 context를 causal하게 참조한 결과"가 오타 입력에 의해
> 얼마나 달라지는지를 측정한다.

### Auxiliary sanity check: klue/roberta-base

> Because decoder-only LLM hidden states are harder to interpret than encoder representations,
> we additionally report KLUE-RoBERTa results as an encoder-based sanity check.

KLUE-RoBERTa는 bidirectional encoder이므로 target span representation 비교가 더 직관적이다.
Qwen 결과의 sanity check로 함께 보고한다.

---

## Representation 정의

| type | 정의 |
|---|---|
| `span_mean` | target span 토큰들의 hidden state 평균 |
| `span_last` | target span의 마지막 토큰 hidden state (causal LM에서 특히 중요) |
| `post_span` | target span 직후의 첫 번째 non-special 토큰 hidden state |

`post_span`이 없으면 `span_last`로 대체하고 `post_span_fallback=True`로 기록한다.

---

## Layer index 규칙

| layer_idx | 의미 |
|---|---|
| 0 | embedding layer 출력 |
| 1 | 첫 번째 transformer layer 출력 |
| … | … |
| N | 마지막 transformer layer 출력 (= `num_layers`) |

`num_layers` 컬럼 = transformer layer 수 (hidden_states tuple 길이 - 1).

---

## 주요 해석

- **높은 gap**: 오타가 모델 내부 표현을 크게 변형함
- **낮은 gap**: 모델이 오타 표현을 clean 표현과 유사하게 유지함
- **convergence** = `gap_embedding - gap_last`  
  → 양수: layer를 지나며 오타 표현이 clean 쪽으로 수렴  
  → 음수: layer를 지나며 격차가 오히려 벌어짐

---

## HuggingFace 캐시

모든 모델/토크나이저는 아래 경로에 저장된다.

```
~/workspace2/huggingface_cache
```

`~/.cache/huggingface`에는 저장하지 않는다.

---

## 실행

```bash
# Qwen3-1.7B 전체 실행
python run_exp32.py \
  --config configs/exp32_qwen.yaml \
  --data_path data/korean_typo_synthetic_8cat_4000.csv

# KLUE-RoBERTa 전체 실행
python run_exp32.py \
  --config configs/exp32_klue.yaml \
  --data_path data/korean_typo_synthetic_8cat_4000.csv

# 스모크 테스트 (카테고리별 2개)
bash scripts/run_smoke_test.sh

# CLI 인자로 override 가능
python run_exp32.py \
  --config configs/exp32_qwen.yaml \
  --data_path data/korean_typo_synthetic_8cat_4000.csv \
  --max_samples_per_category 50 \
  --output_dir outputs/qwen_small \
  --context_mode sentence
```

### CLI 인자

| 인자 | 설명 |
|---|---|
| `--config` | YAML 설정 파일 경로 (필수) |
| `--data_path` | 데이터셋 CSV 경로 |
| `--model_name` | 모델 이름 (config override) |
| `--model_type` | `causal_lm` 또는 `encoder` |
| `--output_dir` | 결과 저장 디렉토리 |
| `--category_ids` | 쉼표 구분 (예: `1,2,3,4,5`) |
| `--max_samples_per_category` | 카테고리별 최대 샘플 수 |
| `--batch_size` | 배치 크기 (현재 모델 호출은 1개씩 처리) |
| `--context_mode` | `sentence` / `strong_sentence` / `target_only` |
| `--cache_dir` | HuggingFace 캐시 디렉토리 |
| `--seed` | 랜덤 시드 |

CLI 인자가 YAML config보다 우선한다.

---

## Output 파일

```
outputs/<model_name>/
  layerwise_gaps.parquet     # 전체 layer-wise gap (long format)
  layerwise_gaps.csv         # 동일 (CSV)
  sample_summary.csv         # 샘플별 embedding/mid/last layer gap 요약
  category_layer_summary.csv # 카테고리×representation×layer 통계
  category_summary_last_layer.csv  # 마지막 layer 기준 카테고리 통계
  skipped_samples.csv        # 처리 실패 샘플 목록
  plots/
    layerwise_span_mean_by_category.png
    layerwise_span_last_by_category.png
    layerwise_post_span_by_category.png
    last_layer_gap_boxplot_by_category.png
    fragmentation_vs_last_gap_span_mean.png
```

### layerwise_gaps 컬럼

| 컬럼 | 설명 |
|---|---|
| `id`, `split` | 샘플 식별자 |
| `model_name`, `model_type` | 모델 정보 |
| `category_id`, `subcategory_ko/en`, `error_rule` | 오류 분류 |
| `layer_idx` | 레이어 인덱스 (0=embedding) |
| `num_layers` | 총 transformer 레이어 수 |
| `representation_type` | `span_mean` / `span_last` / `post_span` |
| `gap` | 1 - cosine_similarity |
| `cosine_similarity` | clean vs typo 벡터 코사인 유사도 |
| `clean_text`, `typo_text` | 입력 문장 |
| `clean_seq_len`, `typo_seq_len` | 토큰 시퀀스 길이 |
| `seq_len_delta` | typo_seq_len - clean_seq_len |
| `clean_span_token_count`, `typo_span_token_count` | target span 토큰 수 |
| `span_token_count_delta` | 토큰 수 차이 |
| `clean_span_tokens`, `typo_span_tokens` | span 토큰 문자열 (JSON) |
| `clean_span_token_ids`, `typo_span_token_ids` | span 토큰 ID (JSON) |
| `post_span_fallback` | post_span이 span_last로 대체됐는지 여부 |

---

## 프로젝트 구조

```
experiment_3_2_embedding_gap/
  run_exp32.py           # CLI 진입점
  requirements.txt
  configs/
    exp32_qwen.yaml
    exp32_klue.yaml
  scripts/
    run_exp32_qwen.sh
    run_exp32_klue.sh
    run_smoke_test.sh
  src/
    hf_cache.py          # HF 캐시 경로 설정
    config.py            # YAML + CLI 설정 로드
    data_loader.py       # 데이터셋 로드 및 필터링
    model_loader.py      # 모델/토크나이저 로드
    span_alignment.py    # 문자 span → 토큰 인덱스 변환
    metrics.py           # cosine gap 계산
    runner.py            # 실험 메인 루프
    summarize.py         # 요약 CSV 생성
    plots.py             # matplotlib 시각화
  data/                  # 데이터셋 위치 (직접 복사)
  outputs/               # 결과 저장
```
