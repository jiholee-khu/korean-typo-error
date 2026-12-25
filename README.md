# 한국어 오타는 LLM 안에서 어떻게 처리되는가

사람은 "학꾜에 갔다"를 읽고 바로 "학교"를 떠올린다. 언어 모델도 그럴까?
이 레포는 한국어 오타가 LLM의 내부 표현과 출력에 주는 영향을 재고, 모델이 오타를 정말 **복원**하는지
아니면 글자가 겹쳐서 **비슷해 보일 뿐**인지 통제 실험으로 가른다.

## 지금까지의 결과

1. **레이어를 지나며 정상/오타의 표현 차이(gap)가 줄어드는 것은 복원의 증거가 아니다.**
   아무 관련 없는 단어로 바꿔도 gap은 비슷하게 줄어든다(Qwen3-1.7B에서 오타 68%, 무관한 단어 76%).
2. **오타에도 원래 단어의 정보가 남아 있다.** 시험한 세 모델 모두 다른 단어의 오타보다 원래 단어의 오타에서 원문에 가깝게 동작한다.
3. **소리 나는 대로 쓴 오타(학교→학꾜)가 출력에서 더 잘 복원된다는 증거는 없다.** 초기 레이어에서는 더 잘 식별되지만,
   그 이점의 상당 부분은 발음이 아니라 ㄱ/ㄲ처럼 비슷한 자모로 설명된다.
4. **오타라서 특별히 복원되는가? — 재검증 중.** 처음에는 증거가 없다고 보았으나, 비교에 쓴 이웃 단어에 뜻이 가까운 쌍이
   섞여 있던 것을 발견했다. 뜻을 통제한 새 단어 600개와 8B 모델로 확인하고 있다.

![레이어별 raw gap: 오타, 한 글자 다른 실제 단어, 무관한 단어](experiment_3_3_typo_recovery/outputs/plots/fig3_raw_gap.png)

*원래 단어와의 코사인 거리. 오타(초록)뿐 아니라 무관한 단어(회색)도 레이어를 지나며 함께 줄어든다.*

## 구성

| 폴더 | 질문 | 내용 |
|---|---|---|
| [`experiment_3_2_embedding_gap`](experiment_3_2_embedding_gap) | 오타는 내부 표현을 얼마나 바꾸는가? | 오류 유형 5종의 레이어별 gap 측정 (Qwen3-1.7B, KLUE-RoBERTa). [`audit/`](experiment_3_2_embedding_gap/audit)에 표본 수·정규화 점검 결과 |
| [`experiment_3_3_typo_recovery`](experiment_3_3_typo_recovery) | 모델은 오타를 복원하는가? | 이웃 단어·무관한 단어·발음·토큰화를 통제한 실험. 설계와 결과는 [README](experiment_3_3_typo_recovery/README.md), 분석 전에 고정한 판정 기준은 [PLAN](experiment_3_3_typo_recovery/PLAN.md) |

## 실행

```bash
cd experiment_3_3_typo_recovery
pip install -r requirements.txt
bash scripts/run_all.sh     # 중단해도 이어서 실행된다. GPU 없이도 가능
pytest tests
```

Exp 3.2의 원본 데이터셋(`korean_typo_synthetic_8cat_4000.csv`)은 레포에 없어서, 다시 돌리려면
`experiment_3_2_embedding_gap/data/`에 직접 넣어야 한다. Exp 3.3의 자극은 스크립트가 공개 데이터로 만든다.

## 데이터와 모델

- 문장: [KLUE](https://huggingface.co/datasets/klue/klue) (CC BY-SA 4.0). 의미 유사도: [한국어 위키백과](https://huggingface.co/datasets/wikimedia/wikipedia) (CC BY-SA)
- 모델: Qwen3, Kanana-1.5, KLUE-RoBERTa. 정확한 이름은 각 실험 README 참고
