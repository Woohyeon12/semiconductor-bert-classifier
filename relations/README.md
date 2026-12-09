# 반도체 관계 추론

개체 추론의 `entities.jsonl`을 받아 문맥 안의 방향성 있는 개체 쌍을 판정합니다. 결과에는 주어·관계·목적어와 해당 판단을 뒷받침한 원문 구간이 함께 들어갑니다. 개체 결과를 그대로 읽으므로 두 모델을 별도 환경에서 실행할 수 있습니다.

## 실행

Python 3.12에서 이 압축을 푼 폴더로 이동합니다. `examples/entities.jsonl`은 개체 모델로 미리 생성해 둔 논문·RFP·특허 예시 3건입니다.

```bash
python -m pip install -r requirements.txt
python run.py verify
python run.py run --input examples/entities.jsonl --output ../example_relations --device cpu
```

직접 처리한 문서는 `--input ../example_entities/entities.jsonl`로 바꾸세요. CUDA용 PyTorch 환경에서는 `--device cuda`, 새로 학습한 앙상블에는 `--weights ../trained_relations/relations.pt`를 사용합니다. 학습한 가중치에 저장된 판정 임계값도 함께 읽습니다.

## 처리

1. 구간별 개체 ID와 원문 문자 위치를 대조합니다. 개체 단계의 `format`, `sections`, `mentions`, `windows`를 보존해야 합니다.
2. 같은 문맥에서 가능한 주어·목적어 쌍을 구성하고 개체 유형에 맞는 관계를 남깁니다. 독립적으로 학습한 헤드 5개의 예측을 종합해 관계 없음과 비교합니다.
3. 문장 경계, 부정·대안 표현, 방향과 명시적 근거를 점검합니다. 문서 안에서 같은 관계는 하나로 묶고 여러 근거는 남깁니다.
4. `relations.jsonl`에는 문서별 `mentions`와 `relations`가 있습니다. 각 관계의 `head`, `predicate_id`, `tail`, `evidence[].quote`를 읽으면 결과를 해석할 수 있습니다. `subject_mention`과 `object_mention`은 문서 안의 `M…` ID를 가리킵니다. `margin`은 모델 점수의 차이입니다. 구간에 따른 목적·요구·실시 문맥은 `context`로 확인합니다.

예를 들어 `절연막 — ON_SUBSTRATE → 기판`은 “절연막이 기판 위에 놓인다”는 방향입니다. RFP에서 추출하면 요구 조건, 특허 청구항에서 추출하면 청구 내용으로 해석합니다. 해당 구간에 통과한 개체 쌍이 없으면 `relations`는 빈 목록입니다.

중단한 실행은 같은 입력·가중치·장치·출력 경로로 다시 시작합니다. 결과 폴더에 문서별 체크포인트와 최종 요약도 남습니다.
