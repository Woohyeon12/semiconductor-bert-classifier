# 반도체 BERT 분류기

반도체 특허·논문·제안요청서(RFP)에서 공정, 소재, 장비, 지표 등의 **개체**를 찾고, 같은 문맥에서 개체 간 **방향성 관계와 원문 근거**를 추출합니다. 두 단계는 독립적으로 실행하며, 개체 결과를 저장해 관계 추론에 다시 사용할 수 있습니다.

기반 모델은 `intfloat/multilingual-e5-small`입니다. 개체 분류기는 학습된 5개 헤드의 예측을 17개 유형·715개 경로의 분류 사전과 결합합니다. 관계 분류기는 5개 헤드로 개체 쌍에 가능한 관계를 평가하고, 구간·방향·원문 근거를 확인합니다.

## 설치와 첫 실행

Python 3.12와 Git LFS가 필요합니다. 아래 예시는 CPU로 논문·RFP·특허 문서 3건을 처리합니다.

```bash
git lfs install
git clone https://github.com/Woohyeon12/semiconductor-bert-classifier.git
cd semiconductor-bert-classifier
git lfs pull
python -m pip install -r requirements.txt
python entities/run.py verify
python relations/run.py verify
python entities/run.py run --input entities/examples/documents.jsonl --output runs/entities --device cpu
python relations/run.py run --input runs/entities/entities.jsonl --output runs/relations --device cpu
```

`runs/entities/entities.jsonl`에는 원문 위치가 있는 개체가, `runs/relations/relations.jsonl`에는 `head`, `predicate_id`, `tail`과 근거 문장 `evidence[].quote`가 저장됩니다. 예를 들어 RFP의 “기판 위에 절연막을 형성하는 공정을 개발해야 한다”에서는 `절연막 → ON_SUBSTRATE → 기판`이 추출됩니다. 번들 예시의 기준 결과는 개체 출현 **18건**, 문서별로 중복을 합친 관계 **6개**입니다.

## 구성

| 폴더 | 내용 |
| --- | --- |
| [entities](entities/README.md) | 원문을 읽어 개체와 위치 추출. 긴 문서는 겹치는 창으로 처리 |
| [relations](relations/README.md) | 저장된 개체 쌍의 관계를 판정하고 근거 구간을 문서별로 통합 |
| [training](training/README.md) | 개체·관계 모델 재학습 코드, 데이터 분할, 재개·검증 방법 |

학습된 인코더, 토크나이저, 두 분류기의 가중치는 Git LFS로 제공합니다. 전체 학습 원문과 라벨은 별도 로컬 학습 패키지에서 연결합니다. 이전에 전달받은 `training.zip`이 있으면 저장소 루트에서 다음과 같이 학습 자산을 복원하고 검증할 수 있습니다.

```bash
python tools/prepare_training.py --archive /path/to/training.zip
python training/run.py verify
```

이후 `python training/run.py fit entities --output runs/fit_entities` 또는 `python training/run.py fit relations --output runs/fit_relations`를 실행합니다. `--smoke --device cpu`를 추가하면 소량의 실제 입력으로 학습과 저장을 점검할 수 있습니다.

## 결과 해석

개체 출현은 같은 단어가 다른 위치에 등장할 때 각각 셉니다. 관계는 같은 문서의 여러 근거를 모아 하나로 묶습니다. 청구항처럼 한 문장에 공정 대상과 기판이 함께 등장하면 둘의 역할이 바뀔 수 있으므로 정확한 판독이 필요한 경우 `evidence[].quote`와 원문 위치를 함께 확인하세요.

기반 모델과 토크나이저의 출처·라이선스는 [NOTICE](entities/NOTICE)에 있습니다.
