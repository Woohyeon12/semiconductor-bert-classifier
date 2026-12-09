# 반도체 개체 추론

특허·논문·제안요청서(RFP)의 원문에서 재료, 구조물, 공정, 장비, 성능 지표 등의 개체를 찾습니다. 같은 개체가 다른 구절에 다시 나오면 위치별로 보존합니다. 출력한 JSONL을 그대로 관계 추론에 전달할 수 있습니다.

## 실행

Python 3.12의 새 가상환경에서 이 압축을 푼 폴더로 이동합니다. 세 패키지의 의존성 버전은 같습니다. 같은 가상환경을 사용할 수 있습니다. 설치 후에는 번들 안의 가중치와 토크나이저를 사용합니다.

```bash
python -m pip install -r requirements.txt
python run.py verify
python run.py run --input examples/documents.jsonl --output ../example_entities --device cpu
```

CPU에서는 기본 명령 그대로 실행합니다. CUDA용 PyTorch가 설치된 환경에서는 `--device cuda`를 사용합니다. 새로 학습한 모델을 적용하려면 마지막 명령에 `--weights ../trained_entities/entities.pt`를 추가합니다.

## 입력

JSONL은 한 줄에 문서 하나입니다. `doc_id`는 입력 전체에서 유일해야 합니다. `doc_type`은 `patent`, `paper`, `rfp` 중 하나입니다. 특허는 제목·초록·청구항을, 논문은 방법·결과 등 본문 구간을, RFP는 요구사항·납품 조건을 나눠 넣으면 출력에서 원래 위치를 확인하기 쉽습니다.

```json
{"doc_id":"rfp-example","doc_type":"rfp","title":"절연막 공정 개발","requirements":["기판 위에 절연막을 형성하는 공정을 개발해야 한다."]}
```

`--input`은 JSON·JSONL·JSONL.GZ 파일과 폴더를 받습니다. 텍스트가 들어 있는 PDF·DOCX·HWPX 및 TXT·MD는 `--type paper`처럼 유형을 지정합니다. 이미지 스캔 PDF에는 먼저 OCR이 필요합니다. 입력 폴더 바깥에 결과 폴더를 둡니다.

## 처리와 결과

1. 문서를 제목·청구항 등 구간으로 분할합니다. 긴 구간은 겹치는 창으로 읽어 원문 위치를 보존합니다.
2. 기본 `hybrid` 모드는 반도체 분류 사전과 재학습한 E5 기반 개체 모델 5개의 예측을 병합합니다. `--entity-mode reference`는 비교용 사전·문맥 규칙 모드입니다.
3. `entities.jsonl`의 `mentions`에는 개체 ID, 표면형, 유형, 분류 경로, 구간 ID, 시작·끝 위치가 있습니다. 위치는 해당 구간 텍스트의 유니코드 문자 인덱스이며 시작 포함·끝 미포함입니다. `sections`와 `windows`는 다음 단계에서 동일한 문맥으로 개체 쌍을 만들 때 씁니다. 이 항목을 함께 전달하세요.
4. `summary.json`에는 문서 수와 개체 출현 수가, `checkpoint.sqlite3`에는 문서별 완료 상태가 저장됩니다. 중단 후 같은 입력·가중치·장치·출력 경로로 다시 실행하면 완료 문서를 건너뜁니다. 다른 조건의 비교 실행에는 새 출력 폴더를 씁니다.

이 패키지에는 기본 E5 인코더, 토크나이저, 분류 사전, 학습된 개체 헤드가 들어 있습니다.
