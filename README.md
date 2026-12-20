# 분실물 자동인증 시스템 (Delhi Metro Lost & Found)

기획서 「분실물 자동인증 시스템 — 구현 상세 & 현실성 검토 보고서」를 그대로 구현한 프로젝트입니다.
사용자 문장 하나로 13,713건의 분실물 DB에서 후보를 찾고(1:N 검색), 각 후보를 threshold로
판정(1:1 검증)하는 **2-stage 파이프라인**입니다.

```
사용자 문장 ─→ 슬롯 추출(NER) ─→ 4개 스코어 계산 ─→ ① 검색: top-k 축소 ─→ ② 검증: LR + threshold
              (규칙 ↔ BiLSTM-CRF)  S_item S_attr        (고정 가중치)        (결측 지시자 포함)
                                   S_loc  S_date
```

## 폴더 안내

| 폴더 | 내용 |
| --- | --- |
| [src/](src) | 텍스트 검색·검증 파이프라인과 [사진 분류 코드](src/image) |
| [scripts/](scripts) | 전체 실행, 사람 평가, 데이터 한글화·보정 |
| [backend/](backend) | FastAPI 서버, 데모 화면, Docker 설정 |
| [data/](data) | 원본과 한글화한 CSV, 평가 문장 |
| [notebooks/](notebooks) | 단계별 실행 노트북 |
| [outputs/](outputs) | 학습 모델과 평가 결과 |

## 실행 방법

```bash
pip install -r requirements.txt
# data/delhimetrorail.csv 동봉됨 (출처·라이선스는 아래 '데이터 출처' 참고)

python scripts/run_pipeline.py            # 전체: EDA → 합성 → NER 학습 → 검색/검증 평가 → 모델 저장 (~1분, CPU)
python scripts/run_pipeline.py --skip-ner # BiLSTM-CRF 학습 생략 (규칙 NER만, ~25초)
python scripts/human_eval.py        # human test set 정성 평가

uvicorn backend.app:app --port 8000   # 웹 데모 → http://localhost:8000
```

산출물은 `outputs/`에 저장됩니다: `report.json`(전체 지표), `pr_curve.png`,
`ner_report.txt`(seqeval), `ner_model.pt`, `fusion_model.pkl`.

## 기획서 대비 구현 매핑

| 기획서 | 구현 위치 | 비고 |
|---|---|---|
| 2-0 EDA·정제 | `src/preprocess.py` | item 동의어 통합, station 정규화, 결측 플래그, EDA 수치 |
| 2-0 발화 합성·pos/neg | `src/synthesize.py` | train/test **템플릿 분리**, 레코드 단위 분할, hard negative 40%, 오타 주입 |
| 2-1 규칙 NER (fallback) | `src/ner_rules.py` | gazetteer(역·물건·색상) + 날짜 정규식, 데이터 주도 item 사전 |
| 2-1 BiLSTM-CRF | `src/ner_bilstm_crf.py` | pytorch-crf, mask 전달, grad clip 5.0, seqeval 평가, 규칙 fallback 래퍼 |
| 2-2 매칭 스코어 | `src/scoring.py` | TF-IDF 문자 n-gram(2~4), rapidfuzz 역 매칭, **비대칭 S_date**, 연도 모호 시 후보 최대값 |
| 2-4 융합 방식 A | `src/fusion.py` | 로지스틱 회귀 + **S_attr 결측 지시자**, valid F1 최대점 threshold |
| 4장(0) 2-stage | `src/search.py` | 검색(고정 가중치 top-k) → 검증(LR 확률 재정렬 + 판정) |
| 2-5 평가 | `src/evaluate.py` | Recall@1/5/10·MRR(oracle vs **end-to-end**), P/R/F1·PR curve, **ablation**, 결측 그룹별 F1 |
| 4장(1) human test set | `data/human_test_set.txt`, `scripts/human_eval.py` | 손으로 쓴 문장 정성 평가 |
| 2-3 이미지 파트 | `src/image/` | 클래스 매핑 테이블, fiftyone 부분 다운로드+bbox 크롭, ResNet18 2단계 전이학습, dominant color |
| 6장 웹 배포 | `backend/` | FastAPI `/search`(스코어 분해 JSON), CORS, 데모 UI, HF Spaces용 Dockerfile |

언어 정책은 **3장 선택지 A(영어 통일, 권장안)** 를 채택했습니다. 데이터셋 전체가 영어이므로
DB와 직접 매칭이 가능하고 구현 최단 경로입니다.

## 현재 성능 (seed=42, 전체 13,713 레코드 대상 검색)

| 단계 | 지표 | 값 |
|---|---|---|
| NER (규칙 기반) | seqeval entity F1 | **0.92** |
| NER (BiLSTM-CRF, CPU 6 epoch) | seqeval entity F1 | 0.68 (LOC 0.89 / DATE 0.80 / ITEM 0.51 / ATTR 0.40) |
| 검색 (oracle 슬롯) | Recall@1 / @10 / MRR | 0.96 / 1.00 / 0.98 |
| 검색 (**end-to-end**, 규칙 NER) | Recall@1 / @10 / MRR | 0.83 / 0.95 / 0.88 |
| 검색 (**end-to-end**, BiLSTM+규칙 fallback) | Recall@1 / @10 / MRR | 0.89 / 0.97 / 0.92 |
| 검증 (pos:neg = 1:5, hard 40%) | P / R / F1 | 0.998 / 0.998 / 0.998 |
| ablation (F1) | full / −loc / −date | 0.998 / 0.988 / 0.980 |

해석 포인트 (보고서용):
- **oracle vs end-to-end 격차(Recall@1 0.96→0.89)가 곧 NER 오류의 시스템 비용** — 모듈별 평가→시스템 평가의 2단 구성.
- 슬롯 유형별로 추출기를 분담: ITEM·LOC은 폐집합이라 **gazetteer(규칙) 우선**, ATTR은 자유 기술이라
  **BiLSTM-CRF 우선**, DATE는 규칙 정규식 우선. 이 조합이 규칙 단독(MRR 0.88)·신경망 단독보다 낫다.
- 검증 F1이 매우 높은 것은 기획서 4장(1)의 **순환성 문제** 그대로: 템플릿 분리·hard negative에도
  합성 평가의 한계가 남는다. human test set과 함께 보고할 것.
- description 결측(59.9%) 그룹도 item+loc+date 3신호로 판정 가능함을 결측 지시자 + 그룹별 F1로 확인.

## 이미지(CV) 파트 실행 (별도 GPU 환경)

이 저장소의 텍스트 파이프라인과 독립적으로, Colab 등에서:

```bash
pip install fiftyone
python src/image/download_openimages.py --per-class 400   # 클래스 필터 다운로드 (~1-2GB) — 전체 다운로드 금지
python src/image/train_classifier.py                       # ResNet18: fc → layer4 미세조정 2단계
```

역할 한정(기획서 2-3 ①): 분류기는 **S_item 교차 확인 신호**까지만 담당. 실서비스에서는 접수 시
직원 촬영 사진을 입력으로 가정. CLIP은 4장(8)에 따라 제외, dominant color(`src/image/dominant_color.py`)까지만.

## 배포 (기획서 6장)

- **백엔드**: `backend/Dockerfile`로 HF Spaces(Docker SDK, port 7860) 배포.
  `backend/app.py`의 CORS `allow_origins`에 Vercel 프론트 도메인 추가 필수. 발표 전 `/health` 호출로 웜업.
- **프론트**: `backend/static/index.html`이 데모 UI(스코어 4색 노선 막대). Vercel 분리 배포 시
  이 파일 상단 `API` 상수를 백엔드 URL로 지정.
- **Fallback**: 일정 부족 시 Gradio 래핑만으로 공개 URL 확보 가능 (반나절).

## 데이터 출처

- `data/delhimetrorail.csv`: Abhishek Tiwari, [Delhi Metro Lost and Found Dataset](https://www.kaggle.com/datasets/forgetabhi/delhi-metro-lost-and-found-dataset) (Kaggle, 2024), DOI [10.34740/kaggle/dsv/7920005](https://doi.org/10.34740/kaggle/dsv/7920005). 라이선스 **Apache 2.0**. DMRC 분실물 센터 기록(2021.12~2024.03, 13,000여 건)으로, 이 저장소에는 원본 그대로 포함했습니다.
- `data/delhimetrorail_kr_stations*.csv`: 위 데이터를 한국어로 가공한 파생 파일입니다.

## `scripts/` 데이터 가공 스크립트

`fix_*.py`, `koreanize_descriptions.py`, `patch_descriptions_kr.py`는 한국어 파생 CSV를 만들 때 한 번 쓴 스크립트입니다.
파이프라인 실행에는 필요 없습니다. 경로는 저장소 기준이지만, `koreanize_descriptions.py`의 입력인
`data/delhimetrorail_kr_stations_patched.csv`는 저장소에 포함되어 있지 않아 이 단계는 그대로 재실행되지 않습니다.

## 재현성

- 시드 고정(`src/config.py: SEED=42`, torch/numpy/random 모두), `requirements.txt` 동봉(저장된 `fusion_model.pkl`과 맞추려고 scikit-learn은 1.8.0으로 고정),
  데이터 생성(합성) 로직 전부 커밋 — 기획서 7장 체크리스트의 재현성 항목 충족.

## 한계 (보고서 명시용, 기획서 4장)

1. 합성 레이블의 순환성 — 템플릿 분리·오타 주입·human test set으로 완화했으나 근본 한계.
2. 이미지↔레코드 연결의 인위성 — S_item 신호로 역할 한정, 실서비스 가정 명시.
3. receiving_date ≠ 분실일 — 비대칭 감쇠로 반영했으나 τ는 합성 lag 분포에 의존.
4. 인근 역 그래프 미구현 — 4장(7)에 따라 정확/퍼지 일치로 축소 (노선 데이터 결합 시 확장 가능).

