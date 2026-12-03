"""전역 설정 — 경로, 시드, 하이퍼파라미터."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RAW_CSV = DATA_DIR / "delhimetrorail.csv"

SEED = 42

# ---- 데이터 합성 ----
LOST_DATE_MAX_LAG = 7        # 분실일 = 접수일 - U(0..7일) 로 합성 (4장(4): receiving_date != 분실일)
NEG_RATIO = 5                # positive 1 : negative 5 (4장(9))
HARD_NEG_FRAC = 0.4          # hard negative 비율 30~50% 권장 → 0.4 (2-0 ④)
TRAIN_FRAC, VALID_FRAC = 0.7, 0.15   # 레코드 단위 분할 (leakage 방지, 2-0 ⑤)

# ---- 스코어 ----
DATE_TAU = 7.0               # S_date = exp(-Δ/τ), 정상 방향(접수일 >= 분실 주장일)
DATE_TAU_PENALTY = 1.0       # 접수일이 분실 주장일보다 앞서는 비정상 방향 → 강한 페널티 (4장(4))
FUZZY_STATION_THRESHOLD = 90 # rapidfuzz 유사도 90 이상이면 동일 역 간주 (2-2)

# 검색 단계(1:N) 고정 가중치 베이스라인 (2주차 최소 성공 기준)
RETRIEVAL_WEIGHTS = {"s_item": 0.40, "s_attr": 0.25, "s_loc": 0.20, "s_date": 0.15}
TOP_K = 10                   # 2-stage: 검색 단계에서 top-k 후보 축소 (4장(0))

# ---- BiLSTM-CRF ----
NER_LABELS = ["O", "B-ITEM", "I-ITEM", "B-ATTR", "I-ATTR", "B-LOC", "I-LOC", "B-DATE", "I-DATE"]
EMB_DIM = 64
HIDDEN_DIM = 128
NER_EPOCHS = 6
NER_BATCH = 64
NER_LR = 1e-3
GRAD_CLIP = 5.0
NER_TRAIN_SENTS = 6000       # CPU 학습 시간 고려한 학습 문장 수 상한
