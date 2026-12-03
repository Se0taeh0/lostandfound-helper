"""6장. 웹 배포 — FastAPI 백엔드.

서버 시작 시 13k 레코드·TF-IDF 인덱스·융합 모델을 메모리에 로드하고,
POST /search 로 top-k 후보 + 스코어 분해(S_item/S_attr/S_loc/S_date)를 JSON 반환한다.
2-stage 구조(4장(0))가 API 스펙에 그대로 대응된다.

로컬 실행 (저장소 루트에서):
    pip install fastapi uvicorn
    uvicorn backend.app:app --reload --port 8000
    → http://localhost:8000  (데모 UI)

HF Spaces(Docker) 배포 시 backend/Dockerfile 사용. CORS에 Vercel 도메인 허용 필수.
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import config
from src.fusion import FusionModel  # noqa: F401 (pickle 로드에 필요)
from src.ner_rules import RuleNER
from src.preprocess import load_and_clean
from src.scoring import Scorer
from src.search import LostAndFoundSearch

app = FastAPI(title="Delhi Metro Lost & Found — 자동 매칭 API")
app.add_middleware(
    CORSMiddleware,
    # ⚠️ 배포 시 Vercel 프론트 도메인을 반드시 추가 — "로컬에선 되는데 배포하면 안 됨"의 최다 원인
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- 시작 시 1회 로드 ----
df = load_and_clean()
scorer = Scorer(df)
ner = RuleNER(sorted(df["station_norm"].unique()), item_vocab=sorted(df["item_canon"].unique()))
try:  # BiLSTM-CRF 모델이 학습돼 있으면 사용 (없으면 규칙 NER)
    import torch
    from src.ner_bilstm_crf import BiLSTMCRF, NeuralNER, Vocab
    ckpt = torch.load(config.OUTPUT_DIR / "ner_model.pt", map_location="cpu", weights_only=False)
    vocab = Vocab.__new__(Vocab)
    vocab.itos = ckpt["itos"]
    vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    model = BiLSTMCRF(len(vocab.itos), len(config.NER_LABELS))
    model.load_state_dict(ckpt["state_dict"])
    ner = NeuralNER(model, vocab, ner)
    print("NER: BiLSTM-CRF (+규칙 fallback)")
except Exception as e:  # noqa: BLE001
    print(f"NER: 규칙 기반만 사용 ({e})")

fusion = None
fp = config.OUTPUT_DIR / "fusion_model.pkl"
if fp.exists():
    with open(fp, "rb") as f:
        fusion = pickle.load(f)
engine = LostAndFoundSearch(scorer, ner, fusion)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


@app.post("/search")
def search(req: SearchRequest):
    return engine.search(req.query, top_k=min(req.top_k, 50))


@app.get("/health")
def health():
    return {"status": "ok", "records": len(df)}


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
