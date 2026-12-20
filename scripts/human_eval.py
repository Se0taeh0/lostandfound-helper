"""human test set 정성 평가: 손으로 쓴 문장 → 슬롯 추출 + top-3 검색 결과 출력."""
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 윈도우 cp949 콘솔·리디렉션에서 한글/특수문자 출력 오류 방지
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
from src import config
from src.fusion import FusionModel  # noqa
from src.ner_rules import RuleNER
from src.preprocess import load_and_clean
from src.scoring import Scorer
from src.search import LostAndFoundSearch

df = load_and_clean()
scorer = Scorer(df)
ner = RuleNER(sorted(df["station_norm"].unique()), item_vocab=sorted(df["item_canon"].unique()))
fusion = None
fp = config.OUTPUT_DIR / "fusion_model.pkl"
if fp.exists():
    fusion = pickle.load(open(fp, "rb"))
engine = LostAndFoundSearch(scorer, ner, fusion)

for line in Path("data/human_test_set.txt").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    out = engine.search(line, top_k=3)
    print("\nQ:", line)
    print("  slots:", out["slots"])
    for r in out["results"]:
        print(f"  #{r['rank']} [{r['item_name']}] {r['station_name']} {r['receiving_date']} p={r['match_probability']}")
