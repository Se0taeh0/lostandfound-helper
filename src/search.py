"""4장(0) 대응: 2-stage 구조 — ① 1:N 검색(top-k 축소) → ② 1:1 검증(threshold 판정).

end-to-end 진입점. FastAPI 백엔드(/search)가 이 클래스를 그대로 감싼다.
"""
from __future__ import annotations

import numpy as np

from . import config
from .fusion import FusionModel, retrieval_score
from .ner_rules import RuleNER, Slots
from .scoring import Scorer


class LostAndFoundSearch:
    def __init__(self, scorer: Scorer, ner, fusion: FusionModel | None = None):
        self.scorer = scorer
        self.ner = ner                      # RuleNER 또는 BiLSTM-CRF 래퍼 (extract(tokens)->Slots)
        self.fusion = fusion

    def extract(self, text: str) -> Slots:
        import re
        tokens = re.findall(r"[a-z0-9/&.\-]+", text.lower())   # 구두점 강건 토크나이즈
        return self.ner.extract(tokens)

    def search(self, text: str, top_k: int = config.TOP_K) -> dict:
        slots = self.extract(text)
        scores = self.scorer.all_scores(slots)

        # ① 검색 단계: 고정 가중치 스코어로 전 레코드 정렬 → top-k
        ret = retrieval_score(scores)
        idx = np.argsort(-ret)[:top_k]

        # ② 검증 단계: 후보별 로지스틱 회귀 확률 + threshold 판정 → 확률로 top-k 재정렬
        cand_scores = scores.iloc[idx]
        if self.fusion is not None:
            proba = self.fusion.predict_proba(cand_scores)
            order = np.argsort(-proba)
            idx, proba = idx[order], proba[order]
            verified = proba >= self.fusion.threshold
        else:
            proba, verified = ret[idx], ret[idx] >= 0.5

        results = []
        for rank, (i, p, v) in enumerate(zip(idx, proba, verified), 1):
            rec = self.scorer.db.iloc[i]
            results.append({
                "rank": rank,
                "record_id": int(rec.record_id),
                "item_name": rec.item_name,
                "description": None if rec.desc_missing else rec.description,
                "station_name": rec.station_name,
                "receiving_date": str(rec.recv_date.date()),
                "match_probability": round(float(p), 4),
                "verified": bool(v),
                "score_breakdown": {
                    k: (None if np.isnan(scores.iloc[i][k]) else round(float(scores.iloc[i][k]), 4))
                    for k in ["s_item", "s_attr", "s_loc", "s_date"]
                },
            })
        return {
            "query": text,
            "slots": {"item": slots.item, "attr": slots.attr, "loc": slots.loc, "date": slots.date},
            "results": results,
        }
