"""2-4. 융합 방식 A: Score = w·[S_item, S_attr, S_loc, S_date] + 결측 지시자.

- 검색 단계(1:N): 고정 가중치 선형 결합 (베이스라인, RETRIEVAL_WEIGHTS)
- 검증 단계(1:1): 로지스틱 회귀 — S_attr 결측 지시자 feature 포함,
  결측 시 S_attr=0으로 채우되 attr_missing=1을 함께 넣어 모델이 가중치를 낮추게 함
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config

FEATURES = ["s_item", "s_attr", "s_loc", "s_date", "attr_missing"]


def featurize(scores: pd.DataFrame) -> pd.DataFrame:
    out = scores.copy()
    out["attr_missing"] = out["s_attr"].isna().astype(float)
    out["s_attr"] = out["s_attr"].fillna(0.0)
    return out[FEATURES]


def retrieval_score(scores: pd.DataFrame) -> np.ndarray:
    """검색 단계 고정 가중치 결합. S_attr 결측은 0으로 취급."""
    w = config.RETRIEVAL_WEIGHTS
    s = scores.fillna({"s_attr": 0.0})
    return sum(w[c] * s[c].values for c in w)


class FusionModel:
    def __init__(self):
        self.lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.threshold = 0.5

    def fit(self, scores: pd.DataFrame, y: np.ndarray):
        self.lr.fit(featurize(scores), y)
        return self

    def predict_proba(self, scores: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(featurize(scores))[:, 1]

    def tune_threshold(self, scores: pd.DataFrame, y: np.ndarray):
        """valid set에서 F1 최대점으로 threshold 선택 (2-4)."""
        from sklearn.metrics import precision_recall_curve
        p, r, th = precision_recall_curve(y, self.predict_proba(scores))
        f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
        self.threshold = float(th[np.argmax(f1[:-1])])
        return self.threshold

    def coefficients(self) -> dict:
        return dict(zip(FEATURES, np.round(self.lr.coef_[0], 3).tolist()))
