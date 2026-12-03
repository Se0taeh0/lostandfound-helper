"""2-2. 텍스트 임베딩 & 매칭 — 4개 스코어를 전 레코드에 대해 벡터화 계산.

- S_item: item_canon 정확 일치 (1/0)
- S_attr: TF-IDF (문자 n-gram 2~4, 오타 강건성) 코사인 유사도. description 결측이면 NaN → 결측 지시자
- S_loc : 정확 일치 1.0 → rapidfuzz 유사도 >= 90 이면 동일 역 간주 (인근 역 그래프는 4장(7)에 따라 축소)
- S_date: 비대칭 지수 감쇠 (4장(4)) — 접수일 >= 분실 주장일이면 exp(-Δ/7), 앞서면 exp(-Δ/1) 강한 페널티
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .preprocess import normalize_item, normalize_station

MONTH_MAP = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june",
     "july", "august", "september", "october", "november", "december"])}
MONTH_MAP.update({m[:3]: v for m, v in list(MONTH_MAP.items())})
MONTH_MAP["sept"] = 9


def parse_user_date(text: str, candidate_years: list[int]) -> list[pd.Timestamp]:
    """규칙 추출기가 뽑은 DATE 문자열 → 후보 Timestamp 리스트.

    연도가 명시되면 후보 1개. "march 15"처럼 연도가 없으면 DB 기간 내 모든 연도를
    후보로 반환하고, S_date는 후보별 최대값을 취한다 (모호성에 강건한 처리).
    """
    text = (text or "").strip().lower()
    if not text:
        return []
    try:
        if "/" in text:
            d, m, y = text.split("/")
            return [pd.Timestamp(int(y), int(m), int(d))]
        toks = [re.sub(r"(?<=\d)(st|nd|rd|th)$", "", t) for t in text.split()]
        nums = [int(t) for t in toks if t.isdigit()]
        mon = next((MONTH_MAP[t] for t in toks if t in MONTH_MAP), None)
        day = next((n for n in nums if n <= 31), None)
        if mon is None or day is None:
            return []
        year = next((n for n in nums if n > 1000), None)
        years = [year] if year else candidate_years
        return [pd.Timestamp(y, mon, day) for y in years if _valid(y, mon, day)]
    except (ValueError, KeyError):
        return []


def _valid(y, m, d):
    try:
        pd.Timestamp(y, m, d)
        return True
    except ValueError:
        return False


class Scorer:
    """레코드 DB를 받아 인덱스(TF-IDF 행렬, 배열)를 사전 계산해 두는 스코어러."""

    def __init__(self, records: pd.DataFrame):
        self.db = records.reset_index(drop=True)
        self.items = self.db["item_canon"].values
        self.stations = self.db["station_norm"].values
        self.station_set = sorted(set(self.stations))
        self.recv = self.db["recv_date"].values.astype("datetime64[D]")
        self.desc_missing = self.db["desc_missing"].values.astype(bool)
        self.item_set = sorted(set(self.items))
        self.candidate_years = sorted({int(pd.Timestamp(d).year) for d in self.recv})

        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
        self.desc_mat = self.tfidf.fit_transform(self.db["desc_clean"].fillna(""))

    # ---- 개별 스코어 (전 레코드 벡터, shape=(N,)) ----
    def s_item(self, item: str) -> np.ndarray:
        """정확 일치 1.0 → 없으면 rapidfuzz로 가장 가까운 item_canon(>=85)로 해소."""
        canon = normalize_item(item) if item else ""
        if not canon:
            return np.zeros(len(self.db))
        if canon not in self.item_set:
            hit = process.extractOne(canon, self.item_set, scorer=fuzz.ratio, score_cutoff=85)
            if hit is None:
                return np.zeros(len(self.db))
            canon = hit[0]
        return (self.items == canon).astype(float)

    def s_attr(self, attr: str) -> np.ndarray:
        """결측 레코드는 NaN 반환 → fusion에서 결측 지시자로 처리 (2-4)."""
        out = np.full(len(self.db), np.nan)
        if attr:
            sims = cosine_similarity(self.tfidf.transform([attr]), self.desc_mat).ravel()
            out[~self.desc_missing] = sims[~self.desc_missing]
        else:
            out[~self.desc_missing] = 0.0
        return out

    def resolve_station(self, loc: str) -> str | None:
        if not loc:
            return None
        norm = normalize_station(loc)
        if norm in self.station_set:
            return norm
        hit = process.extractOne(norm, self.station_set, scorer=fuzz.ratio,
                                 score_cutoff=config.FUZZY_STATION_THRESHOLD)
        return hit[0] if hit else None

    def s_loc(self, loc: str) -> np.ndarray:
        st = self.resolve_station(loc)
        return (self.stations == st).astype(float) if st else np.zeros(len(self.db))

    def s_date(self, lost_dates) -> np.ndarray:
        """비대칭 지수 감쇠. 연도 모호 시 후보 날짜별 스코어의 최대값."""
        if lost_dates is None:
            return np.zeros(len(self.db))
        if not isinstance(lost_dates, (list, tuple)):
            lost_dates = [lost_dates]
        lost_dates = [d for d in lost_dates if d is not None and not pd.isna(d)]
        if not lost_dates:
            return np.zeros(len(self.db))
        best = np.zeros(len(self.db))
        for d in lost_dates:
            delta = (self.recv - np.datetime64(pd.Timestamp(d), "D")).astype(int)
            normal = np.exp(-np.abs(delta) / config.DATE_TAU)          # 접수일 >= 분실일 (정상)
            penalty = np.exp(-np.abs(delta) / config.DATE_TAU_PENALTY)  # 접수일 < 분실일 (강한 페널티)
            best = np.maximum(best, np.where(delta >= 0, normal, penalty))
        return best

    def all_scores(self, slots, lost_date=None) -> pd.DataFrame:
        """슬롯 → (N, 4) 스코어 프레임."""
        if lost_date is None:
            lost_date = parse_user_date(slots.date, self.candidate_years)
        return pd.DataFrame({
            "s_item": self.s_item(slots.item),
            "s_attr": self.s_attr(slots.attr),
            "s_loc": self.s_loc(slots.loc),
            "s_date": self.s_date(lost_date),
        })
