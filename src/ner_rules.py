"""2-1. 베이스라인 겸 안전장치: 정규식/사전(gazetteer) 기반 규칙 슬롯 추출기.

NER 모델이 실패해도 시스템 전체가 동작하게 하는 fallback.
- LOC: 역 이름 gazetteer에서 최장 일치 (n-gram 스캔)
- ITEM: 물건명 gazetteer 최장 일치
- DATE: 정규식 (dd/mm/yyyy, "15 march 2023", "march 15")
- ATTR: 색상 gazetteer + ITEM 직전 수식어 휴리스틱
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .preprocess import ITEM_SYNONYMS
from .synthesize import COLORS

MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december"
          "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
ORDINAL = re.compile(r"^\d{1,2}(st|nd|rd|th)?$")
DATE_RES = [
    re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"),
    re.compile(rf"^({MONTHS})$", re.I),
]


@dataclass
class Slots:
    item: str = ""
    attr: str = ""
    loc: str = ""
    date: str = ""
    labels: list = field(default_factory=list)   # BIO (평가용)


class RuleNER:
    def __init__(self, station_names: list[str], item_vocab: list[str] | None = None):
        """item_vocab: DB의 item_canon 고유값 — 롱테일 물건명까지 gazetteer로 커버 (데이터 주도)."""
        self.stations = {s.lower(): s for s in station_names}
        self.station_grams = {}
        for s in self.stations:
            toks = tuple(s.split())
            self.station_grams.setdefault(len(toks), set()).add(toks)
        vocab = {v for vs in ITEM_SYNONYMS.values() for v in vs} | set(ITEM_SYNONYMS)
        for it in item_vocab or []:
            if it and len(it) >= 3 and it not in self.stations:
                vocab.add(it)
        self.items = sorted(vocab, key=lambda x: -len(x.split()))
        self.item_grams = [(tuple(i.split()), i) for i in self.items]
        self.colors = set(COLORS)

    def _match_gazetteer(self, tokens, grams_by_len):
        """최장 일치 n-gram 스캔 → (start, end) 또는 None."""
        low = [t.lower() for t in tokens]
        for n in sorted(grams_by_len, reverse=True):
            for i in range(len(low) - n + 1):
                if tuple(low[i : i + n]) in grams_by_len[n]:
                    return i, i + n
        return None

    def extract(self, tokens: list[str]) -> Slots:
        low = [t.lower() for t in tokens]
        labels = ["O"] * len(tokens)
        s = Slots()

        # DATE: "15/03/2023" | "15 march 2023" | "march 15"
        for i, t in enumerate(low):
            if DATE_RES[0].match(t):
                s.date = t
                labels[i] = "B-DATE"
                break
            if DATE_RES[1].match(t):
                lo, hi = i, i + 1
                if i > 0 and ORDINAL.match(low[i - 1]):
                    lo = i - 1
                if hi < len(low) and ORDINAL.match(low[hi]):
                    hi += 1
                if hi < len(low) and re.match(r"^\d{4}$", low[hi]):
                    hi += 1
                s.date = " ".join(low[lo:hi])
                labels[lo] = "B-DATE"
                for j in range(lo + 1, hi):
                    labels[j] = "I-DATE"
                break

        # LOC: 역 이름 최장 일치
        m = self._match_gazetteer(tokens, self.station_grams)
        if m:
            s.loc = " ".join(low[m[0] : m[1]]).upper()
            labels[m[0]] = "B-LOC"
            for j in range(m[0] + 1, m[1]):
                labels[j] = "I-LOC"

        # ITEM: 물건명 최장 일치 (LOC/DATE로 이미 태깅된 토큰 제외)
        for gram, name in self.item_grams:
            n = len(gram)
            for i in range(len(low) - n + 1):
                if tuple(low[i : i + n]) == gram and all(labels[j] == "O" for j in range(i, i + n)):
                    s.item = name
                    labels[i] = "B-ITEM"
                    for j in range(i + 1, i + n):
                        labels[j] = "I-ITEM"
                    break
            if s.item:
                break

        # ATTR: 색상어 + ITEM 직전의 연속 O 토큰(관사/전치사 제외)
        stop = {"a", "an", "my", "the", "is", "was", "it", "of", "in", "at", "on", "lost", "his",
                "her", "their", "our", "this", "that", "some", "found", "left", "missing", "one"}
        attr_idx = [i for i, t in enumerate(low) if t in self.colors and labels[i] == "O"]
        if s.item and not attr_idx:
            i = labels.index("B-ITEM")
            j = i - 1
            while j >= 0 and labels[j] == "O" and low[j] not in stop and not low[j].isdigit():
                attr_idx.insert(0, j)
                j -= 1
        for k, i in enumerate(attr_idx):
            labels[i] = "B-ATTR" if k == 0 or attr_idx[k - 1] != i - 1 else "I-ATTR"
        s.attr = " ".join(low[i] for i in attr_idx)

        s.labels = labels
        return s
