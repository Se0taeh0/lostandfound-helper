"""2-0. 데이터 구축 3~5단계: 사용자 발화 합성 + pos/neg 쌍 + 레코드 단위 분할.

핵심 설계 (기획서 4장(1) 순환성 대응):
- 템플릿을 TRAIN / TEST 두 집합으로 분리 → 템플릿 leakage 차단
- 레코드 단위로 train/valid/test 분할 → 같은 레코드의 문장이 양쪽에 못 들어감
- hard negative: 같은 item_canon 이지만 역/날짜가 다른 레코드 (2-0 ④)

언어 정책: 3장 선택지 A (영어 통일, 권장안). 템플릿은 영어로 생성한다.
템플릿은 슬롯 위치를 알고 있으므로 BIO 레이블을 자동 부착한다 (2-0 ③).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

COLORS = ["black", "white", "red", "blue", "green", "yellow", "brown", "grey", "gray", "pink", "orange", "purple", "silver", "golden"]

# 템플릿: 세그먼트 리스트 [(text, slot_or_None)]. train/test 집합 분리 (4장(1) ②).
TRAIN_TEMPLATES = [
    [("i lost my", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("at", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE")],
    [("i lost a", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("on", None), ("{date}", "DATE"), ("at", None), ("{loc}", "LOC"), ("station", None)],
    [("lost my", None), ("{item}", "ITEM"), ("at", None), ("{loc}", "LOC"), ("metro station on", None), ("{date}", "DATE"), ("it was", None), ("{attr}", "ATTR")],
    [("my", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("went missing at", None), ("{loc}", "LOC"), ("around", None), ("{date}", "DATE")],
    [("i think i left my", None), ("{item}", "ITEM"), ("at", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE"), ("it is", None), ("{attr}", "ATTR")],
    [("on", None), ("{date}", "DATE"), ("i lost a", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("near", None), ("{loc}", "LOC"), ("station", None)],
    [("i misplaced my", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("somewhere in", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE")],
    [("please help i lost my", None), ("{item}", "ITEM"), ("it was", None), ("{attr}", "ATTR"), ("lost at", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE")],
    [("i dropped my", None), ("{item}", "ITEM"), ("at", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE")],
    [("lost", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("{loc}", "LOC"), ("station", None), ("{date}", "DATE")],
    [("i forgot my", None), ("{item}", "ITEM"), ("in the metro at", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE")],
    [("my", None), ("{item}", "ITEM"), ("which is", None), ("{attr}", "ATTR"), ("was lost on", None), ("{date}", "DATE"), ("at", None), ("{loc}", "LOC")],
]
TEST_TEMPLATES = [
    [("hello i seem to have lost my", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("around", None), ("{date}", "DATE"), ("at", None), ("{loc}", "LOC")],
    [("i cannot find my", None), ("{item}", "ITEM"), ("last seen at", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE"), ("it looks", None), ("{attr}", "ATTR")],
    [("left behind a", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("at", None), ("{loc}", "LOC"), ("metro on", None), ("{date}", "DATE")],
    [("did anyone find a", None), ("{item}", "ITEM"), ("at", None), ("{loc}", "LOC"), ("i lost it on", None), ("{date}", "DATE")],
    [("searching for my", None), ("{attr}", "ATTR"), ("{item}", "ITEM"), ("lost near", None), ("{loc}", "LOC"), ("on", None), ("{date}", "DATE")],
    [("{date}", "DATE"), ("at", None), ("{loc}", "LOC"), ("i lost my", None), ("{attr}", "ATTR"), ("{item}", "ITEM")],
]

DATE_FORMATS = ["%d/%m/%Y", "%d %B %Y", "%B %d"]


@dataclass
class Query:
    record_id: int
    tokens: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    text: str = ""
    lost_date: str = ""          # 사용자가 주장하는 분실일 (ISO)
    item: str = ""
    attr: str = ""
    loc: str = ""


def _attr_phrase(row, rng) -> str:
    """description에서 ATTR 구문 추출: 색상어 우선, 없으면 앞 1~3 토큰."""
    if row.desc_missing:
        return ""
    toks = row.desc_clean.replace(",", " ").split()
    colors = [t for t in toks if t in COLORS]
    if colors and rng.random() < 0.7:
        return colors[0]
    return " ".join(toks[: rng.randint(1, min(3, len(toks)))]) if toks else ""


def synthesize_query(row, templates, rng) -> Query:
    attr = _attr_phrase(row, rng)
    cands = templates if attr else [t for t in templates if not any(s == "ATTR" for _, s in t)] or templates
    tpl = rng.choice(cands)

    lag = rng.randint(0, config.LOST_DATE_MAX_LAG)          # 분실일 = 접수일 - lag (4장(4))
    lost = row.recv_date - pd.Timedelta(days=lag)
    date_str = lost.strftime(rng.choice(DATE_FORMATS)).lower().lstrip("0").replace("/0", "/")

    fill = {"ITEM": row.item_canon, "ATTR": attr, "LOC": row.station_norm.lower(), "DATE": date_str}
    q = Query(record_id=int(row.record_id), lost_date=str(lost.date()),
              item=row.item_canon, attr=attr, loc=row.station_norm)
    for text, slot in tpl:
        seg = fill[slot] if slot else text
        if not seg:
            continue
        toks = seg.split()
        q.tokens += toks
        q.labels += ["O"] * len(toks) if slot is None else [f"B-{slot}"] + [f"I-{slot}"] * (len(toks) - 1)
    # 오타 주입 (템플릿 다양화, 4장(1) ①): 10% 확률로 토큰 1개 문자 삭제
    if rng.random() < 0.10:
        cand = [i for i, t in enumerate(q.tokens) if len(t) > 4 and q.labels[i] != "B-DATE"]
        if cand:
            i = rng.choice(cand)
            j = rng.randrange(len(q.tokens[i]))
            q.tokens[i] = q.tokens[i][:j] + q.tokens[i][j + 1:]
    q.text = " ".join(q.tokens)
    return q


def split_records(df: pd.DataFrame, seed=config.SEED):
    """레코드 단위 train/valid/test 분할 (leakage 방지, 2-0 ⑤)."""
    rng = np.random.RandomState(seed)
    ids = rng.permutation(df["record_id"].values)
    n = len(ids)
    a, b = int(n * config.TRAIN_FRAC), int(n * (config.TRAIN_FRAC + config.VALID_FRAC))
    return set(ids[:a].tolist()), set(ids[a:b].tolist()), set(ids[b:].tolist())


def make_queries(df, record_ids, templates, per_record=1, seed=config.SEED, limit=None):
    rng = random.Random(seed)
    sub = df[df["record_id"].isin(record_ids)]
    if limit:
        sub = sub.sample(min(limit, len(sub)), random_state=seed)
    out = []
    for row in sub.itertuples():
        for _ in range(per_record):
            out.append(synthesize_query(row, templates, rng))
    return out


def make_pairs(queries, df, record_ids, seed=config.SEED):
    """검증 단계(1:1) 학습·평가용 pos/neg 쌍. hard negative 40% (2-0 ④)."""
    rng = random.Random(seed)
    pool = df[df["record_id"].isin(record_ids)]
    by_item = {k: g["record_id"].tolist() for k, g in pool.groupby("item_canon")}
    all_ids = pool["record_id"].tolist()
    pairs = []  # (query, record_id, label)
    for q in queries:
        pairs.append((q, q.record_id, 1))
        for _ in range(config.NEG_RATIO):
            rid = q.record_id
            if rng.random() < config.HARD_NEG_FRAC and len(by_item.get(q.item, [])) > 1:
                while rid == q.record_id:
                    rid = rng.choice(by_item[q.item])          # hard: 같은 물건, 다른 역/날짜
            else:
                while rid == q.record_id:
                    rid = rng.choice(all_ids)                  # easy: 무작위
            pairs.append((q, rid, 0))
    return pairs
