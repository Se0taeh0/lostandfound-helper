"""2-5. 평가 — 2-stage 각각의 지표.

- 검색 단계(1:N): Recall@k (k=1,5,10), MRR
- 검증 단계(이진분류): Precision/Recall/F1 + confusion matrix + PR curve
- ablation: 스코어 하나씩 제거했을 때 F1 변화
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)

from . import config
from .fusion import FusionModel, retrieval_score


def eval_retrieval(queries, scorer, ks=(1, 5, 10)) -> dict:
    """질의당 정답 레코드가 상위 k위 안에 드는 비율 + MRR."""
    hits = {k: 0 for k in ks}
    rr = []
    for q in queries:
        slots_like = q  # Query는 item/attr/loc 필드 보유. date는 lost_date로 직접 전달
        scores = scorer.all_scores(_as_slots(q), lost_date=pd.Timestamp(q.lost_date))
        rank_order = np.argsort(-retrieval_score(scores))
        pos = int(np.where(scorer.db["record_id"].values[rank_order] == q.record_id)[0][0]) + 1
        rr.append(1.0 / pos)
        for k in ks:
            hits[k] += pos <= k
    n = len(queries)
    out = {f"recall@{k}": round(hits[k] / n, 4) for k in ks}
    out["mrr"] = round(float(np.mean(rr)), 4)
    return out


def _as_slots(q):
    from .ner_rules import Slots
    return Slots(item=q.item, attr=q.attr, loc=q.loc, date="")


def eval_retrieval_e2e(queries, scorer, ner, ks=(1, 5, 10)) -> dict:
    """end-to-end: NER이 추출한 슬롯으로 검색 (oracle 슬롯 아님) → Recall@k, MRR."""
    hits = {k: 0 for k in ks}
    rr = []
    for q in queries:
        slots = ner.extract(q.tokens)
        scores = scorer.all_scores(slots)
        rank_order = np.argsort(-retrieval_score(scores))
        where = np.where(scorer.db["record_id"].values[rank_order] == q.record_id)[0]
        pos = int(where[0]) + 1 if len(where) else len(rank_order) + 1
        rr.append(1.0 / pos)
        for k in ks:
            hits[k] += pos <= k
    n = len(queries)
    out = {f"recall@{k}": round(hits[k] / n, 4) for k in ks}
    out["mrr"] = round(float(np.mean(rr)), 4)
    return out


def pair_scores(pairs, scorer) -> tuple[pd.DataFrame, np.ndarray]:
    """(query, record_id, label) 쌍 → 스코어 프레임 (검증 단계 학습/평가용)."""
    rid2idx = {r: i for i, r in enumerate(scorer.db["record_id"].values)}
    rows, ys = [], []
    cache = {}
    for q, rid, y in pairs:
        key = id(q)
        if key not in cache:
            cache[key] = scorer.all_scores(_as_slots(q), lost_date=pd.Timestamp(q.lost_date))
        rows.append(cache[key].iloc[rid2idx[rid]])
        ys.append(y)
    return pd.DataFrame(rows).reset_index(drop=True), np.array(ys)


def eval_verification(model: FusionModel, scores, y) -> dict:
    proba = model.predict_proba(scores)
    pred = (proba >= model.threshold).astype(int)
    return {
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "threshold": round(model.threshold, 4),
    }


def ablation(train_scores, y_train, valid_scores, y_valid, test_scores, y_test) -> dict:
    """S_item/S_attr/S_loc/S_date 하나씩 0으로 마스킹 → F1 변화."""
    out = {}
    for drop in [None, "s_item", "s_attr", "s_loc", "s_date"]:
        def mask(df):
            df = df.copy()
            if drop:
                df[drop] = np.nan if drop == "s_attr" else 0.0
            return df
        m = FusionModel().fit(mask(train_scores), y_train)
        m.tune_threshold(mask(valid_scores), y_valid)
        out["full" if drop is None else f"-{drop}"] = eval_verification(m, mask(test_scores), y_test)["f1"]
    return out


def plot_pr_curve(model, scores, y, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, r, _ = precision_recall_curve(y, model.predict_proba(scores))
    plt.figure(figsize=(5, 4))
    plt.plot(r, p)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Verification PR curve (test pairs)")
    plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
