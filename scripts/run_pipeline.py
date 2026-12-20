"""End-to-end 파이프라인 실행 스크립트.

1) EDA·정제  2) 발화 합성(+BIO)·분할  3) 규칙 NER vs BiLSTM-CRF (seqeval)
4) 검색 단계 평가(Recall@k, MRR)  5) 융합 LR 학습 + 검증 단계 평가(P/R/F1, PR curve)
6) ablation  7) 모델·리포트 저장 (backend가 로드)

사용: python scripts/run_pipeline.py [--skip-ner]   # --skip-ner: BiLSTM-CRF 학습 생략(규칙 NER만)
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 윈도우 cp949 콘솔·리디렉션에서 한글/특수문자 출력 오류 방지

import pandas as pd

from src import config
from src.evaluate import ablation, eval_retrieval, eval_verification, pair_scores, plot_pr_curve
from src.fusion import FusionModel
from src.ner_rules import RuleNER
from src.preprocess import eda_report, load_and_clean
from src.scoring import Scorer
from src.search import LostAndFoundSearch
from src.synthesize import TEST_TEMPLATES, TRAIN_TEMPLATES, make_pairs, make_queries, split_records


def main(skip_ner=False):
    t0 = time.time()
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    report = {}

    # ---- 1) EDA + 정제 ----
    print("=" * 60, "\n[1] 데이터 로드·정제·EDA")
    df = load_and_clean()
    report["eda"] = eda_report(df)
    print(json.dumps(report["eda"], indent=2, ensure_ascii=False))

    # ---- 2) 합성 + 분할 ----
    print("=" * 60, "\n[2] 발화 합성 (train/test 템플릿 분리) + 레코드 단위 분할")
    train_ids, valid_ids, test_ids = split_records(df)
    train_q = make_queries(df, train_ids, TRAIN_TEMPLATES, seed=1, limit=config.NER_TRAIN_SENTS)
    valid_q = make_queries(df, valid_ids, TEST_TEMPLATES, seed=2, limit=1200)
    test_q = make_queries(df, test_ids, TEST_TEMPLATES, seed=3, limit=1200)
    print(f"  records: train={len(train_ids)} valid={len(valid_ids)} test={len(test_ids)}")
    print(f"  queries: train={len(train_q)} valid={len(valid_q)} test={len(test_q)}")
    print(f"  예시 질의: \"{test_q[0].text}\"")

    scorer = Scorer(df)   # 검색 대상 DB는 전체 13k 레코드 (실서비스와 동일)
    rule_ner = RuleNER(sorted(df["station_norm"].unique()),
                       item_vocab=sorted(df["item_canon"].unique()))

    # ---- 3) NER: 규칙 vs BiLSTM-CRF ----
    print("=" * 60, "\n[3] 슬롯 추출 평가 (seqeval 엔티티 F1)")
    from seqeval.metrics import f1_score as seq_f1
    rule_pred = [rule_ner.extract(q.tokens).labels for q in test_q]
    report["ner_rule_f1"] = round(seq_f1([q.labels for q in test_q], rule_pred), 4)
    print(f"  규칙 기반(gazetteer/regex) F1 = {report['ner_rule_f1']}")

    ner_for_search = rule_ner
    if not skip_ner:
        from src.ner_bilstm_crf import NeuralNER, evaluate_ner, train_ner
        print("  BiLSTM-CRF 학습 (CPU)...")
        model, vocab = train_ner(train_q, valid_q[:400])
        res = evaluate_ner(model, vocab, test_q)
        report["ner_bilstm_crf_f1"] = round(res["overall_f1"], 4)
        print(res["report"])
        (config.OUTPUT_DIR / "ner_report.txt").write_text(res["report"], encoding="utf-8")
        import torch
        torch.save({"state_dict": model.state_dict(), "itos": vocab.itos}, config.OUTPUT_DIR / "ner_model.pt")
        ner_for_search = NeuralNER(model, vocab, rule_ner)

    # ---- 4) 검색 단계 (1:N) ----
    print("=" * 60, "\n[4] 검색 단계 평가 — 전 13k 레코드 대상 Recall@k / MRR")
    report["retrieval_oracle_slots"] = eval_retrieval(test_q[:400], scorer)
    print(f"  oracle 슬롯   : {report['retrieval_oracle_slots']}")
    from src.evaluate import eval_retrieval_e2e
    report["retrieval_e2e_rule_ner"] = eval_retrieval_e2e(test_q[:400], scorer, rule_ner)
    print(f"  규칙 NER 슬롯 : {report['retrieval_e2e_rule_ner']}  (end-to-end)")
    if not skip_ner:
        report["retrieval_e2e_bilstm"] = eval_retrieval_e2e(test_q[:400], scorer, ner_for_search)
        print(f"  BiLSTM 슬롯   : {report['retrieval_e2e_bilstm']}  (end-to-end)")

    # ---- 5) 검증 단계 (1:1) — 융합 LR ----
    print("=" * 60, "\n[5] 융합(로지스틱 회귀 + 결측 지시자) 학습 → 검증 단계 평가")
    tr_pairs = make_pairs(train_q[:2500], df, train_ids, seed=11)
    va_pairs = make_pairs(valid_q[:600], df, valid_ids, seed=12)
    te_pairs = make_pairs(test_q[:600], df, test_ids, seed=13)
    Xtr, ytr = pair_scores(tr_pairs, scorer)
    Xva, yva = pair_scores(va_pairs, scorer)
    Xte, yte = pair_scores(te_pairs, scorer)

    fusion = FusionModel().fit(Xtr, ytr)
    th = fusion.tune_threshold(Xva, yva)
    report["fusion_coefficients"] = fusion.coefficients()
    report["verification"] = eval_verification(fusion, Xte, yte)
    print(f"  LR 계수: {report['fusion_coefficients']}")
    print(f"  threshold(valid F1 최대점) = {th:.4f}")
    print(f"  test: {report['verification']}")
    plot_pr_curve(fusion, Xte, yte, config.OUTPUT_DIR / "pr_curve.png")

    # description 결측/비결측 그룹별 성능 (4장(3) 대응 분석)
    miss = Xte["s_attr"].isna().values
    for name, m in [("desc_missing", miss), ("desc_present", ~miss)]:
        if m.sum() > 20:
            report[f"verification_{name}"] = eval_verification(fusion, Xte[m], yte[m])["f1"]
    print(f"  결측 그룹별 F1: missing={report.get('verification_desc_missing')} "
          f"present={report.get('verification_desc_present')}")

    # ---- 6) ablation ----
    print("=" * 60, "\n[6] Ablation — 스코어 하나씩 제거 시 F1")
    report["ablation_f1"] = ablation(Xtr, ytr, Xva, yva, Xte, yte)
    print(f"  {report['ablation_f1']}")

    # ---- 7) 저장 ----
    with open(config.OUTPUT_DIR / "fusion_model.pkl", "wb") as f:
        pickle.dump(fusion, f)
    with open(config.OUTPUT_DIR / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 데모 확인
    engine = LostAndFoundSearch(scorer, ner_for_search, fusion)
    demo = engine.search(test_q[0].text, top_k=3)
    print("=" * 60, "\n[demo] 질의:", demo["query"])
    print("  추출 슬롯:", demo["slots"])
    for r in demo["results"]:
        print(f"  #{r['rank']} [{r['item_name']}] {r['station_name']} {r['receiving_date']} "
              f"p={r['match_probability']} verified={r['verified']} 정답={r['record_id']==test_q[0].record_id}")
    print(f"\n총 소요 {time.time()-t0:.1f}s — 산출물: outputs/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ner", action="store_true")
    main(**vars(ap.parse_args()))
