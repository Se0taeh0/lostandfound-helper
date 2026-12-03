"""2-1. 슬롯 추출 NER — BiLSTM-CRF (PyTorch + pytorch-crf).

- 입력: 단어 임베딩 (랜덤 초기화)
- 인코더: BiLSTM (hidden 128, 1층)
- 출력: Linear → CRF (pytorch-crf의 forward가 NLL을 바로 반환)
- 디코딩: Viterbi (crf.decode)
- 배치 패딩 + mask 텐서를 CRF에 반드시 전달 (4장(5): mask 실수 → NaN loss가 최다 사고)
- gradient clipping 5.0
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from torchcrf import CRF

from . import config
from .ner_rules import Slots

PAD, UNK = "<pad>", "<unk>"


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Vocab:
    def __init__(self, sentences):
        words = sorted({w for s in sentences for w in s})
        self.itos = [PAD, UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, tokens):
        return [self.stoi.get(w, 1) for w in tokens]


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size, n_labels, emb=config.EMB_DIM, hidden=config.HIDDEN_DIM):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden // 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden, n_labels)
        self.crf = CRF(n_labels, batch_first=True)

    def _emissions(self, x):
        out, _ = self.lstm(self.emb(x))
        return self.fc(out)

    def loss(self, x, y, mask):
        return -self.crf(self._emissions(x), y, mask=mask, reduction="mean")

    def decode(self, x, mask):
        return self.crf.decode(self._emissions(x), mask=mask)


def _batchify(sents, labels, vocab, label2id, batch_size):
    order = list(range(len(sents)))
    random.shuffle(order)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        toks = [vocab.encode(sents[j]) for j in idx]
        labs = [[label2id[l] for l in labels[j]] for j in idx]
        maxlen = max(len(t) for t in toks)
        x = torch.zeros(len(idx), maxlen, dtype=torch.long)
        y = torch.zeros(len(idx), maxlen, dtype=torch.long)
        m = torch.zeros(len(idx), maxlen, dtype=torch.bool)
        for k, (t, l) in enumerate(zip(toks, labs)):
            x[k, : len(t)] = torch.tensor(t)
            y[k, : len(l)] = torch.tensor(l)
            m[k, : len(t)] = True
        yield x, y, m


def train_ner(train_queries, valid_queries, epochs=config.NER_EPOCHS, verbose=True):
    set_seed()
    sents = [q.tokens for q in train_queries]
    labels = [q.labels for q in train_queries]
    vocab = Vocab(sents)
    label2id = {l: i for i, l in enumerate(config.NER_LABELS)}

    model = BiLSTMCRF(len(vocab.itos), len(config.NER_LABELS))
    opt = torch.optim.Adam(model.parameters(), lr=config.NER_LR)

    for ep in range(1, epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for x, y, m in _batchify(sents, labels, vocab, label2id, config.NER_BATCH):
            opt.zero_grad()
            loss = model.loss(x, y, m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            opt.step()
            total += loss.item()
            nb += 1
        if verbose:
            f1 = evaluate_ner(model, vocab, valid_queries)["overall_f1"]
            print(f"  epoch {ep}: loss={total/nb:.4f}  valid entity F1={f1:.4f}")
    return model, vocab


@torch.no_grad()
def predict_labels(model, vocab, queries, batch_size=128):
    model.eval()
    label_names = config.NER_LABELS
    preds = []
    for i in range(0, len(queries), batch_size):
        chunk = queries[i : i + batch_size]
        toks = [vocab.encode(q.tokens) for q in chunk]
        maxlen = max(len(t) for t in toks)
        x = torch.zeros(len(chunk), maxlen, dtype=torch.long)
        m = torch.zeros(len(chunk), maxlen, dtype=torch.bool)
        for k, t in enumerate(toks):
            x[k, : len(t)] = torch.tensor(t)
            m[k, : len(t)] = True
        for seq in model.decode(x, m):
            preds.append([label_names[j] for j in seq])
    return preds


def evaluate_ner(model, vocab, queries):
    """seqeval 엔티티 단위 F1 (토큰 accuracy는 O가 대부분이라 무의미 — 2-1 평가 주의)."""
    from seqeval.metrics import classification_report, f1_score
    gold = [q.labels for q in queries]
    pred = predict_labels(model, vocab, queries)
    return {
        "overall_f1": f1_score(gold, pred),
        "report": classification_report(gold, pred, digits=4, zero_division=0),
    }


class NeuralNER:
    """BiLSTM-CRF를 RuleNER과 동일 인터페이스(extract)로 감싸고, 실패 시 규칙 fallback."""

    def __init__(self, model, vocab, rule_ner):
        self.model, self.vocab, self.rule = model, vocab, rule_ner

    def extract(self, tokens) -> Slots:
        from types import SimpleNamespace
        q = SimpleNamespace(tokens=tokens)
        labels = predict_labels(self.model, self.vocab, [q])[0]
        s = Slots(labels=labels)
        spans = {}
        for i, l in enumerate(labels):
            if l.startswith("B-"):
                spans.setdefault(l[2:], []).append([i, i + 1])
            elif l.startswith("I-") and spans.get(l[2:]):
                spans[l[2:]][-1][1] = i + 1
        get = lambda k: " ".join(tokens[spans[k][0][0]:spans[k][0][1]]) if spans.get(k) else ""
        nn_item, nn_attr, nn_loc, nn_date = get("ITEM"), get("ATTR"), get("LOC"), get("DATE")

        # ITEM·LOC은 폐집합(gazetteer가 DB 어휘를 정확히 커버) → 규칙 우선, 규칙이 비면 신경망 값 사용.
        # ATTR은 개방 어휘(자유 기술)라 신경망 우선, 신경망이 비면 규칙(색상 gazetteer) 사용.
        # DATE는 규칙 정규식이 형식을 정확히 잡으므로 규칙 우선.
        rule = self.rule.extract(tokens)                    # 규칙 fallback (2-1 안전장치)
        s.item = rule.item or nn_item
        s.loc = rule.loc or nn_loc
        s.date = rule.date or nn_date
        s.attr = nn_attr or rule.attr
        return s
