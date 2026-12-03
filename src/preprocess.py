"""2-0. 데이터 구축 1~2단계: EDA + 정제.

- item_name 소문자화·표준화 (동의어 그룹 통합: "MOBILE"/"MOBILE PHONE"/"PHONE" 등)
- station_name 정규화 (공백/구두점 정리, "METRO STATION" 접미 제거)
- description 결측 플래그 컬럼 추가 (2-4: 결측 지시자 feature의 원천)
- receiving_date 파싱 (dd/mm/YYYY)
"""
from __future__ import annotations

import re

import pandas as pd

from . import config

# item_name 표준화: 표기 변형 → 대표(canonical) 카테고리
ITEM_SYNONYMS = {
    "phone": ["mobile", "mobile phone", "phone", "smartphone", "cell phone", "iphone"],
    "bag": ["bag", "hand bag", "handbag", "school bag", "backpack", "bagpack", "shoulder bag"],
    "carry bag": ["carry bag", "poly bag", "polythene", "plastic bag", "shopping bag"],
    "purse": ["purse", "wallet", "ladies purse"],
    "bottle": ["bottle", "water bottle", "flask", "thermos", "sipper"],
    "lunch box": ["lunch box", "lunchbox", "tiffin", "tiffin box"],
    "earbuds": ["earbuds", "earbud", "earphone", "earphones", "airpods", "earbuds case", "neckband"],
    "watch": ["watch", "wrist watch", "smart watch", "smartwatch"],
    "umbrella": ["umbrella"],
    "helmet": ["helmet"],
    "metro card": ["metro card", "smart card", "dmrc card"],
    "laptop": ["laptop", "notebook computer", "macbook"],
    "shoes": ["shoes", "shoe", "sandals", "slippers", "sneakers"],
    "cash": ["cash", "money", "currency"],
    "keys": ["keys", "key", "key chain", "keychain"],
    "spectacles": ["spectacles", "specs", "glasses", "sunglasses", "goggles"],
    "documents": ["documents", "document", "papers", "file", "certificates"],
    "charger": ["charger", "power bank", "powerbank", "adapter"],
}
_VARIANT2CANON = {v: k for k, vs in ITEM_SYNONYMS.items() for v in vs}


def normalize_item(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    s = re.sub(r"\s+", " ", s).strip()
    return _VARIANT2CANON.get(s, s)


def normalize_station(name: str) -> str:
    s = re.sub(r"[^A-Z0-9 .\-]", " ", str(name).upper())
    s = re.sub(r"\b(METRO STATION|METRO|STATION)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .-")
    return s


def load_and_clean(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or config.RAW_CSV)
    df.columns = [c.strip().lower() for c in df.columns]
    df["record_id"] = df.index

    df["item_canon"] = df["item_name"].map(normalize_item)
    df["station_norm"] = df["station_name"].map(normalize_station)
    df["desc_missing"] = df["description"].isna() | (df["description"].astype(str).str.strip() == "")
    df["desc_clean"] = (
        df["description"].fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9 ,&]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df["recv_date"] = pd.to_datetime(df["receiving_date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["recv_date"]).reset_index(drop=True)
    df["record_id"] = df.index
    return df


def eda_report(df: pd.DataFrame) -> dict:
    """보고서 데이터 절에 들어갈 핵심 수치 (2-0 ①)."""
    top = df["item_canon"].value_counts()
    return {
        "n_records": len(df),
        "desc_missing_rate": round(float(df["desc_missing"].mean()), 4),
        "n_stations": int(df["station_norm"].nunique()),
        "n_item_canon": int(df["item_canon"].nunique()),
        "top12_items": top.head(12).to_dict(),
        "top12_coverage": round(float(top.head(12).sum() / len(df)), 4),
        "date_range": [str(df["recv_date"].min().date()), str(df["recv_date"].max().date())],
    }
