"""
CSV description 컬럼을 한국식으로 패치하는 스크립트.
1단계: 인도 특유 표현 → 한국/표준 영어 교체
2단계: 구글 번역으로 영어 → 한국어 변환
"""

import csv
import json
import re
import time
from pathlib import Path

PYTHON = r"C:\Users\USER\AppData\Local\Python\bin\python3.exe"
DATA_FILE = Path(__file__).parent.parent / "data" / "delhimetrorail_kr_stations.csv"
OUTPUT_FILE = Path(__file__).parent.parent / "data" / "delhimetrorail_kr_stations_patched.csv"
CACHE_FILE = Path(__file__).parent.parent / "data" / ".desc_translation_cache.json"

# 인도 특유 표현 → 표준 영어 (번역 전 치환)
INDIAN_TO_STANDARD = {
    r"\bAADHAR\b": "ID CARD",
    r"\bPAN CARD\b": "TAX ID CARD",
    r"\bDRIVING LICENCE\b": "DRIVER'S LICENSE",
    r"\bDRIVING LICENSE\b": "DRIVER'S LICENSE",
    r"\b\bDL\b": "DRIVER'S LICENSE",
    r"\bMETRO CARD\b": "TRANSIT CARD",
    r"\bTIFFIN BOX\b": "LUNCHBOX",
    r"\bTIFFIN\b": "LUNCHBOX",
    r"\bPAYAL\b": "ANKLET",
    r"\bMANGALSUTRA\b": "TRADITIONAL NECKLACE",
    r"\bMANGAL SUTRA\b": "TRADITIONAL NECKLACE",
    r"\bDUPATTA\b": "SCARF",
    r"\bCHUNNI\b": "LIGHT SCARF",
    r"\bSAREE\b": "TRADITIONAL DRESS",
    r"\bSARI\b": "TRADITIONAL DRESS",
    r"\bSALWAR\b": "TRADITIONAL PANTS",
    r"\bKURTI\b": "TRADITIONAL TOP",
    r"\bKURTA\b": "TRADITIONAL SHIRT",
    r"\bJHUMKA\b": "EARRING",
    r"\bBANGLES\b": "BRACELETS",
    r"\bBANGLE\b": "BRACELET",
    r"\bBINDI\b": "FOREHEAD DECORATION",
    r"\bMEHNDI\b": "HENNA",
    r"\bPAGRI\b": "TURBAN",
    r"\bSTOLE\b": "SHAWL",
    r"\bJUIT\b": "JUTE BAG",
    r"\bJUTE BAG\b": "FABRIC BAG",
    r"\bPOTLI\b": "DRAWSTRING POUCH",
    r"\bPOLY BAG\b": "PLASTIC BAG",
    r"\bCARRY BAG\b": "SHOPPING BAG",
    r"\bCSD CARD\b": "MILITARY WELFARE CARD",
    r"\bVOTER ID\b": "VOTER ID CARD",
    r"\bVOTER CARD\b": "VOTER ID CARD",
    r"\bRATION CARD\b": "GOVERNMENT RATION CARD",
    r"\bNECK BAND\b": "NECKLACE",
    r"\bNECKBAND\b": "NECKLACE",
    r"\bLADIES\b": "WOMEN'S",
    r"\bLADY\b": "WOMEN'S",
    r"\bGENTS\b": "MEN'S",
    r"\bCLOTHS\b": "CLOTHES",
    r"\bCLOTHES\b": "CLOTHES",
    r"\bCLOTH\b": "CLOTHES",
    r"\bSLIPPERS\b": "SANDALS",
    r"\bHOMEOPATHIC\b": "HERBAL",
    r"\bDVR\b": "VIDEO RECORDER",
    r"\bORNAMENT\b": "JEWELRY",
    r"\bORNAMENTS\b": "JEWELRY",
    r"\bGOGGLES\b": "SUNGLASSES",
    r"\bSPECS\b": "EYEGLASSES",
    r"\bSPECTACLE\b": "EYEGLASSES",
    r"\bBOTTLE\b": "WATER BOTTLE",
    r"\bLUNCH BOX\b": "LUNCHBOX",
    r"\bLUNCH BAG\b": "LUNCH BAG",
    r"\bSTEEL BOX\b": "STEEL CONTAINER",
    r"\bSTEEL TIFFIN\b": "STEEL LUNCHBOX",
}

# 한국어로 직접 매핑 (번역 후 최종 보정)
DIRECT_KR_MAP = {
    "신분증": "신분증",
    "교통카드": "교통카드",
    "운전면허증": "운전면허증",
}

# 이름 패턴 - 인도 인명 제거 후 "분의 ~" 형태로 변환
NAME_PATTERN = re.compile(
    r"\bOF\s+(MR\.|MRS\.|MS\.|MISS\.)?\s*([A-Z][A-Z\s]+?)(?=\s*,|\s*&|\s*$|\s+AND\b)",
    re.IGNORECASE,
)


def preprocess(desc: str) -> str:
    """인도 특유 표현을 표준 영어로 치환."""
    text = desc.upper().strip()
    for pattern, replacement in INDIAN_TO_STANDARD.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    # 인명 포함 표현 (OF MR. XXXX) → 소유자 정보 제거
    text = re.sub(
        r"\bOF\s+(?:MR\.|MRS\.|MS\.|MISS\.)?\s*[A-Z][A-Z\s\.]+$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip().rstrip(",").strip()
    return text


def load_cache() -> dict:
    if CACHE_FILE.exists():
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def translate_one(text: str) -> tuple[str, str]:
    from deep_translator import GoogleTranslator
    try:
        kr = GoogleTranslator(source="en", target="ko").translate(text)
        return text, (kr if kr else text)
    except Exception:
        return text, text


def translate_batch(texts: list[str], cache: dict, workers: int = 10) -> dict:
    """멀티스레드로 영어 → 한국어 번역. 캐시 활용."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    result = dict(cache)
    to_translate = [t for t in texts if t and t not in cache]

    print(f"번역 필요: {len(to_translate)}개 (캐시 {len(cache)}개 재사용)", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(translate_one, t): t for t in to_translate}
        for future in as_completed(futures):
            orig, kr = future.result()
            result[orig] = kr
            done += 1
            if done % 200 == 0 or done == len(to_translate):
                print(f"  {done}/{len(to_translate)} 완료", flush=True)
                save_cache(result)

    save_cache(result)
    return result


def main():
    print(f"CSV 읽는 중: {DATA_FILE}")
    rows = []
    with open(DATA_FILE, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)

    print(f"총 {len(rows):,}행 로드 완료")

    # 고유 description 수집 및 전처리
    original_descs = set(r["description"].strip() for r in rows)
    print(f"고유 description: {len(original_descs)}개")

    preprocessed = {d: preprocess(d) for d in original_descs}
    unique_preprocessed = set(preprocessed.values()) - {""}

    # 번역
    cache = load_cache()
    translations = translate_batch(list(unique_preprocessed), cache)
    save_cache(translations)

    # 결과 적용
    patched = 0
    for row in rows:
        orig = row["description"].strip()
        pre = preprocessed.get(orig, "")
        if not pre:
            row["description"] = ""
            continue
        kr = translations.get(pre, pre)
        if kr != orig:
            patched += 1
        row["description"] = kr

    print(f"패치된 행: {patched:,}개")

    # 저장
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"저장 완료: {OUTPUT_FILE}")
    print("\n--- 샘플 결과 ---")
    for row in rows[:10]:
        print(f"  {row['item_name']} | {row['description']}")


if __name__ == "__main__":
    main()
