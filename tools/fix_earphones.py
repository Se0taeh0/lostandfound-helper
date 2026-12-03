"""
koreanized2.csv 이어폰 무선/유선 분류 수정
- item_name_en 기반으로 원본이 EARBUD(무선) vs EARPHONE(유선) 판별
- item_name / description 브랜드 일치시키기
- 모순 표현(블루투스 줄이어폰, 유선 버즈 등) 수정
"""
import csv, re, random, hashlib
from pathlib import Path

FILE = Path(r"C:\Users\USER\Desktop\git\lost-and-found\data\delhimetrorail_kr_stations_koreanized2.csv")

def rng(seed): return random.Random(hashlib.md5(seed.encode()).hexdigest())
def weighted(opts, seed):
    r = rng(seed); names, w = zip(*opts)
    return r.choices(names, weights=w, k=1)[0]

WIRELESS_BRANDS = [("에어팟",40),("갤럭시버즈",35),("버즈 이어폰",15),("QCY 이어폰",7),("소니 이어폰",3)]
WIRED_BRAND     = "줄이어폰"

# 영어 원본 기준 무선/유선 판별
def is_wireless_en(en: str) -> bool | None:
    en = en.upper()
    if re.search(r'\bEARBUD|EARPOD|AIRPOD', en):     return True
    if re.search(r'\bBLUETOOTH\b', en):               return True
    if re.search(r'\bWIRED\b', en):                    return False
    if re.search(r'\bEARPHONE\b', en):                return False
    return None  # 불명확

# 현재 item_name이 이어폰 브랜드인지 확인
WIRELESS_ITEMS = {"에어팟","갤럭시버즈","버즈 이어폰","QCY 이어폰","소니 이어폰"}
WIRED_ITEMS    = {"줄이어폰"}

ANY_EAR_PAT = re.compile(r"에어팟|갤럭시버즈|버즈 이어폰|QCY 이어폰|소니 이어폰|줄이어폰")

# description 안의 이어폰 브랜드를 지정 브랜드로 교체
def replace_ear_in_desc(desc: str, target: str) -> str:
    return ANY_EAR_PAT.sub(target, desc)

# 모순 표현 수정 (item_name)
def fix_item_name(name: str, is_wireless: bool | None) -> str:
    # 블루투스 줄이어폰 → 갤럭시버즈 (블루투스=무선인데 줄이어폰은 모순)
    if "블루투스" in name and "줄이어폰" in name:
        return name.replace("블루투스 줄이어폰","갤럭시버즈").replace("줄이어폰","갤럭시버즈")
    # 유선 버즈/에어팟 → 버즈/에어팟 (유선 제거)
    if re.search(r"유선.*(버즈|에어팟|갤럭시)", name):
        return re.sub(r"유선\s*", "", name)
    # 노이즈 에어팟 → 에어팟 (인도브랜드 제거)
    name = re.sub(r"노이즈\s*", "", name)
    name = re.sub(r"피트론\s*", "", name)
    name = re.sub(r"보트\s*", "", name)
    name = re.sub(r"황마\b", "에코백", name)
    return name.strip()

def fix_item_and_desc(row: dict) -> dict:
    en    = row.get("item_name_en", "")
    iname = row["item_name"]
    desc  = row["description"]
    seed  = row.get("station_name","") + row.get("receiving_date","") + en

    # 1. item_name 모순 수정
    iname = fix_item_name(iname, is_wireless_en(en))

    # 2. item_name이 이어폰 브랜드 단독인 경우: 원본 타입으로 재배정
    if iname in WIRELESS_ITEMS or iname in WIRED_ITEMS:
        wireless = is_wireless_en(en)

        if wireless is True and iname in WIRED_ITEMS:
            # 원본이 무선인데 줄이어폰 → 무선 브랜드로 교체
            iname = weighted(WIRELESS_BRANDS, seed + "w")
        elif wireless is False and iname in WIRELESS_ITEMS:
            # 원본이 유선인데 무선 브랜드 → 줄이어폰으로 교체
            iname = WIRED_BRAND
        # wireless is None → 현재 브랜드 유지

        # 3. description의 이어폰 브랜드도 item_name과 맞춤
        if ANY_EAR_PAT.search(desc):
            desc = replace_ear_in_desc(desc, iname)

    # 4. description 안에 남은 모순 정리
    # 무선 item_name인데 desc에 줄이어폰
    if iname in WIRELESS_ITEMS and "줄이어폰" in desc:
        desc = desc.replace("줄이어폰", iname)
    # 유선 item_name인데 desc에 무선 브랜드
    if iname in WIRED_ITEMS:
        for wb in WIRELESS_ITEMS:
            desc = desc.replace(wb, WIRED_BRAND)

    # 5. 설명의 모순 표현 수정
    desc = re.sub(r"블루투스\s*줄이어폰", "갤럭시버즈", desc)
    desc = re.sub(r"유선\s*(버즈 이어폰|에어팟|갤럭시버즈)", r"\1", desc)
    desc = re.sub(r"노이즈\s*(에어팟|버즈|이어폰|이어버드)", r"\1", desc, flags=re.IGNORECASE)
    desc = re.sub(r"보트\s*(에어팟|버즈|이어폰)", r"\1", desc)
    desc = re.sub(r"\s{2,}", " ", desc).strip()

    row["item_name"]  = iname
    row["description"] = desc
    return row

def main():
    with open(FILE, encoding="cp949", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [dict(r) for r in reader]

    print(f"총 {len(rows):,}행 로드")
    patched = [fix_item_and_desc(r) for r in rows]

    with open(FILE, "w", encoding="cp949", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(patched)
    print("저장 완료")

    # 검증 출력
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    print("\n=== 이어폰 샘플 (무선) ===")
    cnt = 0
    for r in patched:
        if r["item_name"] in {"에어팟","갤럭시버즈","버즈 이어폰"}:
            print(f"  {r['item_name']:15s} | {r['description']}")
            cnt += 1
            if cnt >= 10: break
    print("\n=== 이어폰 샘플 (유선) ===")
    cnt = 0
    for r in patched:
        if r["item_name"] == "줄이어폰":
            print(f"  {r['item_name']:15s} | {r['description']}")
            cnt += 1
            if cnt >= 8: break

if __name__ == "__main__":
    main()
