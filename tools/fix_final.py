"""
koreanized2.csv 최종 수정
- OPPO 등 인도 브랜드 제거
- 기계번역 아티팩트 제거
- 잘못된 '의' 패턴 수정
- 의류/가방/신발 ~50% 한국 브랜드 추가
"""
import csv, re, random, hashlib
from pathlib import Path

FILE = Path(r"C:\Users\USER\Desktop\git\lost-and-found\data\delhimetrorail_kr_stations_koreanized2.csv")

def rng(seed): return random.Random(hashlib.md5(seed.encode()).hexdigest())
def pick(lst, seed): return rng(seed).choice(lst)
def half(seed): return rng(seed).random() < 0.5   # 50% 확률

# ── 브랜드 풀 ──────────────────────────────────────────────────────────────
CLOTHES_BRANDS = [
    "나이키", "아디다스", "유니클로", "무신사 스탠다드", "커버낫",
    "노스페이스", "뉴발란스", "리바이스", "폴로", "챔피언",
    "캘빈클라인", "자라", "에잇세컨즈", "스파오", "탑텐",
    "라코스테", "MLB", "디스커버리", "컬럼비아", "K2",
]
JACKET_BRANDS = [
    "노스페이스", "파타고니아", "아크테릭스", "K2", "블랙야크",
    "디스커버리", "컬럼비아", "헤지스", "나이키", "아디다스",
]
SHOES_BRANDS = [
    "나이키", "뉴발란스", "아디다스", "컨버스", "반스",
    "닥터마틴", "살로몬", "아식스", "호카", "푸마", "리복",
]
SLIPPER_BRANDS = ["크록스", "버켄스탁", "플리플랍"]
BAG_BRANDS = [
    "노스페이스", "MLB", "코치", "MCM", "아크테릭스",
    "쌤소나이트", "빈폴", "로우로우", "칼린", "내셔널지오그래픽",
    "헤지스", "나이키", "아디다스",
]
PADDED_BRANDS = ["노스페이스", "K2", "블랙야크", "캐나다구스", "디스커버리", "아크테릭스"]

# ── 제거할 패턴 ────────────────────────────────────────────────────────────
REMOVE_PATTERNS = [
    r"OPPO\s*",
    r"노이즈\s*(?=이어폰|에어팟|버즈)",
    r"피트론\s*(?=이어폰|이어버드)",
    r"보트\s*(?=이어폰|버즈)",
    r"커버의 내용은 다음과 같습니다\.?",
    r"이하의 내용을 포함합니다\.?",
    r"다음 항목을 포함합니다\.?",
    r"포함 내용은 다음과 같습니다\.?",
    r"해당 제품에는 다음이 포함되어 있습니다\.?",
    r"줄줄(?=[가-힣A-Z])",   # 줄줄버즈 → 버즈 (앞 두 글자 제거)
]

# '의' 패턴이 허용되는 item 키워드
NAME_OF_OK = re.compile(r"신분증|운전면허|여권|지갑|건강보험|학생증|국군복지|사원증|출입카드")

# 이름 패턴
KR_SURNAMES = set("김이박최정강조윤장임한오서신권황안송류홍전고문양손배백허남심")
GIVEN_2 = ["민준","서연","지호","지원","민서","예린","수현","현우","지수","민지",
           "수빈","예준","도현","지안","하은","유진","승현","재원","은지","나은",
           "혜진","준혁","민혁","상현","지훈","성민","태민","재현","현준","시온",
           "아린","세아","하린","예나","지민","유나","소연","다은","현서","민아",
           "태양","동현","준서","건우","시우","주원","지유","채원","수아","윤서"]
KR_NAME_SET = frozenset(s+g for s in KR_SURNAMES for g in GIVEN_2)

# ── 브랜드 추가 로직 ───────────────────────────────────────────────────────
ITEM_BRAND_MAP = [
    # (item_name 패턴, 브랜드 풀, 뒤에 붙일 단어)
    (re.compile(r"^(패딩|점퍼|파카)$"),        PADDED_BRANDS, "패딩"),
    (re.compile(r"^(재킷|자켓|코트|점퍼)$"),   JACKET_BRANDS, None),
    (re.compile(r"^(티셔츠|맨투맨|후드|셔츠|블라우스|상의|하의|바지|청바지|치마|원피스|스웨터|코트)$"), CLOTHES_BRANDS, None),
    (re.compile(r"^(운동화|신발|구두|부츠)$"),  SHOES_BRANDS,  "운동화"),
    (re.compile(r"^(슬리퍼|샌들)$"),            SLIPPER_BRANDS, None),
    (re.compile(r"^(백팩|가방|숄더백|크로스백|핸드백|에코백)$"), BAG_BRANDS, "가방"),
]

def maybe_brand_item(name: str, seed: str) -> str:
    for pat, brands, suffix in ITEM_BRAND_MAP:
        if pat.match(name) and half(seed + name):
            brand = pick(brands, seed + name + "b")
            if suffix and suffix not in name:
                return f"{brand} {suffix}"
            return f"{brand} {name}"
    return name

# description 안의 의류/신발 단어에도 브랜드 추가 (50%)
DESC_CLOTH_PAT = re.compile(
    r"(?<![가-힣])(티셔츠|맨투맨|후드티|재킷|코트|패딩|청바지|바지|운동화|신발|슬리퍼|샌들)(?![가-힣])"
)
def maybe_brand_desc(desc: str, seed: str) -> str:
    def _repl(m):
        word = m.group(0)
        if not half(seed + word + m.start().__str__()):
            return word
        if word in ("슬리퍼","샌들"):
            brand = pick(SLIPPER_BRANDS, seed + word)
        elif word in ("운동화","신발"):
            brand = pick(SHOES_BRANDS, seed + word)
        elif word in ("재킷","코트","패딩"):
            brand = pick(JACKET_BRANDS, seed + word)
        else:
            brand = pick(CLOTHES_BRANDS, seed + word)
        return f"{brand} {word}"
    return DESC_CLOTH_PAT.sub(_repl, desc)

# ── 잘못된 '의' 패턴 수정 ─────────────────────────────────────────────────
def fix_name_of(desc: str, item_name: str) -> str:
    # "이름의 X" 형태에서 X가 신분증류가 아니면 '의' 제거
    def _repl(m):
        name_part = m.group(1)
        rest = m.group(2)
        if NAME_OF_OK.search(rest):
            return m.group(0)   # 유지
        # 이름만 남기고 '의' 제거
        return name_part + " " + rest
    desc = re.sub(r"([가-힣]{3,4})의 ([가-힣\s,]+)", _repl, desc)
    # "배상현의 생일" 같은 이상한 문장 → 제거
    desc = re.sub(r"[가-힣]{3,4}의 (?:생일|졸업|기념|파티)", "", desc)
    # "다이어리의 X 비스킷이 담긴 가방" 같은 패턴 → 자연스럽게
    desc = re.sub(r"([가-힣]+)의 ([가-힣A-Za-z ]+?)(?:이|가) 담긴", r"\1, \2이 든", desc)
    return desc.strip()

def fix_row(row: dict) -> dict:
    iname = row["item_name"]
    desc  = row["description"]
    seed  = row.get("station_name","") + row.get("receiving_date","") + row.get("item_name_en","")

    # 1. 제거 패턴 정리
    for pat in REMOVE_PATTERNS:
        desc = re.sub(pat, "", desc, flags=re.IGNORECASE)
        iname = re.sub(pat, "", iname, flags=re.IGNORECASE)

    # 2. 잘못된 '의' 패턴
    desc = fix_name_of(desc, iname)

    # 3. item_name에 브랜드 추가
    iname = maybe_brand_item(iname.strip(), seed)

    # 4. description에 브랜드 추가
    desc = maybe_brand_desc(desc, seed)

    # 5. 에어팟/버즈 앞 줄 제거 (무선인데 줄 붙은 것)
    desc = re.sub(r"줄+(에어팟|갤럭시버즈|버즈 이어폰|QCY 이어폰|소니 이어폰)", r"\1", desc)

    # 6. 공백/쉼표 정리
    desc  = re.sub(r",\s*,+", ",", desc)
    desc  = re.sub(r"\s{2,}", " ", desc).strip().strip(",").strip()
    iname = re.sub(r"\s{2,}", " ", iname).strip()

    row["item_name"]   = iname
    row["description"] = desc
    return row

def main():
    with open(FILE, encoding="cp949", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [dict(r) for r in reader]
    print(f"총 {len(rows):,}행")

    patched = [fix_row(r) for r in rows]

    with open(FILE, "w", encoding="cp949", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(patched)
    print("저장 완료")

    import sys; sys.stdout.reconfigure(encoding="utf-8")
    print("\n=== 의류 브랜드 샘플 ===")
    cnt = 0
    for r in patched:
        if any(b in r["item_name"] for b in ["나이키","아디다스","노스페이스","뉴발란스","커버낫","유니클로"]):
            print(f"  {r['item_name']:20s} | {r['description'][:40]}")
            cnt += 1
            if cnt >= 10: break

    print("\n=== 신발 샘플 ===")
    cnt = 0
    for r in patched:
        if any(b in r["item_name"] for b in ["컨버스","반스","뉴발란스","닥터마틴","살로몬","크록스","아식스"]):
            print(f"  {r['item_name']:20s} | {r['description'][:40]}")
            cnt += 1
            if cnt >= 6: break

    print("\n=== 고쳐진 케이스 확인 ===")
    for r in patched:
        if "OPPO" in r["description"] or "다음과 같" in r["description"]:
            print(f"  아직 남음: {r['description'][:50]}")

if __name__ == "__main__":
    main()
