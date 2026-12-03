"""
delhimetrorail_kr_stations_patched.csv → koreanized.csv
- item_name: 인도/어색한 표현 → 한국식
- item_name: 이어버드 → 에어팟/갤럭시버즈 등 랜덤
- description: 카드명 → 신한카드/국민카드 등 랜덤
- description: 이어버드 → 브랜드명
- description: 이름만 있으면 "이름의 신분증" 형태로
- description: 중복단어 제거
- description: 인도 잔재 정리
"""

import csv, re, random, hashlib
from pathlib import Path

INPUT  = Path(r"C:\Users\USER\Desktop\git\lost-and-found\data\delhimetrorail_kr_stations_patched.csv")
OUTPUT = Path(r"C:\Users\USER\Desktop\git\lost-and-found\data\delhimetrorail_kr_stations_koreanized2.csv")

# ── 시드 기반 난수 ──────────────────────────────────────────────────────────
def rng(seed: str) -> random.Random:
    return random.Random(hashlib.md5(seed.encode()).hexdigest())

def weighted(options: list[tuple[str,int]], seed: str) -> str:
    r = rng(seed)
    names, weights = zip(*options)
    return r.choices(names, weights=weights, k=1)[0]

# ── 이름 풀 ─────────────────────────────────────────────────────────────────
SURNAMES   = list("김이박최정강조윤장임한오서신권황안송류홍전고문양손배백허남심")
GIVEN_2    = ["민준","서연","지호","지원","민서","예린","수현","현우","지수","민지",
              "수빈","예준","도현","지안","하은","유진","승현","재원","은지","나은",
              "혜진","준혁","민혁","상현","지훈","성민","태민","재현","현준","시온",
              "아린","세아","하린","예나","지민","유나","소연","다은","현서","민아",
              "태양","동현","준서","건우","시우","주원","지유","채원","수아","윤서"]

def rand_name(seed: str) -> str:
    r = rng(seed)
    return r.choice(SURNAMES) + r.choice(GIVEN_2)

# ── 카드/이어폰 풀 ─────────────────────────────────────────────────────────
BANK_CARDS = [("신한카드",18),("국민카드",17),("하나카드",14),("우리카드",12),
              ("롯데카드",10),("삼성카드",10),("NH농협카드",8),("IBK기업카드",5),
              ("카카오뱅크카드",4),("토스카드",2)]
TRANSIT    = [("T머니",60),("캐시비",40)]
EARPHONES  = [("에어팟",35),("갤럭시버즈",28),("줄이어폰",15),
              ("버즈 이어폰",10),("소니 이어폰",7),("QCY 이어폰",5)]
PHONES     = [("갤럭시",45),("아이폰",35),("샤오미",8),("LG폰",7),("기타 스마트폰",5)]

def rand_bank(seed):   return weighted(BANK_CARDS, seed)
def rand_transit(seed): return weighted(TRANSIT,    seed)
def rand_ear(seed):    return weighted(EARPHONES,  seed)
def rand_phone(seed):  return weighted(PHONES,     seed)

# ── item_name 매핑 ──────────────────────────────────────────────────────────
# (정규식 패턴, 대체값 or callable(seed)->str)
ITEM_NAME_MAP: list[tuple[str, str|None]] = [
    # 이어버드류 → 브랜드 (callable로 처리)
    (r"^이어버드 케이스$",      "__ear_case__"),
    (r"^이어버드$",            "__ear__"),
    (r"^이어폰$",             "__ear__"),
    (r"^헤드폰$",             "헤드셋"),
    (r"^넥밴드$",             "목걸이"),
    # 가방류
    (r"황마\s*가방",           "에코백"),
    (r"트롤리\s*가방",          "캐리어"),
    (r"캐리어\s*가방",          "캐리어"),
    (r"옷이\s*든\s*캐리어\s*가방", "캐리어"),
    (r"옷이\s*든\s*가방",       "가방"),
    (r"옷이\s*든\s*비닐봉투",    "비닐봉투"),
    (r"빈\s*가방",             "가방"),
    (r"빈\s*핸드백",           "핸드백"),
    (r"빈\s*이어폰\s*케이스",    "이어폰 케이스"),
    (r"옷\s*가방",             "가방"),
    (r"비닐봉지",              "비닐봉투"),
    (r"슬링백",               "숄더백"),
    (r"힙색",                "크로스백"),
    (r"파우치",               "파우치"),
    # 의류
    (r"^사리$",              "여성 의류"),
    (r"^정장$",              "정장"),
    (r"^침낭$",              "담요"),
    # 장신구
    (r"결혼\s*목걸이",          "목걸이"),
    (r"^장식품$",             "장신구"),
    # 카드류
    (r"아다르\s*카드|아다르카드",   "신분증"),
    (r"^PAN\s*카드$",         "신분증"),
    (r"^VI\s*카드$",          "신분증"),
    (r"^은행\s*카드$",         "__bank__"),
    (r"^교통카드$",           "__transit__"),
    # 전자기기
    (r"USB\s*드라이브",        "USB"),
    (r"^휴대폰$",             "__phone__"),
    # 기타
    (r"^서류철$",             "서류 봉투"),
    # 인도 의류
    (r"^쿠르티$",             "여성 상의"),
    (r"쿠르타\s*파자마",        "바지 세트"),
    (r"^플라조$",             "와이드팬츠"),
    # 불필요 수식어
    (r"^옷이\s*든\s*캐리어",     "캐리어"),
    (r"^빈\s*캐리어$",         "캐리어"),
    (r"^오래된\s*옷이\s*든\s*캐리어", "캐리어"),
    (r"^빈\s*지갑$",           "지갑"),
    (r"^이어폰\s*넥밴드$",      "블루투스 이어폰"),
    (r"^입간판$",             "배너"),
    # 복합 (앞 항목이 제거되고 단일화)
    (r"^지갑,\s*현금$",        "지갑"),
    (r"^가방,\s*도시락$",       "가방"),
    (r"^병,\s*우산$",          "물병"),
    (r"^가방,\s*병$",          "가방"),
]

_EAR_BRAND_PAT = re.compile(
    r"에어팟|갤럭시버즈|갤럭시 버즈|줄이어폰|버즈 이어폰|소니 이어폰|QCY 이어폰|줄버즈 이어폰"
)

def patch_item_name(name: str, seed: str) -> str:
    for pattern, repl in ITEM_NAME_MAP:
        if re.search(pattern, name, re.IGNORECASE):
            if repl == "__ear__":
                return rand_ear(seed + "ear")
            if repl == "__ear_case__":
                brand = rand_ear(seed + "ear").replace(" 이어폰","").replace("줄","유선")
                return brand + " 케이스"
            if repl == "__bank__":
                return rand_bank(seed + "bank")
            if repl == "__transit__":
                return rand_transit(seed + "transit")
            if repl == "__phone__":
                return rand_phone(seed + "phone")
            if repl is not None:
                return re.sub(pattern, repl, name, flags=re.IGNORECASE)
    # 색상+이어버드 → 색상+브랜드 (예: "검은색 이어버드")
    if re.search(r"이어버드|이어폰", name):
        brand = rand_ear(seed + "ear")
        return re.sub(r"이어버드|이어폰", brand, name)
    return name

# ── description 패치 ────────────────────────────────────────────────────────
INDIAN_BANK = re.compile(
    r"(?:코탁|Kotak|SBI|PNB|AXIS|Axis|HDFC|ICICI|IDBI|액시스|에이치디에프씨)\s*(?:은행\s*)?카드"
)
GENERIC_BANK = re.compile(r"(?<![신한국민하나우리롯데삼성])은행\s*카드")

DESC_CLEANUP: list[tuple[str, str|None]] = [
    (r"\bPAN\b", None), (r"\bVI\b", None), (r"\bRC\b", "자동차등록증"),
    (r"\bATM\b", "현금카드"), (r"\bENO\b", None), (r"\bCGHS\b", None),
    (r"\bEPF\b", None), (r"REDMI", "레드미"), (r"\bJUTI\b", "슬리퍼"),
    (r"\bPLAZO\b", "플라조"), (r"\bCWA\b", None), (r"\bNAAZ\b", None),
    (r"세금 ID 카드|세금 신분증", "신분증"),
    (r"유권자 ID 카드|유권자 신분증", "신분증"),
    (r"ID 카드 카드|ID 카드", "신분증"),
    (r"구내식당 카드", "사원증"), (r"군인\s*복지\s*카드", "국군복지카드"),
    (r"스타 건강 카드|의료 카드", "건강보험카드"),
    (r"대학 ID|대학\s*I-CARD|대학\s*ID\s*카드", "학생증"),
    (r"이마 장식|이어 장식", None), (r"발가락 링", "발찌"),
    (r"펜드라이브", "USB"), (r"출입카드키", "출입카드"),
    (r"웨딩 카드", "청첩장"), (r"플라스크", "보온병"),
    (r"반다나(?!\s*[가-힣])", "스카프"), (r"이어링", "귀걸이"),
    (r"소누쿠마르", ""), (r"\bHMT\b", ""),
    (r"(?:코탁|액시스|에이치디에프씨)\b", ""),
]

INDIAN_KR_NAMES = [
    r"아칸샤\s*그로버", r"안주\s*그로버", r"마힐런", r"사텐더\s*프라사드",
    r"반다나\s*데비", r"나레시\s*파스완", r"산제이\s*야다브", r"마히마\s*자인",
    r"사티엔더", r"타티야나\s*바쿨리나", r"찬단\s*야다브", r"체탄\s*쿠마르",
    r"란짓\s*싱", r"소누\s*쿠마르", r"소피아\s*사라\s*마테우",
    r"수라즈\s*쿠마르", r"타룬\s*샤르마", r"아비셰크\s*고르", r"포오자\s*바레스",
    r"디네시", r"아시프", r"시타람", r"부다람",
    r"\bSitaram\b", r"\bDinesh\b", r"\bAsif\b", r"\bBudharam\b",
    r"\bSUNITA\b", r"\bANAND\b",
]
SINGLE_CAPS = r"\b(DINESH|ASIF|BUDHARAM|SITARAM|VANDANA|SATENDER|NARESH|SANJAY|MAHIMA|SURAJ|TARUN|ABHISHEK|POOJA|CHANDAN|RANJEET|SONU|SOFIA|SUNITA|ANAND|DEVI|KUMAR|SINGH|SHARMA)\b"

# 생성 가능한 한국 이름 집합 (성씨+이름 조합만 이름으로 인정)
_KR_NAME_SET = frozenset(s + g for s in SURNAMES for g in GIVEN_2)

def _is_kr_name(text: str) -> bool:
    return text.strip() in _KR_NAME_SET

def _is_kr_names(text: str) -> bool:
    """단일 또는 복수 한국 이름 (이름 & 이름)인지 판별."""
    parts = re.split(r"\s*[&및]\s*", text.strip())
    return len(parts) >= 1 and all(_is_kr_name(p) for p in parts)

_EAR_FULL = re.compile(
    r"(?:에어팟|갤럭시버즈|갤럭시 버즈|QCY|소니|버즈|유선)(?:\s+(?:이어폰|이어버드|버즈))?"
    r"|줄이어폰|줄버즈 이어폰|이어버드|(?<![가-힣])이어폰(?![가-힣])"
)

def _dedup_ear(text: str) -> str:
    ms = list(_EAR_FULL.finditer(text))
    if len(ms) <= 1:
        return text
    for m in reversed(ms[1:]):
        text = text[:m.start()] + text[m.end():]
    return re.sub(r"\s{2,}", " ", text).strip()

def patch_description(desc: str, item_name: str, seed: str) -> str:
    # 1. 인도 이름 (영어 대문자) → 한국 이름
    def _repl_caps(m):
        return rand_name(seed + "n" + m.group(0))
    desc = re.sub(r"\b([A-Z]{3,}(?:\s+[A-Z]{3,}){1,2})\b", _repl_caps, desc)
    desc = re.sub(SINGLE_CAPS, _repl_caps, desc)
    for pat in INDIAN_KR_NAMES:
        desc = re.sub(pat, lambda m: rand_name(seed + "n" + m.group(0)), desc)

    # 2. 인도 은행 카드 → 한국 카드
    def _repl_indian_bank(m):
        return rand_bank(seed + "ib" + m.start().__str__())
    desc = INDIAN_BANK.sub(_repl_indian_bank, desc)

    # 3. 일반 "은행 카드" → 한국 카드
    def _repl_bank(m):
        return rand_bank(seed + "b" + m.start().__str__())
    desc = GENERIC_BANK.sub(_repl_bank, desc)

    # 4. 이어버드/이어폰 → 브랜드 (중복 제거 후)
    desc = _dedup_ear(desc)
    if not _EAR_BRAND_PAT.search(desc):
        def _repl_ear(m):
            return rand_ear(seed + "e" + m.start().__str__())
        desc = re.sub(r"이어버드|(?<![가-힣])이어폰(?![가-힣])", _repl_ear, desc)

    # 5. 교통카드 → T머니/캐시비
    def _repl_transit(m):
        return rand_transit(seed + "t" + m.start().__str__())
    desc = re.sub(r"교통\s*카드", _repl_transit, desc)

    # 6. 나머지 인도 잔재 정리
    for pat, repl in DESC_CLEANUP:
        desc = re.sub(pat, "" if repl is None else repl, desc, flags=re.IGNORECASE)

    # 7. 이름만 있는 description → "이름의 [물품]" 형태
    desc = desc.strip()
    if _is_kr_names(desc):
        desc = desc + "의 " + item_name

    # 8. 중복 단어 제거
    desc = _dedup_list(desc)

    # 9. 공백/쉼표 정리
    desc = re.sub(r",\s*,+", ",", desc)
    desc = re.sub(r"\s{2,}", " ", desc)
    desc = desc.strip().strip(",").strip()
    return desc

def _dedup_list(text: str) -> str:
    """쉼표 구분 리스트에서 중복 항목 제거."""
    parts = re.split(r"([,])", text)
    seen, result = set(), []
    for part in parts:
        s = part.strip()
        if s == ",":
            result.append(part)
        elif s in seen:
            if result and result[-1].strip() == ",":
                result.pop()
        else:
            seen.add(s)
            result.append(part)
    return "".join(result).strip().strip(",").strip()

_EAR_BRANDS = ["에어팟","갤럭시버즈","줄이어폰","버즈 이어폰","소니 이어폰","QCY 이어폰"]

def patch_row(row: dict) -> dict:
    seed = row.get("station_name","") + row.get("receiving_date","") + row.get("item_name_en","")
    row["item_name"] = patch_item_name(row["item_name"], seed)
    row["description"] = patch_description(row["description"], row["item_name"], seed + row["description"])

    # item_name이 이어폰 브랜드인데 description에 다른 브랜드가 있으면 맞춰줌
    iname = row["item_name"]
    desc  = row["description"]
    if iname in _EAR_BRANDS and _EAR_BRAND_PAT.search(desc):
        # description의 이어폰 브랜드를 item_name 브랜드로 통일
        def _sync(m): return iname
        row["description"] = _EAR_BRAND_PAT.sub(_sync, desc, count=1)
        # 중복 제거
        row["description"] = _dedup_ear(row["description"])

    return row

def main():
    import sys
    print(f"읽는 중: {INPUT}", flush=True)
    with open(INPUT, encoding="cp949", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    print(f"총 {len(rows):,}행", flush=True)

    patched = [patch_row(dict(r)) for r in rows]

    with open(OUTPUT, "w", encoding="cp949", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(patched)
    print(f"저장 완료: {OUTPUT}", flush=True)

    sys.stdout.reconfigure(encoding="utf-8")
    print("\n=== 샘플 ===")
    import random as _r
    _r.seed(7)
    for r in _r.sample(patched, 25):
        print(f"  {r['item_name']:15s} | {r['description']}")

if __name__ == "__main__":
    main()
