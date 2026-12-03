"""
koreanized2.csv 자연스러운 한국식 표현으로 정리
- 중복 단어 제거 (나이키 나이키 → 나이키)
- 수표책/수표 제거
- 어색한 표현 교체
- 실제 분실물 기록 스타일로 정리
"""
import csv, re, sys
from pathlib import Path

FILE = Path(r"C:\Users\USER\Desktop\git\lost-and-found\data\delhimetrorail_kr_stations_koreanized2.csv")

# ── 제거/교체 패턴 ──────────────────────────────────────────────────────────
REMOVE_WORDS = [
    r"수표책?", r"수표장?", r"카나라\s*은행\s*수표", r"라지브\s*바티아\s*은행\s*수표",
    r"수슈마\s*데비의\s*수표", r"BOB\s*수표책?",
    r"팬키", r"납땜\s*세트", r"돌치", r"반사기",
    r"제록스", r"인치\s*테이프",
    r"온수기", r"강철물",
    r"펜\s*드라이브",
    r"모바일북",
    r"모바일\s*표식",
]

REPLACE_WORDS = [
    (r"물\s*물병", "물병"),
    (r"강철\s*물병", "스테인리스 물병"),
    (r"스테인리스\s*스틸\s*물병", "스테인리스 물병"),
    (r"스틸\s*물병", "스테인리스 물병"),
    (r"스틸\s*컨테이너", "스테인리스 용기"),
    (r"청바지\s*바지", "청바지"),
    (r"바지\s*정장", "정장 바지"),
    (r"비조워치", "스마트워치"),
    (r"테크노\s*모바일", "스마트폰"),
    (r"오포\s*모바일", "스마트폰"),
    (r"이동하는", "스마트폰"),
    (r"펜\s*드라이브", "USB"),
    (r"약초", "약"),
    (r"연구표", "메모장"),
    (r"서적", "책"),
    (r"의약품", "약"),
    (r"의류\s*주얼리", "의류, 장신구"),
    (r"외용\s*물약", "약"),
    (r"충전함과\s*", ""),
    (r"지하철\s*카드", "교통카드"),
    (r"신분증\s*제록스", "신분증 사본"),
    (r"통장\s*및\s*수표책?", "통장"),
    (r"수표책?\s*및\s*통장", "통장"),
    (r"수표책?\s*통장", "통장"),
    (r"통장\s*수표책?", "통장"),
    (r"헌\s*옷", "옷"),
    (r"낡은\s*옷", "옷"),
    (r"오래된\s*옷", "옷"),
    (r"포함된\s*([가-힣\s]+)이\s*포함된", r"\1 포함"),  # "포함된 X이 포함된" 중복
    (r"가방에\s*있는\s*[가-힣]{3,4}의\s*생일", ""),      # "가방에 있는 배상현의 생일"
    (r"다이어리의\s*([가-힣A-Za-z ]+?)(?:이|가)\s*담긴\s*가방", r"다이어리, \1 든 가방"),
    (r"의\s*에코백$", " 포함 에코백"),
    (r"가방이\s*든\s*가방", "가방"),
    (r"이\s*든\s*가방에\s*있는", "이 든 가방"),
    (r"포함된\s*신분증\s*지갑이\s*포함된", "신분증이 든"),
    (r"\bApple\b", "애플"),
    (r"\bSKY\s*BAG\b", "가방"),
    (r"캐서롤", "냄비"),
    (r"멀티미터", "측정기"),
    (r"레터헤드\s*용지", "서류"),
    (r"페이티엠\s*사운드\s*박스", "블루투스 스피커"),
    (r"납세자증", "사업자등록증"),
    (r"의료\s*진단서", "진단서"),
    (r"우산\s*포함", "우산 포함"),
]

# ── 중복 단어 제거 ─────────────────────────────────────────────────────────
BRANDS = [
    "나이키","아디다스","노스페이스","뉴발란스","컨버스","반스","닥터마틴","살로몬",
    "아식스","호카","푸마","리복","버켄스탁","크록스","K2","블랙야크","파타고니아",
    "아크테릭스","디스커버리","컬럼비아","헤지스","빈폴","MLB","폴로","라코스테",
    "챔피언","자라","유니클로","무신사 스탠다드","커버낫","스파오","탑텐","에잇세컨즈",
    "MCM","코치","칼린","로우로우","내셔널지오그래픽","쌤소나이트","MLBㅑ",
    "리바이스","캘빈클라인","에어팟","갤럭시버즈",
]

def remove_dup_words(text: str) -> str:
    """X X → X (연속 중복 단어/브랜드 제거)"""
    # 한글/영어 단어 중복
    text = re.sub(r'\b([A-Za-z가-힣]+)\s+\1\b', r'\1', text)
    # 특정 브랜드 중복
    for b in BRANDS:
        text = re.sub(re.escape(b) + r'\s+' + re.escape(b), b, text)
    return text

def normalize(text: str) -> str:
    if not text:
        return text

    # 1. 제거
    for pat in REMOVE_WORDS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)

    # 2. 교체
    for pat, repl in REPLACE_WORDS:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)

    # 3. 중복 단어 제거
    text = remove_dup_words(text)

    # 4. 공백/쉼표 정리
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"[,\s]+$|^[,\s]+", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r",\s*$", "", text)
    return text.strip()

# item_name 이상한 것들 정리
ITEM_NAME_FIXES = [
    (r"^수표책?$",                    "서류"),
    (r"^수표$",                       None),   # 삭제 → 빈값
    (r"^라지브\s*바티아\s*은행\s*수표$", None),
    (r"^수슈마\s*데비의\s*수표$",       None),
    (r"수표책?\s*[,，]\s*일기장",       "일기장"),
    (r"통장\s*[,，]\s*수표책?[,，\s].*", "통장"),
    (r"가방\s*[,，]\s*ATM\s*카드.*",   "가방"),
    (r"가방\s*[,，]\s*수표책?.*",       "가방"),
    (r".*수표.*신분증.*옷.*",           "가방"),
    (r"^이동하는$",                    "스마트폰"),
    (r"^약초$",                       "약"),
    (r"^서적$",                       "책"),
    (r"^연구표$",                     "메모장"),
    (r"^비조워치$",                    "스마트워치"),
    (r"^파워뱅크$",                    "보조배터리"),
    (r"^오포\s*모바일$",               "스마트폰"),
    (r"^테크노\s*모바일$",             "스마트폰"),
]

def fix_item_name(name: str) -> str:
    for pat, repl in ITEM_NAME_FIXES:
        if re.search(pat, name, re.IGNORECASE):
            if repl is None:
                return ""
            return repl
    return normalize(name)

def main():
    with open(FILE, encoding="cp949", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [dict(r) for r in reader]
    print(f"총 {len(rows):,}행")

    for r in rows:
        r["item_name"]   = fix_item_name(r["item_name"])
        r["description"] = normalize(r["description"])

    with open(FILE, "w", encoding="cp949", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("저장 완료")

    sys.stdout.reconfigure(encoding="utf-8")
    print("\n=== 중복 확인 (남은 것) ===")
    dup = re.compile(r'([가-힣A-Za-z]{2,})\s+\1')
    cnt = 0
    for r in rows:
        for field in ["item_name","description"]:
            if dup.search(r[field]):
                print(f"  [{field}] {r[field][:60]}")
                cnt += 1
                if cnt >= 10: break
    if cnt == 0:
        print("  없음!")

    print("\n=== 수표 확인 ===")
    left = [r for r in rows if '수표' in r['item_name'] or '수표' in r['description']]
    print(f"  남은 것: {len(left)}개")
    for r in left[:5]:
        print(f"  {r['item_name']:15s} | {r['description'][:40]}")

    print("\n=== 랜덤 샘플 30개 ===")
    import random; random.seed(99)
    for r in random.sample(rows, 30):
        print(f"  {r['item_name']:20s} | {r['description'][:45]}")

if __name__ == "__main__":
    main()
