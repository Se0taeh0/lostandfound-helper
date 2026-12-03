"""2-3 ②: Delhi Metro item_canon ↔ Open Images V7 클래스 1:1 매핑 테이블.

계층 클래스("Luggage and bags" 등 상위 클래스)는 제외하고 하위 클래스로 흡수.
이 테이블 자체가 보고서 산출물이다.
"""

# item_canon → Open Images V7 클래스명 (10개)
ITEM_TO_OPENIMAGES = {
    "bag": "Backpack",
    "purse": "Handbag",          # wallet/purse 통합 — OI의 "Wallet"은 샘플이 적어 Handbag으로 흡수
    "bottle": "Bottle",
    "phone": "Mobile phone",     # 상위 "Telephone" 제외
    "watch": "Watch",
    "umbrella": "Umbrella",
    "helmet": "Helmet",
    "laptop": "Laptop",
    "earbuds": "Headphones",     # OI에 earbuds 단독 클래스 없음 → Headphones로 매핑
    "shoes": "Footwear",
}
OPENIMAGES_TO_ITEM = {v: k for k, v in ITEM_TO_OPENIMAGES.items()}
CLASSES = sorted(ITEM_TO_OPENIMAGES.values())
