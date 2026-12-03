"""2-3 ④: dominant color 추출 — 중앙 크롭 → k-means(k=4) → 최대 클러스터 → 색상명(12색).

추출된 색상명은 텍스트 슬롯 ATTR과 문자열 매칭되어 S_attr 보조 신호로 쓰인다.
CLIP은 4장(8)에 따라 심화에서도 제외 — dominant color 방식까지만.
"""
import numpy as np

# 12색 기준 팔레트 (RGB)
PALETTE = {
    "black": (20, 20, 20), "white": (240, 240, 240), "grey": (128, 128, 128),
    "red": (200, 30, 30), "orange": (240, 130, 30), "yellow": (235, 210, 40),
    "green": (40, 150, 60), "blue": (40, 80, 190), "purple": (130, 60, 170),
    "pink": (235, 120, 170), "brown": (120, 75, 40), "silver": (190, 195, 200),
}


def dominant_color(img_rgb: np.ndarray, k: int = 4, center_frac: float = 0.6) -> str:
    """img_rgb: (H, W, 3) uint8. 반환: 색상명 문자열."""
    import cv2
    h, w = img_rgb.shape[:2]
    ch, cw = int(h * center_frac), int(w * center_frac)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = img_rgb[y0:y0 + ch, x0:x0 + cw]
    pixels = cv2.resize(crop, (64, 64)).reshape(-1, 3).astype(np.float32)

    _, labels, centers = cv2.kmeans(
        pixels, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
        3, cv2.KMEANS_PP_CENTERS,
    )
    top = centers[np.bincount(labels.ravel()).argmax()]
    names, refs = zip(*PALETTE.items())
    dists = np.linalg.norm(np.array(refs, dtype=np.float32) - top, axis=1)
    return names[int(dists.argmin())]
