"""2-3 ③: Open Images V7 부분 다운로드 + 바운딩 박스 크롭.

⚠️ 전체 데이터셋은 수백 GB — 반드시 fiftyone 클래스 필터로 필요한 클래스·수량만 받을 것.
   (10클래스 × 400장 ≈ 1~2GB)
⚠️ Colab에서 실행 시 결과를 Google Drive에 압축 캐시할 것 (세션 종료 시 재다운로드 방지).

실행 환경: Colab/Kaggle (GPU 불필요, 다운로드만). 이 저장소의 CPU 파이프라인과 독립.
    pip install fiftyone
    python src/image/download_openimages.py --per-class 400 --out data/openimages_crops
"""
import argparse
from pathlib import Path

from class_mapping import CLASSES


def download_and_crop(per_class: int, out_dir: str):
    import fiftyone as fo
    import fiftyone.zoo as foz
    from PIL import Image

    out = Path(out_dir)
    for split in ["train", "validation"]:
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=CLASSES,                    # 클래스 필터 — 전체 다운로드 금지
            max_samples=per_class * len(CLASSES),
            shuffle=True,
            seed=42,
        )
        for sample in ds:
            if sample.ground_truth is None:
                continue
            img = None
            for det in sample.ground_truth.detections:
                if det.label not in CLASSES:
                    continue
                if img is None:
                    img = Image.open(sample.filepath).convert("RGB")
                W, H = img.size
                x, y, w, h = det.bounding_box   # 상대좌표
                # 물건이 화면 일부에만 있는 사진은 박스로 크롭해 학습 (근접 촬영 배포 조건과 일치)
                if w * h < 0.02:                # 너무 작은 박스는 제외
                    continue
                crop = img.crop((int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)))
                cls_dir = out / split / det.label.replace(" ", "_")
                cls_dir.mkdir(parents=True, exist_ok=True)
                n = len(list(cls_dir.glob("*.jpg")))
                if n >= per_class:
                    continue
                crop.save(cls_dir / f"{sample.id}_{n}.jpg", quality=90)
        fo.delete_dataset(ds.name)
    print(f"done → {out} (Google Drive에 zip 캐시 권장)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--out", default="data/openimages_crops")
    a = ap.parse_args()
    download_and_crop(a.per_class, a.out)
