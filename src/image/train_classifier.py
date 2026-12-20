"""2-3 ④: ResNet18 전이학습 — 2단계 (fc만 → 상위 블록 unfreeze 미세조정).

역할 정의 (2-3 ①, 가장 중요): 이 분류기는 "사진이 어떤 물건 카테고리인가"를 맞히는
S_item 교차 확인 신호까지만 담당한다. 레코드 검증 모델이 아니다.
실서비스에서는 접수 시 직원이 촬영한 사진을 입력으로 가정한다.

⚠️ ColorJitter는 분류기 학습에만 사용 — dominant color 추출과 병행 금지 (2-3 ④).

실행: Colab T4 등 GPU 환경 권장.
    python src/image/train_classifier.py --data data/openimages_crops --epochs-head 3 --epochs-ft 5
"""
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def loaders(root, batch=64):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tr = datasets.ImageFolder(f"{root}/train", train_tf)
    va = datasets.ImageFolder(f"{root}/validation", val_tf)
    return (DataLoader(tr, batch, shuffle=True, num_workers=2),
            DataLoader(va, batch, num_workers=2), tr.classes)


def run_epoch(model, loader, crit, opt, device, train=True):
    model.train(train)
    tot, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = crit(out, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            tot += len(y)
    return loss_sum / tot, correct / tot


def main(data, epochs_head, epochs_ft, out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, classes = loaders(data)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    crit = nn.CrossEntropyLoss()

    # 1단계: fc만 학습
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    for ep in range(epochs_head):
        tl, ta = run_epoch(model, train_dl, crit, opt, device)
        vl, va = run_epoch(model, val_dl, crit, opt, device, train=False)
        print(f"[head {ep+1}] train acc={ta:.3f}  val acc={va:.3f}")

    # 2단계: layer4 + fc unfreeze 미세조정
    for p in model.layer4.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    for ep in range(epochs_ft):
        tl, ta = run_epoch(model, train_dl, crit, opt, device)
        vl, va = run_epoch(model, val_dl, crit, opt, device, train=False)
        print(f"[ft   {ep+1}] train acc={ta:.3f}  val acc={va:.3f}")

    torch.save({"state_dict": model.state_dict(), "classes": classes}, out)
    print(f"saved → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/openimages_crops")
    ap.add_argument("--epochs-head", type=int, default=3)
    ap.add_argument("--epochs-ft", type=int, default=5)
    ap.add_argument("--out", default="outputs/image_classifier.pt")
    main(**vars(ap.parse_args()))
