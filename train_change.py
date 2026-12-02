#!/usr/bin/env python3
"""변화 검출 모델 학습 (before/after 쌍 -> 훼손 유형별 마스크).

구조: 공유 가중치 SegFormer(MiT) 인코더(ImageNet 사전학습) + 단계별 특징 융합([A, B, |A-B|]) + 경량 디코더
      + 전해상도 스템(픽셀 차이)으로 가는 물체(긁힘, 나뭇가지)까지 복원.
출력: 6클래스(0=배경, 1~5=scratch/stain/mold/dent/graffiti). 평가는 '훼손 전체(1-p_bg)'로 클래스 무관 비교.

예)  python train_change.py --data synth --name base --epochs 60
이어서 학습: 같은 명령을 다시 실행하면 ckpt/<name>_last.pt 에서 자동 재개한다.
모델 선택은 합성 검증(val)으로만 한다. 실제 쌍(real_pairs)은 최종 평가에만 쓴다.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
N_CLS = 6
FP_AREA = 5e-4


# ----------------------------------------------------------------------------- 모델
def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ChangeNet(nn.Module):
    def __init__(self, backbone="nvidia/mit-b2", pretrained=True, dim=128):
        super().__init__()
        from transformers import SegformerConfig, SegformerModel
        if pretrained:
            self.enc = SegformerModel.from_pretrained(backbone)
        else:   # 테스트용: 무작위 초기화 (b2 구조)
            self.enc = SegformerModel(SegformerConfig(depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512]))
        ch = self.enc.config.hidden_sizes
        self.fuse = nn.ModuleList([cbr(c * 3, dim, 1) for c in ch])
        self.dec = cbr(dim * 4, dim, 3)
        self.stem = nn.Sequential(cbr(9, 24), cbr(24, 24))
        self.head = nn.Sequential(cbr(dim + 24, 48), nn.Conv2d(48, N_CLS, 1))

    def encoder_params(self):
        return self.enc.parameters()

    def new_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("enc.")]

    def forward(self, a, b):
        fa = self.enc(pixel_values=a, output_hidden_states=True).hidden_states
        fb = self.enc(pixel_values=b, output_hidden_states=True).hidden_states
        size0 = fa[0].shape[-2:]
        outs = []
        for i, (x, y) in enumerate(zip(fa, fb)):
            f = self.fuse[i](torch.cat([x, y, (x - y).abs()], 1))
            outs.append(F.interpolate(f, size=size0, mode="bilinear", align_corners=False))
        d = self.dec(torch.cat(outs, 1))
        d = F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False)
        s = self.stem(torch.cat([a, b, (a - b).abs()], 1))
        return self.head(torch.cat([d, s], 1))


# ----------------------------------------------------------------------------- 데이터
def read_rgb(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))


def jitter_photo(img, rng, strong=False):
    x = img.astype(np.float32) / 255.0
    g = rng.uniform(0.6, 1.6) if strong else rng.uniform(0.85, 1.2)
    x = np.clip(x, 0, 1) ** g
    x = x * rng.uniform(0.7, 1.3) if strong else x * rng.uniform(0.92, 1.08)
    x = x * (1 + (rng.uniform(-0.08, 0.08, 3) if strong else rng.uniform(-0.03, 0.03, 3)))
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def jitter_warp(img, rng, mag=0.02):
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-mag, mag, (4, 2)).astype(np.float32) * np.float32([w, h])
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_REFLECT)


class PairData(Dataset):
    def __init__(self, root, split, crop=512, train=True, p_neg=0.2, p_focus=0.7, max_items=0, neg_warp=0.02, scale=(0.75, 1.25)):
        self.root, self.crop, self.train, self.p_neg, self.p_focus = Path(root), crop, train, p_neg, p_focus
        self.scale = scale
        self.neg_warp = neg_warp
        rows = [json.loads(l) for l in open(self.root / "manifest.jsonl", encoding="utf-8")]
        self.rows = [r for r in rows if r["split"] == split]
        if max_items:
            self.rows = self.rows[:max_items]
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.rows)

    def load(self, r):
        a = read_rgb(self.root / r["before"])
        b = read_rgb(self.root / r["after"])
        m = cv2.imdecode(np.fromfile(str(self.root / r["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if b.shape != a.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        return a, b, m

    def __getitem__(self, i):
        a, b, m = self.load(self.rows[i])
        if not self.train:
            return to_tensor(a), to_tensor(b), torch.from_numpy(m.astype(np.int64))
        rng = self.rng
        if rng.random() < self.p_neg:                      # 온라인 hard negative: 시점·조명만 바뀐 쌍
            b = jitter_photo(jitter_warp(a, rng, self.neg_warp) if self.neg_warp > 0 else a.copy(), rng, strong=True)
            m = np.zeros_like(m)
        else:
            b = jitter_photo(b, rng)
        a = jitter_photo(a, rng) if rng.random() < 0.5 else a
        s = rng.uniform(*self.scale)                       # 스케일 증강
        if abs(s - 1) > 0.02:
            h, w = m.shape
            nh, nw = int(h * s), int(w * s)
            a, b = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA), cv2.resize(b, (nw, nh), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
        h, w = m.shape
        c = self.crop
        if h < c or w < c:
            ph, pw = max(0, c - h), max(0, c - w)
            a = cv2.copyMakeBorder(a, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            b = cv2.copyMakeBorder(b, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            h, w = m.shape
        ys, xs = np.nonzero(m)
        if len(ys) and rng.random() < self.p_focus:        # 훼손이 들어간 위치 중심으로 자르기
            k = rng.integers(len(ys))
            cy, cx = ys[k], xs[k]
            y0 = int(np.clip(cy - rng.integers(40, c - 40), 0, h - c))
            x0 = int(np.clip(cx - rng.integers(40, c - 40), 0, w - c))
        else:
            y0, x0 = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
        a, b, m = a[y0:y0 + c, x0:x0 + c], b[y0:y0 + c, x0:x0 + c], m[y0:y0 + c, x0:x0 + c]
        if rng.random() < 0.5:
            a, b, m = a[:, ::-1], b[:, ::-1], m[:, ::-1]
        if rng.random() < 0.3:
            a, b, m = a[::-1], b[::-1], m[::-1]
        return to_tensor(np.ascontiguousarray(a)), to_tensor(np.ascontiguousarray(b)), \
            torch.from_numpy(np.ascontiguousarray(m).astype(np.int64))


# ----------------------------------------------------------------------------- 손실·검증
def loss_fn(logits, y):
    w = torch.tensor([1.0] + [3.0] * (N_CLS - 1), device=logits.device)
    ce = F.cross_entropy(logits.float(), y, weight=w)
    p_fg = 1 - F.softmax(logits.float(), 1)[:, 0]
    t = (y > 0).float()
    inter = (p_fg * t).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p_fg.sum((1, 2)) + t.sum((1, 2)) + 1)
    pos = t.sum((1, 2)) > 0
    dice = dice[pos].mean() if pos.any() else logits.sum() * 0
    return ce + dice


def pad32(x):
    h, w = x.shape[-2:]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    return F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x


@torch.no_grad()
def infer_fg(model, a, b, dev):
    """(H,W,3) uint8 두 장 -> 훼손 확률맵(H,W) float. 긴 변 그대로(최대 1024) 전체 이미지 추론."""
    h, w = a.shape[:2]
    ta, tb = to_tensor(a)[None].to(dev), to_tensor(b)[None].to(dev)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        lg = model(pad32(ta), pad32(tb))
    p = 1 - F.softmax(lg.float(), 1)[0, 0, :h, :w]
    return p.cpu().numpy()


@torch.no_grad()
def validate(model, ds, dev, thr=0.5):
    model.eval()
    ious, fps = [], []
    for i in range(len(ds)):
        a, b, m = ds.load(ds.rows[i])
        pred = infer_fg(model, a, b, dev) > thr
        gt = m > 0
        if gt.any():
            ious.append((pred & gt).sum() / max(1, (pred | gt).sum()))
        else:
            fps.append(float(pred.mean() >= FP_AREA))
    iou = float(np.mean(ious)) if ious else 0.0
    fp = float(np.mean(fps)) if fps else 0.0
    n_i, n_f = len(ious), len(fps)
    score = (iou * n_i + (1 - fp) * n_f) / max(1, n_i + n_f)     # 쌍 단위 점수: 훼손쌍=IoU, 정상쌍=오탐 없으면 1
    return iou, fp, score


# ----------------------------------------------------------------------------- 학습
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synth")
    ap.add_argument("--name", default="base")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--scale-min", type=float, default=0.75, help="학습 스케일 증강 하한")
    ap.add_argument("--scale-max", type=float, default=1.25, help="학습 스케일 증강 상한")
    ap.add_argument("--lr", type=float, default=6e-5, help="인코더 학습률(새 층은 10배)")
    ap.add_argument("--p-neg", type=float, default=0.2, help="온라인 hard negative 비율")
    ap.add_argument("--neg-warp", type=float, default=0.02, help="온라인 negative 의 시점 변화 크기(0=시점 증강 없음)")
    ap.add_argument("--val-data", default="", help="검증에 쓸 합성 폴더(기본: --data 와 같음). 어블레이션에서 모델 선택 기준을 맞출 때 사용")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-items", type=int, default=0, help="테스트용: 데이터 일부만 사용")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("ckpt").mkdir(exist_ok=True)
    tr = PairData(a.data, "train", a.crop, True, a.p_neg, max_items=a.max_items, neg_warp=a.neg_warp, scale=(a.scale_min, a.scale_max))
    va = PairData(a.val_data or a.data, "val", a.crop, False, max_items=a.max_items)
    if len(va) == 0:
        raise SystemExit("val 분할이 비어 있음: synth_damage.py 를 --val-spaces 로 다시 실행하세요.")
    dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    model = ChangeNet(a.backbone, pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW([{"params": model.encoder_params(), "lr": a.lr},
                             {"params": model.new_params(), "lr": a.lr * 10}], weight_decay=0.01)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 10], total_steps=total, pct_start=0.08)

    last, best_p = Path(f"ckpt/{a.name}_last.pt"), Path(f"ckpt/{a.name}_best.pt")
    ep0, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=dev)
        if ck.get("epochs") not in (None, a.epochs):
            raise SystemExit(f"이전 학습은 --epochs {ck['epochs']} 였습니다. 같은 값으로 재개하거나 ckpt/{a.name}_last.pt 를 지우고 새로 시작하세요.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ep0, best, log = ck["epoch"], ck["best"], ck["log"]
        print(f"재개: epoch {ep0}/{a.epochs} (best {best:.3f})")
    print(f"학습 {len(tr)}쌍, 검증 {len(va)}쌍, 장치 {dev}, 배치 {a.batch}, crop {a.crop}")

    for ep in range(ep0, a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for xa, xb, y in dl:
            xa, xb, y = xa.to(dev), xb.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model(xa, xb)
            loss = loss_fn(lg, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        iou, fp, score = validate(model, va, dev)
        log.append({"epoch": ep + 1, "loss": tot / len(dl), "val_iou": iou, "val_fp": fp, "val_score": score})
        flag = ""
        if score > best:
            best = score; torch.save(model.state_dict(), best_p); flag = "  *best"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "best": best, "log": log, "epochs": a.epochs}, last)
        print(f"[{ep + 1:3d}/{a.epochs}] loss {tot / len(dl):.4f} | val IoU {iou:.3f} FP {fp:.2f} score {score:.3f} "
              f"| {time.time() - t0:.0f}s{flag}", flush=True)
    with open(f"ckpt/{a.name}_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print(f"완료. 최고 검증 점수 {best:.3f} -> {best_p}")


if __name__ == "__main__":
    main()
