#!/usr/bin/env python3
"""학습한 변화 검출 모델로 실제 쌍(A=before->after, B=before->same)을 예측해 폴더에 저장한다.
python predict_change.py --ckpt ckpt/base_best.pt --out preds_base
이후: python eval_real.py --pred preds_base --name base --masks real_masks_blind
"""
import argparse, csv
from pathlib import Path

import cv2
import numpy as np
import torch

from train_change import ChangeNet, infer_fg, read_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default="real_pairs")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=1024, help="긴 변 해상도(학습 데이터와 같게)")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChangeNet(a.backbone, pretrained=not a.no_pretrained)
    sd = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.to(dev).eval()
    out, pairs = Path(a.out), Path(a.pairs)
    out.mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]

    def fit(im):
        s = a.size / max(im.shape[:2])
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im

    for r in rows:
        tag = f"{r['space']}_{r['scene']}"
        before = read_rgb(pairs / r["before"])
        for suffix, key in (("A", "after"), ("B", "same")):
            other = read_rgb(pairs / r[key])
            b = cv2.resize(fit(before), (fit(other).shape[1], fit(other).shape[0]))
            prob = infer_fg(model, b, fit(other), dev)
            m = (prob > a.thr).astype(np.uint8) * 255
            m = cv2.resize(m, (other.shape[1], other.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / f"{tag}_{suffix}.png"), m)
        print(f"{tag:16s} 완료", flush=True)
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
