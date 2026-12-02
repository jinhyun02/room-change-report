#!/usr/bin/env python3
"""SAM 3 텍스트 프롬프트 점검 + 사전 마스크(pre-label) 생성.

real_pairs/pairs.csv 의 변화 장면(밝기 장면 제외)의 after 사진에 대해
메모에 따라 텍스트 프롬프트(나뭇가지->stick/twig, 휴지->tissue paper)로 분할한다.
출력: sam3_pred/<space>_<scene>.png  (예측 마스크, after와 같은 크기)
      sam3_check/<space>_<scene>.jpg (after 위에 예측 마스크를 얹은 확인 이미지)
라벨링 도구는 `python label_real.py --pre sam3_pred` 로 이 예측을 초기값으로 불러온다.
"""
import argparse, csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

PROMPTS = {"나뭇가지": ["stick", "twig"], "젖은휴지": ["tissue paper", "wet tissue"], "뭉친휴지": ["crumpled tissue", "tissue paper"]}


def prompts_for(memo):
    for k, v in PROMPTS.items():
        if k in memo:
            return v
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="real_pairs")
    ap.add_argument("--pred", default="sam3_pred")
    ap.add_argument("--check", default="sam3_check")
    ap.add_argument("--thr", type=float, default=0.4)
    a = ap.parse_args()
    pairs, pred, check = Path(a.pairs), Path(a.pred), Path(a.check)
    pred.mkdir(exist_ok=True); check.mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")

    rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]
    for r in rows:
        tag = f"{r['space']}_{r['scene']}"
        ps = prompts_for(r["memo"])
        if not ps:
            continue
        img = Image.open(pairs / r["after"]).convert("RGB")
        w, h = img.size
        best = (0.0, None, None)
        for p in ps:
            inputs = proc(images=img, text=p, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**inputs)
            res = proc.post_process_instance_segmentation(
                out, threshold=a.thr, mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist())[0]
            scores = [float(s) for s in res["scores"]]
            print(f"{tag:16s} '{p}': 후보 {len(scores)}개 점수 {[round(s, 2) for s in scores[:4]]}")
            if scores and max(scores) > best[0]:
                k = int(np.argmax(scores))
                m = np.asarray(res["masks"][k].cpu() if hasattr(res["masks"][k], "cpu") else res["masks"][k])
                best = (max(scores), p, (m > 0).astype(np.uint8) * 255)
        m = best[2] if best[2] is not None else np.zeros((h, w), np.uint8)
        cv2.imwrite(str(pred / f"{tag}.png"), m)
        ov = np.array(img)[..., ::-1].copy()
        ov[m > 0] = (0.4 * ov[m > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        s = 900 / max(h, w)
        cv2.imwrite(str(check / f"{tag}.jpg"), cv2.resize(ov, (int(w * s), int(h * s))))
        print(f"  -> 채택: {best[1]} (점수 {best[0]:.2f})")


if __name__ == "__main__":
    main()
