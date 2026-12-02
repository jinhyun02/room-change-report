#!/usr/bin/env python3
"""SegFormer(ADE20K)로 사진마다 '훼손을 그려도 되는 면 영역' 마스크를 만든다.

입력 : raw/ (파일명 r01_wall_01.jpg 형식)
출력 : regions/<파일명>.png (255 = 허용 영역), regions_preview.jpg (확인용)

사용: python surface_regions.py --src raw --out regions
이후: python synth_damage.py --src raw --out synth --regions regions ...

모델: nvidia/segformer-b2-finetuned-ade-512-512 (HF, 접근 승인 불필요)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"

# 면 이름 -> 허용할 ADE20K 라벨 이름들
SURFACE_LABELS = {
    "wall": ["wall"],
    "floor": ["floor"],
    "door": ["door"],
    "window": ["windowpane", "wall"],
    "sink": ["sink", "countertop", "counter", "bathtub"],   # 흰 도기 세면대를 욕조로 분류하는 경우가 많음
    "bath": ["wall", "bathtub"],
    "furniture": ["cabinet", "wardrobe", "chest of drawers", "desk", "table", "shelf"],
}


# 영역이 너무 작을 때 대체로 쓸 수 있는 '표면' 라벨 (사람, 하늘, 식물 등은 제외)
PLAUSIBLE = {"wall", "floor", "door", "screen door", "cabinet", "wardrobe", "chest of drawers",
             "desk", "table", "shelf", "bathtub", "sink", "countertop", "counter", "windowpane"}


def label_ids(id2label, wanted):
    """ADE 라벨 이름('floor, flooring' 같은 형태 포함)과 매칭되는 id 목록."""
    ids = []
    for i, name in id2label.items():
        parts = [x.strip().lower() for x in str(name).split(",")]
        if any(p in wanted for p in parts):
            ids.append(int(i))
    return ids


def parse_surface(stem):
    p = stem.split("_")
    return p[1] if len(p) > 2 else "wall"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="raw")
    ap.add_argument("--out", default="regions")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--erode", type=int, default=9, help="경계에서 안쪽으로 줄일 픽셀 수")
    ap.add_argument("--min-ratio", type=float, default=0.03,
                    help="영역이 화면의 이 비율 미만이면 경고하고 전체 화면으로 대체")
    ap.add_argument("--weak-ratio", type=float, default=0.25,
                    help="영역이 이 비율 미만이면 가장 큰 표면 라벨 영역을 합쳐 보강")
    ap.add_argument("--full-frame", default="",
                    help="쉼표로 구분한 파일명 일부. 해당 사진은 SegFormer 결과 대신 화면 전체(가장자리 4%% 제외)를 영역으로 사용")
    ap.add_argument("--preview", type=int, default=12)
    ap.add_argument("--preview-filter", default="",
                    help="쉼표로 구분한 파일명 일부. 해당 사진은 순서와 관계없이 미리보기에 포함")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = SegformerImageProcessor.from_pretrained(MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).to(dev).eval()
    id2label = model.config.id2label

    ids_for = {}
    for surf, names in SURFACE_LABELS.items():
        ids_for[surf] = label_ids(id2label, set(names))
        got = sorted(str(id2label[i]) for i in ids_for[surf])
        print(f"{surf:10s} -> {got}")
        if not ids_for[surf]:
            print(f"  [경고] '{surf}' 에 해당하는 라벨을 못 찾음. id2label 이름을 확인하세요.")

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows, fallback = [], []
    for k, p in enumerate(files):
        im = Image.open(p).convert("RGB")
        im.thumbnail((args.max_side, args.max_side))      # 메모리 절약 + synth 와 같은 비율
        inputs = proc(images=im, return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = model(**inputs).logits
            logits = torch.nn.functional.interpolate(
                logits, size=(im.height, im.width), mode="bilinear", align_corners=False)
            seg = logits.argmax(1)[0].cpu().numpy()

        surf = parse_surface(p.stem)
        m = np.isin(seg, ids_for.get(surf, [])).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if args.erode > 0:
            m = cv2.erode(m, np.ones((args.erode, args.erode), np.uint8))
        ratio = float(m.mean())
        if ratio < args.weak_ratio:
            # 진단 + 보강: 모델이 가장 많이 예측한 라벨 상위 3개
            vals, cnts = np.unique(seg, return_counts=True)
            order = np.argsort(-cnts)[:3]
            names = [str(id2label[int(vals[j])]).split(",")[0].strip().lower() for j in order]
            top = ", ".join(f"{names[i]} {cnts[j] / seg.size:.0%}" for i, j in enumerate(order))
            used = None
            for i, j in enumerate(order):     # 화면의 30% 이상을 차지하는 그럴듯한 표면 라벨
                frac = cnts[j] / seg.size
                if frac >= 0.30 and names[i] in PLAUSIBLE:
                    m2 = (seg == vals[j]).astype(np.uint8)
                    m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                    if args.erode > 0:
                        m2 = cv2.erode(m2, np.ones((args.erode, args.erode), np.uint8))
                    if m2.mean() >= args.min_ratio:
                        if ratio < args.min_ratio:
                            m, used = m2, f"대체: {names[i]} 영역 {m2.mean():.0%}"
                        else:
                            m = np.maximum(m, m2)
                            used = f"보강: {names[i]} 영역 합쳐서 {m.mean():.0%}"
                        break
            if used is None and ratio < args.min_ratio:
                m = np.ones_like(m)
                used = "전체 화면(대체 라벨 없음)"
            if used is not None:
                fallback.append((p.name, ratio, top, used))
            ratio = float(m.mean())
        if any(f and f in p.stem for f in args.full_frame.split(",")):
            m = np.zeros_like(m)
            my, mx = int(m.shape[0] * 0.04), int(m.shape[1] * 0.04)
            m[my:m.shape[0] - my, mx:m.shape[1] - mx] = 1
            ratio = float(m.mean())
            fallback = [f for f in fallback if f[0] != p.name]
        cv2.imwrite(str(out / f"{p.stem}.png"), m * 255)

        if k < args.preview or any(f and f in p.stem for f in args.preview_filter.split(",")):
            a = np.array(im)[..., ::-1].copy()
            ov = a.copy()
            ov[m > 0] = (0.55 * ov[m > 0] + 0.45 * np.array([0, 200, 0])).astype(np.uint8)
            row = np.concatenate([cv2.resize(a, (360, 270)), cv2.resize(ov, (360, 270))], 1)
            cv2.putText(row, f"{p.stem} {ratio:.0%}", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            rows.append(row)
        print(f"{p.name}: 영역 {ratio:.0%}")

    if rows:
        cv2.imwrite("regions_preview.jpg", np.concatenate(rows, 0))
        print("미리보기: regions_preview.jpg")
    if fallback:
        print("\n[주의] 지정 라벨 영역이 작아 대체·보강한 사진(preview로 확인 필요):")
        for n, r, top, used in fallback:
            print(f"  {n} ({r:.1%}) 예측: {top}  ->  {used}")


if __name__ == "__main__":
    main()
