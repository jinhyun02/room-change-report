#!/usr/bin/env python3
"""real_masks/ 의 마스크를 물체 주변 확대 + 윤곽선으로 보여 주는 확인용 이미지를 만든다.
python check_masks.py   ->  mask_check_01.jpg, ... (한 장에 6개 장면)
각 칸: 왼쪽 = 확대한 after 원본, 오른쪽 = 마스크 윤곽선(노랑) + 반투명 빨강
터미널에는 장면별 마스크 면적 비율과 덩어리 수를 출력한다(비정상 값은 !! 표시).
"""
import argparse, csv
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="real_pairs")
ap.add_argument("--masks", default="real_masks")
ap.add_argument("--per", type=int, default=6)
a = ap.parse_args()
pairs, masks = Path(a.pairs), Path(a.masks)
rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]
tiles = []
for r in rows:
    tag = f"{r['space']}_{r['scene']}"
    mp = masks / f"{tag}.png"
    if not mp.exists():
        print(f"{tag:16s} 마스크 없음 (아직 저장 안 됨)")
        continue
    m = cv2.imread(str(mp), 0)
    if "밝기" in r["memo"]:
        print(f"{tag:16s} 밝기 장면: 빈 마스크 {'OK' if m.max() == 0 else '!! 비어 있지 않음'}")
        continue
    img = cv2.imdecode(np.fromfile(str(pairs / r["after"]), np.uint8), cv2.IMREAD_COLOR)
    n, _, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    ratio = (m > 0).mean()
    flag = "" if (n == 2 and 0.0001 < ratio < 0.05) else "  !! 확인 필요"
    print(f"{tag:16s} 면적 {ratio * 100:.3f}%  덩어리 {n - 1}개{flag}")
    if m.max() == 0:
        continue
    ys, xs = np.where(m > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = int(max(x1 - x0, y1 - y0, 60) * 1.6)
    X0, Y0 = max(0, cx - half), max(0, cy - half)
    X1, Y1 = min(img.shape[1], cx + half), min(img.shape[0], cy + half)
    crop, mc = img[Y0:Y1, X0:X1].copy(), m[Y0:Y1, X0:X1]
    s = 420 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    mc = cv2.resize(mc, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    ov = crop.copy()
    ov[mc > 0] = (0.65 * ov[mc > 0] + 0.35 * np.array([0, 0, 255])).astype(np.uint8)
    cs, _ = cv2.findContours((mc > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cs, -1, (0, 255, 255), 1)
    pair = np.zeros((440, 860, 3), np.uint8)
    pair[20:20 + crop.shape[0], :crop.shape[1]] = crop
    pair[20:20 + ov.shape[0], 430:430 + ov.shape[1]] = ov
    cv2.putText(pair, f"{tag} [{r['memo']}]", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(pair)
for i in range(0, len(tiles), a.per):
    chunk = tiles[i:i + a.per]
    while len(chunk) % 2:
        chunk.append(np.zeros_like(tiles[0]))
    rows2 = [np.concatenate(chunk[j:j + 2], 1) for j in range(0, len(chunk), 2)]
    p = f"mask_check_{i // a.per + 1:02d}.jpg"
    cv2.imwrite(p, np.concatenate(rows2, 0)); print("->", p)
