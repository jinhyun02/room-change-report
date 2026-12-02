#!/usr/bin/env python3
"""real_pairs/ 의 before|after|same 을 한 줄씩 이어 붙인 확인용 시트를 만든다.
python contact_sheet.py [--only r06_door_01,r06_wall_02] [--per-sheet 6]
출력: real_pairs_check/sheet_01.jpg ...
"""
import argparse, csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="real_pairs")
ap.add_argument("--out", default="real_pairs_check")
ap.add_argument("--only", default="")
ap.add_argument("--per-sheet", type=int, default=6)
ap.add_argument("--w", type=int, default=420)
a = ap.parse_args()
d, out = Path(a.dir), Path(a.out); out.mkdir(exist_ok=True)
rows = list(csv.DictReader(open(d / "pairs.csv", encoding="utf-8-sig")))
if a.only:
    keep = set(a.only.split(","))
    rows = [r for r in rows if f"{r['space']}_{r['scene']}" in keep]
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
except Exception:
    font = ImageFont.load_default()
W, H, G = a.w, int(a.w * 0.75), 6
for si in range(0, len(rows), a.per_sheet):
    chunk = rows[si:si + a.per_sheet]
    sheet = Image.new("RGB", (3 * W + 4 * G, len(chunk) * (H + 34) + G), (30, 30, 30))
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(chunk):
        y = G + i * (H + 34)
        tag = f"{r['space']}_{r['scene']}  [{r['memo']}]"
        dr.text((G, y), tag, fill=(255, 220, 80), font=font)
        for j, role in enumerate(["before", "after", "same"]):
            x = G + j * (W + G)
            if r[role]:
                im = Image.open(d / r[role]).convert("RGB"); im.thumbnail((W, H))
                sheet.paste(im, (x, y + 30))
                dr.text((x + 6, y + 32), role, fill=(255, 255, 255), font=font)
    p = out / f"sheet_{si // a.per_sheet + 1:02d}.jpg"
    sheet.save(p, quality=85); print(p)
