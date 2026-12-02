#!/usr/bin/env python3
"""실제 변화 쌍 사진을 장면 폴더 단위로 정리한다.

입력 구조:  real_in/<공간>/<면>_<번호>/  안에 사진 2~3장 (+ 선택: memo.txt)
              예) real_in/r06/floor_01/IMG_100.jpg, IMG_101.jpg, IMG_102.jpg
촬영 순서 규칙(촬영 시각 순):
    사진 3장 -> before, after(변화 있음), same(변화 없음)
    사진 2장 -> before, same            (변화를 만들지 않은 장면)
출력:        real_pairs/r06_floor_01_before.jpg, ..._after.jpg, ..._same.jpg
             real_pairs/pairs.csv   (메모·순서 확인용)

- 촬영 시각은 EXIF 우선, 없으면 파일 수정 시각을 쓴다.
- EXIF(GPS 등)는 제거하고 JPG로 저장한다. 원본은 건드리지 않는다.
- 어떤 사진이 before/after/same 으로 배정됐는지 출력하니 반드시 눈으로 확인할 것.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

SURFACES = {"wall", "floor", "door", "window", "sink", "bath", "furniture"}
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def shot_time(p: Path) -> float:
    try:
        ex = Image.open(p).getexif()
        dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)   # DateTimeOriginal / DateTime
        if dt:
            return datetime.strptime(str(dt).strip(), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    return p.stat().st_mtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="real_in")
    ap.add_argument("--dst", default="real_pairs")
    ap.add_argument("--add-before-to-incoming", default="",
                    help="지정하면 before 사진을 incoming/<공간>/<면>/ 에도 복사(합성용 before로 재사용)")
    ap.add_argument("--order", choices=["time", "name"], default="time",
                    help="time: 촬영 시각순(기본), name: 파일명 순(카톡 전송본은 이쪽 권장, 1_/2_/3_ 접두어 사용)")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], []
    for space_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for scene_dir in sorted(p for p in space_dir.iterdir() if p.is_dir()):
            surface = scene_dir.name.split("_")[0]
            if surface not in SURFACES:
                skipped.append((str(scene_dir), f"알 수 없는 면 이름 '{surface}'"))
                continue
            files = sorted((f for f in scene_dir.iterdir() if f.suffix.lower() in EXTS),
                           key=(lambda f: f.name.lower()) if args.order == "name"
                           else (lambda f: (shot_time(f), f.name)))
            if len(files) not in (2, 3):
                skipped.append((str(scene_dir), f"사진 {len(files)}장 (2장 또는 3장이어야 함)"))
                continue
            roles = ["before", "after", "same"] if len(files) == 3 else ["before", "same"]
            memo_p = scene_dir / "memo.txt"
            memo = memo_p.read_text(encoding="utf-8-sig").strip().splitlines()[0] \
                if memo_p.exists() and memo_p.read_text(encoding="utf-8-sig").strip() else ""
            tag = f"{space_dir.name}_{scene_dir.name}"
            out_names = {}
            for role, f in zip(roles, files):
                im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                out = dst / f"{tag}_{role}.jpg"
                im.save(out, "JPEG", quality=95)            # EXIF 제거
                out_names[role] = out.name
                if role == "before" and args.add_before_to_incoming:
                    tgt = Path(args.add_before_to_incoming) / space_dir.name / surface
                    tgt.mkdir(parents=True, exist_ok=True)
                    im.save(tgt / f"{tag}_real.jpg", "JPEG", quality=95)
            print(f"{tag:22s} " + " | ".join(f"{r}={f.name}" for r, f in zip(roles, files)))
            rows.append({"space": space_dir.name, "scene": scene_dir.name, "surface": surface,
                         "has_change": int(len(files) == 3), "memo": memo,
                         "before": out_names["before"], "after": out_names.get("after", ""),
                         "same": out_names["same"]})

    with open(dst / "pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["space", "scene", "surface", "has_change", "memo",
                                          "before", "after", "same"])
        w.writeheader()
        w.writerows(rows)
    n_chg = sum(r["has_change"] for r in rows)
    print(f"\n장면 {len(rows)}개 | 변화 쌍 {n_chg} | 정상 쌍(same) {len(rows)} -> {dst}/pairs.csv")
    for s, why in skipped:
        print(f"[건너뜀] {s}: {why}")


if __name__ == "__main__":
    main()
