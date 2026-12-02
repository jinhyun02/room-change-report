#!/usr/bin/env python3
"""폴더 구조대로 사진을 정리해 raw/ 로 복사한다.

입력 구조:   incoming/<공간>/<면>/*.jpg
              예) incoming/r01/wall/IMG_001.jpg
                  incoming/r01/bath/IMG_020.jpg
출력:        raw/r01_wall_01.jpg, raw/r01_wall_02.jpg ...

- EXIF 회전을 적용하고 EXIF(GPS 위치 등)를 제거한 뒤 JPG로 저장한다. (공개 업로드 대비)
- 원본은 건드리지 않는다(복사만 함).
- HEIC는 pillow-heif 가 설치돼 있으면 변환한다. (uv pip install pillow-heif)
"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

SURFACES = {"wall", "floor", "door", "window", "sink", "bath", "furniture"}
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="incoming")
    ap.add_argument("--dst", default="raw")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    n_ok, bad = 0, []
    for space_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for surf_dir in sorted(p for p in space_dir.iterdir() if p.is_dir()):
            if surf_dir.name not in SURFACES:
                print(f"[건너뜀] 알 수 없는 면 이름: {surf_dir} (허용: {sorted(SURFACES)})")
                continue
            files = sorted(f for f in surf_dir.iterdir() if f.suffix.lower() in EXTS)
            for i, f in enumerate(files, 1):
                out = dst / f"{space_dir.name}_{surf_dir.name}_{i:02d}.jpg"
                try:
                    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                    im.save(out, "JPEG", quality=95)   # exif 인자를 주지 않으면 메타데이터 제거
                    n_ok += 1
                except Exception as e:
                    bad.append((f, str(e)))
            print(f"{space_dir.name}/{surf_dir.name}: {len(files)}장")
    print(f"\n완료: {n_ok}장 -> {dst}")
    for f, e in bad:
        print(f"[실패] {f}: {e}")


if __name__ == "__main__":
    main()
