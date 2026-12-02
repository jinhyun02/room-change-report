#!/usr/bin/env python3
"""공개용 데이터 처리 (GPU 사용 안 함, 원본 수정 안 함). 처리본은 publish/ 에만 쓴다.

단계
  1) python privacy_prep.py inventory     공간별 이미지 수 -> publish_review/inventory.md
  2) python privacy_prep.py sheets        공간별 컨택트 시트 -> publish_review/sheet_<space>_<n>.jpg
  3) python privacy_prep.py grid raw/r06_door_01.jpg [...]
                                          좌표 격자(0~1, 0.05 간격)를 얹은 큰 이미지 -> publish_review/grid/
     -> 가릴 영역을 blur_boxes.json 에 적는다 (아래 형식), 공개 공간은 publish_config.json 에서 고른다.
  4) python privacy_prep.py check         blur_boxes.json 의 사각형을 원본 위에 그려 확인 -> publish_review/boxes/
  5) python privacy_prep.py build         publish/ 생성 (이미 있으면 publish_<시각>/), 끝에 EXIF 검사
     -> publish_review/blurred_<시각>.jpg 에 가린 결과 미리보기

blur_boxes.json 형식 (좌표는 이미지 폭·높이 대비 비율 0~1, [x0, y0, x1, y1]):
{
  "boxes": {
    "raw/r06_door_01.jpg": [[0.40, 0.10, 0.60, 0.20]],
    "real_pairs/r06_door_01_before.jpg": [{"box": [0.4, 0.1, 0.6, 0.2], "mode": "fill"}]
  },
  "exclude": ["raw/r05_wall_02.jpg"]
}
- mode: "blur"(기본, 강한 블러+모자이크) 또는 "fill"(회색으로 채움).
- raw/ 의 사각형은 그 사진에서 만든 synth/before·synth/after·report_data/overlay 에도 derived_margin 만큼
  넓혀서 적용된다(after의 시점 변형 대비, before·after가 같은 범위를 가려 가짜 변화가 생기지 않게). real_pairs/ 는 사진마다 따로 지정한다(같은 장면이라도 다른 사진).
- exclude 에 넣은 raw 사진은 파생 합성 쌍·리포트 데이터까지 함께 빠진다. real_pairs 사진을 빼면 그 장면 전체가 빠진다.
"""
import argparse, csv, json, os, re, shutil, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(2)
ROOT = Path(__file__).resolve().parent
REVIEW = ROOT / "publish_review"
SPACES = [f"r0{i}" for i in range(1, 8)]
SPACE_NOTE = {"r06": "val (실제 평가 쌍 포함)", "r07": "test (실제 평가 쌍 포함)"}   # 분할 정보만. 공간 종류는 코드에 적지 않는다
DEFAULT_CONFIG = {
    "_설명": "include_spaces에 있는 공간만 공개한다. 나머지는 비공개. 최종 결정은 사용자.",
    "include_spaces": ["r05", "r06", "r07"],
    "raw_max_side": 2048,
    "_raw_max_side": "raw/·real_pairs/ 원본 사진을 이 긴 변으로 줄여 공개(학습은 1024 사용). null이면 원본 해상도.",
    "derived_margin": 0.07,
    "_derived_margin": "synth/after·overlay에 적용할 사각형 확장 비율(합성 시점 변형 최대 6%).",
    "jpeg_quality": 92,
}
SPLIT = {"r01": "train", "r02": "train", "r03": "train", "r04": "train", "r05": "train", "r06": "val", "r07": "test"}


def space_of(name):
    return Path(name).name[:3]


def src_of_synth(sid):
    """r01_door_01_v00 -> r01_door_01"""
    return re.sub(r"_v\d+$", "", sid)


def imread(p):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)          # 파이프라인과 같은 방향(EXIF 회전 적용)
    if im is None:
        raise FileNotFoundError(p)
    return im


def jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def fresh_path(p):
    p = Path(p)
    if not p.exists():
        return p
    return p.with_name(f"{p.stem}_{time.strftime('%m%d_%H%M%S')}{p.suffix}")


def inventory_rows():
    raw = sorted(p.name for p in (ROOT / "raw").glob("*.jpg"))
    rp = sorted(p.name for p in (ROOT / "real_pairs").glob("*.jpg"))
    man = jsonl(ROOT / "synth/manifest.jsonl")
    rd = {sp: jsonl(ROOT / f"report_data/{sp}.jsonl") for sp in ("train", "val", "test")}
    rows = []
    for s in SPACES:
        rows.append({"space": s, "note": SPACE_NOTE.get(s, ""), "split": SPLIT[s],
                     "raw": sum(space_of(n) == s for n in raw),
                     "real_pairs": sum(space_of(n) == s for n in rp),
                     "synth_pairs": sum(r["space"] == s for r in man),
                     "report_data": sum(r["space"] == s for v in rd.values() for r in v)})
    return rows


def cmd_inventory(a):
    REVIEW.mkdir(exist_ok=True)
    cfg = load_config(create=True)
    inc = set(cfg["include_spaces"])
    rows = inventory_rows()
    md = ["# 공개 범위 검토용 목록", "", f"작성 {time.strftime('%Y-%m-%d %H:%M')}. 기본값: r01~r04 비공개, r05~r07 공개. "
          "바꾸려면 `publish_config.json`의 `include_spaces`를 수정.", "",
          "| 공간 | 비고 | 분할 | 원본 사진(raw) | 실제 평가 사진(real_pairs) | 합성 쌍(synth) | 리포트 데이터 | 기본 공개 |",
          "|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for r in rows:
        on = r["space"] in inc
        md.append(f"| {r['space']} | {r['note']} | {r['split']} | {r['raw']} | {r['real_pairs']} | {r['synth_pairs']} | {r['report_data']} | {'포함' if on else '제외'} |")
        for k in ("raw", "real_pairs", "synth_pairs", "report_data"):
            tot[k] += r[k]; tot[k + "_on"] += r[k] if on else 0
    md.append(f"| 합계 | | | {tot['raw']} | {tot['real_pairs']} | {tot['synth_pairs']} | {tot['report_data']} | |")
    md.append(f"| 공개분 | | | {tot['raw_on']} | {tot['real_pairs_on']} | {tot['synth_pairs_on']} | {tot['report_data_on']} | |")
    md += ["", "참고: r01~r05가 학습 분할이므로 r01~r04를 빼면 공개 학습 데이터는 r05뿐이다. "
           "공개본만으로는 학습을 그대로 재현할 수 없다는 점을 데이터 카드에 적어야 한다.",
           "공개 대상 폴더: raw/, synth/(before·after·mask·manifest), real_pairs/(+pairs.csv), real_masks_blind/, report_data/(jsonl+overlay). "
           "incoming/·real_in/(가져오기 전 사본)과 synth_noneg/·synth_nowarp/·synth_old_1128/(어블레이션, 스크립트로 재생성 가능)은 공개하지 않는다."]
    out = fresh_path(REVIEW / "inventory.md")
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print("->", out)


def label(img, text, scale=0.55):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def thumb(p, side):
    im = imread(p)
    s = side / max(im.shape[:2])
    return cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)


def grid_sheet(items, side, cols):
    cell_w, cell_h = side, side + 24
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 40, np.uint8)
    for i, (name, im) in enumerate(items):
        r, c = divmod(i, cols)
        tile = np.full((cell_h, cell_w, 3), 40, np.uint8)
        tile[24:24 + im.shape[0], (cell_w - im.shape[1]) // 2:(cell_w - im.shape[1]) // 2 + im.shape[1]] = im
        label(tile, f"{i+1}. {name}", 0.42)
        sheet[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = tile
    return sheet


def cmd_sheets(a):
    REVIEW.mkdir(exist_ok=True)
    spaces = a.spaces.split(",") if a.spaces else SPACES
    for s in spaces:
        files = [f"raw/{p.name}" for p in sorted((ROOT / "raw").glob(f"{s}_*.jpg"))]
        files += [f"real_pairs/{p.name}" for p in sorted((ROOT / "real_pairs").glob(f"{s}_*.jpg"))]
        for k in range(0, len(files), a.per_sheet):
            chunk = files[k:k + a.per_sheet]
            items = [(f, thumb(ROOT / f, a.side)) for f in chunk]
            sheet = grid_sheet(items, a.side, a.cols)
            out = fresh_path(REVIEW / f"sheet_{s}_{k // a.per_sheet + 1:02d}.jpg")
            cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"{out}  ({len(chunk)}장)")
    print("확대해서 볼 사진은: python privacy_prep.py grid <경로> ...")


def cmd_grid(a):
    d = REVIEW / "grid"; d.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        im = thumb(ROOT / f, a.side)
        h, w = im.shape[:2]
        for i in range(1, 20):
            t = i / 20
            col = (0, 255, 255) if i % 2 == 0 else (0, 160, 160)
            th = 2 if i % 2 == 0 else 1
            cv2.line(im, (int(t * w), 0), (int(t * w), h), col, th)
            cv2.line(im, (0, int(t * h)), (w, int(t * h)), col, th)
            if i % 2 == 0:
                for (x, y) in ((int(t * w) + 3, 18), (3, int(t * h) - 4)):
                    cv2.putText(im, f"{t:.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(im, f"{t:.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        out = fresh_path(d / (f.replace("/", "__")))
        cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out)


# --------------------------------------------------------------------------- 설정
def load_config(create=False, path=None):
    p = Path(path) if path else ROOT / "publish_config.json"
    if not p.exists():
        if not create:
            raise SystemExit("publish_config.json 없음 — 먼저 inventory 실행")
        p.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("기본 설정 작성:", p)
    cfg = {**DEFAULT_CONFIG, **json.loads(p.read_text(encoding="utf-8"))}
    bad = [s for s in cfg["include_spaces"] if s not in SPACES]
    if bad:
        raise SystemExit(f"include_spaces에 알 수 없는 공간: {bad}")
    return cfg


def load_boxes(path=None):
    p = Path(path) if path else ROOT / "blur_boxes.json"
    if not p.exists():
        p.write_text(json.dumps({"_설명": "privacy_prep.py 맨 위 설명 참고. 좌표는 비율 [x0,y0,x1,y1].",
                                 "boxes": {}, "exclude": []}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("빈 blur_boxes.json 작성:", p)
    d = json.loads(p.read_text(encoding="utf-8"))
    boxes = {}
    for k, lst in d.get("boxes", {}).items():
        if not (ROOT / k).exists():
            raise SystemExit(f"blur_boxes.json: 파일 없음 {k} (raw/... 또는 real_pairs/... 형식)")
        out = []
        for b in lst:
            b = b if isinstance(b, dict) else {"box": b}
            x0, y0, x1, y1 = map(float, b["box"])
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise SystemExit(f"blur_boxes.json: {k} 좌표가 0~1 범위의 [x0,y0,x1,y1]가 아님: {b['box']}")
            out.append({"box": [x0, y0, x1, y1], "mode": b.get("mode", "blur")})
        boxes[k] = out
    excl = set(d.get("exclude", []))
    for k in excl:
        if not (ROOT / k).exists():
            raise SystemExit(f"blur_boxes.json exclude: 파일 없음 {k}")
    return boxes, excl


def apply_boxes(img, boxes, margin=0.0):
    h, w = img.shape[:2]
    out = img.copy()
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        x0, y0, x1, y1 = max(0, x0 - margin), max(0, y0 - margin), min(1, x1 + margin), min(1, y1 + margin)
        X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(np.ceil(x1 * w)), int(np.ceil(y1 * h))
        roi = out[Y0:Y1, X0:X1]
        if roi.size == 0:
            continue
        if b["mode"] == "fill":
            roi[:] = 128
        else:
            rh, rw = roi.shape[:2]
            cell = max(2, max(rh, rw) // 8)                     # 해상도와 무관하게 긴 변 약 8칸 모자이크
            small = cv2.resize(roi, (max(1, rw // cell), max(1, rh // cell)), interpolation=cv2.INTER_AREA)
            k = max(3, (min(rh, rw) // 3) | 1)
            roi[:] = cv2.GaussianBlur(cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST), (k, k), 0)
    return out


def cmd_check(a):
    boxes, excl = load_boxes(a.boxes)
    d = REVIEW / "boxes"; d.mkdir(parents=True, exist_ok=True)
    if not boxes and not excl:
        print("blur_boxes.json이 비어 있음"); return
    for k, lst in boxes.items():
        im = thumb(ROOT / k, 1200)
        h, w = im.shape[:2]
        for b in lst:
            x0, y0, x1, y1 = b["box"]
            cv2.rectangle(im, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 0, 255), 3)
        side = apply_boxes(thumb(ROOT / k, 1200), lst)
        out = fresh_path(d / k.replace("/", "__"))
        cv2.imwrite(str(out), np.hstack([im, side]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out)
    print("제외:", sorted(excl) or "없음")


# --------------------------------------------------------------------------- 공개본 생성
def save_jpg(img, dst, q):
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(dst, "JPEG", quality=q, optimize=True)   # exif 인자 없음 = 메타데이터 없음


def save_png(img, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(dst, "PNG")


def fit(img, side):
    if not side:
        return img
    s = side / max(img.shape[:2])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def cmd_build(a):
    cfg = load_config(path=a.config)
    boxes, excl = load_boxes(a.boxes)
    inc = set(cfg["include_spaces"])
    out = Path(a.out) if a.out else ROOT / "publish"
    if out.exists():
        out = ROOT / f"publish_{time.strftime('%m%d_%H%M%S')}"
        print("publish/ 가 이미 있어 새 폴더에 씀:", out)
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)                     # 이 스크립트가 만든 미완성 폴더만 지운다
    q = cfg["jpeg_quality"]; mg = cfg["derived_margin"]
    log = defaultdict(int)
    previews = []

    # 1) raw
    excl_raw_src = {Path(k).stem for k in excl if k.startswith("raw/")}
    for p in sorted((ROOT / "raw").glob("*.jpg")):
        key = f"raw/{p.name}"
        if space_of(p.name) not in inc or key in excl:
            log["raw_skip"] += 1; continue
        img = imread(p)
        if key in boxes:
            img = apply_boxes(img, boxes[key]); log["raw_blurred"] += 1
            previews.append((key, fit(img, 360)))
        save_jpg(fit(img, cfg["raw_max_side"]), tmp / "raw" / p.name, q); log["raw"] += 1

    # 2) synth (before는 raw와 같은 좌표, after는 margin 확장)
    man = jsonl(ROOT / "synth/manifest.jsonl")
    kept_ids = set()
    with_box = {Path(k).stem: v for k, v in boxes.items() if k.startswith("raw/")}
    (tmp / "synth").mkdir(parents=True, exist_ok=True)
    done_before = set()
    with open(tmp / "synth/manifest.jsonl", "w", encoding="utf-8") as f:
        for r in man:
            src = src_of_synth(r["id"])
            if r["space"] not in inc or src in excl_raw_src:
                continue
            bx = with_box.get(src, [])
            if r["before"] not in done_before:
                img = imread(ROOT / "synth" / r["before"])
                save_jpg(apply_boxes(img, bx, mg) if bx else img, tmp / "synth" / r["before"], q); done_before.add(r["before"])
                log["synth_before"] += 1
            img = imread(ROOT / "synth" / r["after"])
            save_jpg(apply_boxes(img, bx, mg) if bx else img, tmp / "synth" / r["after"], q); log["synth_after"] += 1
            if bx:
                log["synth_after_blurred"] += 1
            m = cv2.imread(str(ROOT / "synth" / r["mask"]), cv2.IMREAD_UNCHANGED)
            save_png(m, tmp / "synth" / r["mask"]); log["synth_mask"] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); kept_ids.add(r["id"])

    # 3) report_data (overlay = synth after 기반)
    (tmp / "report_data/overlay").mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        with open(tmp / f"report_data/{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in jsonl(ROOT / f"report_data/{sp}.jsonl"):
                if r["src_id"] not in kept_ids:
                    continue
                bx = with_box.get(src_of_synth(r["src_id"]), [])
                img = imread(ROOT / "report_data" / r["image"])
                save_jpg(apply_boxes(img, bx, mg) if bx else img, tmp / "report_data" / r["image"], q)
                log["report_overlay"] += 1; log["report_overlay_blurred"] += bool(bx)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4) real_pairs + real_masks_blind (장면 단위로 포함/제외)
    rows = list(csv.DictReader(open(ROOT / "real_pairs/pairs.csv", encoding="utf-8-sig")))
    kept = []
    for r in rows:
        files = [r[k] for k in ("before", "after", "same") if r.get(k)]
        if r["space"] not in inc or any(f"real_pairs/{x}" in excl for x in files):
            log["real_scene_skip"] += 1; continue
        for x in files:
            img = imread(ROOT / "real_pairs" / x)
            key = f"real_pairs/{x}"
            if key in boxes:
                img = apply_boxes(img, boxes[key]); log["real_blurred"] += 1
                previews.append((key, fit(img, 360)))
            save_jpg(fit(img, cfg["raw_max_side"]), tmp / "real_pairs" / x, q); log["real_img"] += 1
        mp = ROOT / "real_masks_blind" / f"{r['space']}_{r['scene']}.png"
        if mp.exists():
            m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)          # after 사진과 같은 원본 해상도
            h, w = fit(m, cfg["raw_max_side"]).shape[:2]            # 사진과 같은 비율로 축소
            if (h, w) != m.shape[:2]:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            save_png(m, tmp / "real_masks_blind" / mp.name); log["real_mask"] += 1
        kept.append(r)
    with open(tmp / "real_pairs/pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(kept)

    # 5) EXIF/메타데이터 검사
    bad = []
    n_img = 0
    for p in tmp.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            n_img += 1
            im = Image.open(p)
            if len(im.getexif()) or im.info.get("exif") or any(k in im.info for k in ("XML:com.adobe.xmp", "icc_profile", "comment")):
                bad.append(str(p))
    stray = sorted({space_of(p.name) for p in tmp.rglob("r0*")} - inc)
    os.replace(tmp, out)
    rep = {"out": str(out), "include_spaces": sorted(inc), "config": cfg, "n_boxes_images": len(boxes),
           "exclude": sorted(excl), "counts": dict(log), "images_checked": n_img, "metadata_left": bad,
           "spaces_not_included_but_found": stray}
    (out / "PUBLISH_LOG.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    if previews:
        pv = fresh_path(REVIEW / f"blurred_{time.strftime('%m%d_%H%M')}.jpg")
        REVIEW.mkdir(exist_ok=True)
        cv2.imwrite(str(pv), grid_sheet(previews, 360, 6), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("가린 결과 미리보기:", pv)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if bad or stray:
        print("!! 확인 필요: 메타데이터가 남았거나 제외 공간 파일이 섞임", file=sys.stderr); sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    s = sub.add_parser("sheets"); s.add_argument("--spaces"); s.add_argument("--side", type=int, default=300)
    s.add_argument("--cols", type=int, default=6); s.add_argument("--per_sheet", type=int, default=36)
    g = sub.add_parser("grid"); g.add_argument("files", nargs="+"); g.add_argument("--side", type=int, default=1400)
    c = sub.add_parser("check"); c.add_argument("--boxes")
    b = sub.add_parser("build"); b.add_argument("--out"); b.add_argument("--config"); b.add_argument("--boxes")
    a = ap.parse_args()
    {"inventory": cmd_inventory, "sheets": cmd_sheets, "grid": cmd_grid, "check": cmd_check, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
