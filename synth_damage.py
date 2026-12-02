#!/usr/bin/env python3
"""절차적 훼손 합성 + hard negative 생성기 (GPU 불필요).

입력 : raw/ 폴더의 before 사진 (파일명 규칙: r01_wall_01.jpg = 공간_면_순번)
출력 : out/before/*.jpg, out/after/*.jpg, out/mask/*.png(0=배경, 1~5=훼손 유형),
       out/manifest.jsonl, out/preview.jpg

사용 예:
  python synth_damage.py --src raw --out synth --per-image 6 --neg-ratio 0.25 \
      --val-spaces r08 --test-spaces r09,r10 --preview 12
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TYPES = ["scratch", "stain", "mold", "dent", "graffiti"]
TYPE_ID = {t: i + 1 for i, t in enumerate(TYPES)}
TYPE_KO = {"scratch": "긁힘", "stain": "얼룩", "mold": "곰팡이",
           "dent": "찍힘·파손", "graffiti": "낙서"}
SURFACE_KO = {"wall": "벽", "floor": "바닥", "door": "문", "window": "창틀",
              "sink": "싱크대", "bath": "욕실 벽면", "furniture": "가구"}
# 면 종류별로 현실적인 훼손 유형 (없으면 전체)
SURFACE_TYPES = {
    "floor": ["scratch", "stain", "dent"],
    "wall": ["scratch", "stain", "mold", "dent", "graffiti"],
    "door": ["scratch", "dent", "graffiti", "stain"],
    "window": ["mold", "stain", "scratch"],
    "sink": ["mold", "stain", "scratch"],
    "bath": ["mold", "stain"],
    "furniture": ["scratch", "dent", "stain"],
}


# ----------------------------------------------------------------- 유틸
def fractal_noise(h, w, rng, octaves=4):
    """0~1 범위의 부드러운 value noise."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        g = 2 ** (o + 2)
        small = rng.random((g, g)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
    out /= total
    return np.clip((out - out.min()) / (out.max() - out.min() + 1e-6), 0, 1)


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0 else a


def random_walk(rng, w, h, length, n=40, turn=0.15, margin=0.08):
    x = rng.uniform(margin, 1 - margin) * w
    y = rng.uniform(margin, 1 - margin) * h
    ang = rng.uniform(0, 2 * np.pi)
    step = length / n
    pts = [(x, y)]
    for _ in range(n):
        ang += rng.normal(0, turn)
        x = np.clip(x + np.cos(ang) * step, 0, w - 1)
        y = np.clip(y + np.sin(ang) * step, 0, h - 1)
        pts.append((x, y))
    return np.array(pts, np.float32)


def bbox_of(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


# ----------------------------------------------------------------- 훼손 렌더러
# 모두 img(float32, RGB 0~255)를 받아 (새 img, bool mask)를 반환한다.
def make_scratch(img, rng, scale):
    h, w = img.shape[:2]
    pts = random_walk(rng, w, h, rng.uniform(0.08, 0.35) * max(h, w))
    thick = max(1, int(round(rng.choice([1, 2, 3]) * scale)))
    core = np.zeros((h, w), np.float32)
    cv2.polylines(core, [pts.astype(np.int32)], False, 1.0, thick, cv2.LINE_AA)
    shifted = np.roll(core, (1, 1), axis=(0, 1))
    hl = np.clip(shifted - core, 0, 1)
    if rng.random() < 0.4:  # 도장이 벗겨진 밝은 긁힘
        a = blur(core, 0.6)[..., None] * 0.6
        out = img * (1 - a) + 235 * a
    else:                   # 파인 어두운 긁힘 + 밝은 모서리
        ad = blur(core, 0.6)[..., None] * 0.6
        out = img * (1 - ad)
        al = blur(hl, 0.6)[..., None] * 0.4
        out = out + (255 - out) * al
    mask = cv2.dilate((core > 0.2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return out, mask


def make_stain(img, rng, scale):
    h, w = img.shape[:2]
    r = rng.uniform(0.03, 0.14) * min(h, w)
    cx = rng.uniform(r, w - r)
    cy = rng.uniform(r, h - r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stretch = rng.uniform(1.0, 2.2) if rng.random() < 0.4 else 1.0  # 흘러내린 얼룩
    d = np.sqrt(((xx - cx) / r) ** 2 + ((yy - cy) / (r * stretch)) ** 2)
    noise = fractal_noise(h, w, rng)
    field = 1 - d + (noise - 0.5) * rng.uniform(0.6, 1.2)
    alpha = np.clip(field / 0.45, 0, 1)
    inner = 0.7 + 0.6 * fractal_noise(h, w, rng, 5)          # 내부 질감(균일한 회색 방지)
    strength = rng.uniform(0.5, 0.9)
    edge = np.clip(1 - np.abs(field - 0.12) / 0.10, 0, 1) * (alpha > 0.05)  # 물얼룩 테두리 링
    a = np.clip(alpha * inner * strength + edge * 0.25, 0, 1)
    tint = np.array(rng.choice([[0.78, 0.66, 0.38], [0.58, 0.42, 0.26],
                                [0.66, 0.42, 0.30], [0.52, 0.46, 0.34]]), np.float32)
    out = img * ((1 - a[..., None]) + a[..., None] * tint)
    mask = (alpha * strength) > 0.18
    return out, mask


def make_mold(img, rng, scale):
    h, w = img.shape[:2]
    R = rng.uniform(0.04, 0.12) * min(h, w)
    cx = rng.uniform(R, w - R)
    cy = rng.uniform(R, h - R)
    n = int(rng.uniform(150, 500))
    layer = np.zeros((h, w), np.float32)
    px = np.clip(rng.normal(cx, R / 2, n), 0, w - 1)
    py = np.clip(rng.normal(cy, R / 2, n), 0, h - 1)
    for x, y in zip(px, py):
        cv2.circle(layer, (int(x), int(y)), max(1, int(rng.uniform(1, 4) * scale)), 1.0, -1)
    layer = blur(layer, 1.2) * (0.6 + 0.8 * fractal_noise(h, w, rng))
    halo = blur(layer, R / 3) * 0.4
    a = np.clip(layer * 1.4 + halo, 0, 1)
    color = np.array(rng.choice([[35, 45, 30], [20, 20, 20], [50, 55, 35]]), np.float32)
    out = img * (1 - a[..., None]) + color * a[..., None]
    mask = a > 0.3
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return out, mask


def make_dent(img, rng, scale):
    h, w = img.shape[:2]
    r = rng.uniform(0.02, 0.06) * min(h, w)
    cx = rng.uniform(r * 1.5, w - r * 1.5)
    cy = rng.uniform(r * 1.5, h - r * 1.5)
    k = int(rng.integers(7, 12))
    ang = np.sort(rng.uniform(0, 2 * np.pi, k))
    rad = r * rng.uniform(0.6, 1.2, k)
    poly = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [poly], 1.0)
    soft = blur(m, 1.0)
    g = blur(m, r * 0.25)
    gy, gx = np.gradient(g)
    shade = -(gx + gy)
    shade = shade / (np.abs(shade).max() + 1e-6)          # 좌상단 광원 기준 음영
    chip = np.array(rng.choice([[210, 205, 195], [150, 140, 130]]), np.float32)
    ia = (soft * 0.55)[..., None]
    tex = (0.8 + 0.4 * fractal_noise(h, w, rng))[..., None]
    out = img * (1 - ia) + chip * tex * ia
    out = out + shade[..., None] * 55
    mask = cv2.dilate((m > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return out, mask


def make_graffiti(img, rng, scale):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    pts = random_walk(rng, w, h, rng.uniform(0.08, 0.25) * max(h, w), n=35, turn=0.35)
    thick = max(2, int(round(rng.uniform(3, 8) * scale)))
    cv2.polylines(layer, [pts.astype(np.int32)], False, 1.0, thick, cv2.LINE_AA)
    a = blur(layer, 0.6) * rng.uniform(0.75, 0.9)
    color = np.array(rng.choice([[30, 50, 170], [20, 20, 20], [190, 30, 30]]), np.float32)
    lum = img.mean(-1, keepdims=True) / 255.0
    painted = color * (0.7 + 0.3 * lum)
    out = img * (1 - a[..., None]) + painted * a[..., None]
    return out, a > 0.3


from collections import Counter
stats = Counter()

RENDERERS = {"scratch": make_scratch, "stain": make_stain, "mold": make_mold,
             "dent": make_dent, "graffiti": make_graffiti}


# ----------------------------------------------------------------- 현실감 증강
def random_homography(h, w, rng, mag):
    """코너를 바깥쪽으로만 이동시켜 변환된 사각형이 프레임을 완전히 덮게 한다(경계 아티팩트 방지)."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    sign = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    shift = rng.uniform(0, 2 * mag, (4, 2)).astype(np.float32) * np.float32([w, h])
    return cv2.getPerspectiveTransform(src, src + sign * shift)


def photometric(img, rng, strong_shadow=False):
    h, w = img.shape[:2]
    out = img * rng.uniform(0.85, 1.15)
    out = out * rng.uniform(0.97, 1.03, 3)                # 색온도
    g = rng.uniform(0.9, 1.12)
    out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, g)
    ang = rng.uniform(0, 2 * np.pi)                        # 조명 그라디언트
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)
    out = out * (1 + grad * rng.uniform(0.05, 0.25))[..., None]
    if strong_shadow:                                      # 큰 그림자 덩어리
        sh = blur(fractal_noise(h, w, rng, 3), 20)
        sh = (sh > np.quantile(sh, rng.uniform(0.5, 0.8))).astype(np.float32)
        out = out * (1 - blur(sh, 25) * rng.uniform(0.15, 0.35))[..., None]
    out = out + rng.normal(0, rng.uniform(1, 4), out.shape)
    return np.clip(out, 0, 255)


# ----------------------------------------------------------------- 리포트(템플릿)
def position_ko(bbox, w, h):
    cx, cy = (bbox[0] + bbox[2] / 2) / w, (bbox[1] + bbox[3] / 2) / h
    px = "왼쪽" if cx < 0.33 else "오른쪽" if cx > 0.66 else "중앙"
    py = "상단" if cy < 0.33 else "하단" if cy > 0.66 else "중간"
    if px == "중앙" and py == "중간":
        return "중앙"
    if py == "중간":
        return px
    if px == "중앙":
        return py
    return f"{px} {py}"


def size_ko(bbox, w, h):
    diag = (bbox[2] ** 2 + bbox[3] ** 2) ** 0.5 / (w ** 2 + h ** 2) ** 0.5
    return "작은" if diag < 0.06 else "중간 크기의" if diag < 0.18 else "넓은"


def make_report(damages, surface, w, h):
    if not damages:
        return "훼손 없음. 조명·각도 차이만 확인됨."
    surf = SURFACE_KO.get(surface, "표면")
    phrases = []
    for d in damages:
        p = f"{surf} {position_ko(d['bbox'], w, h)}에 {size_ko(d['bbox'], w, h)} {TYPE_KO[d['type']]}"
        phrases.append(p)
    uniq = list(dict.fromkeys(phrases))            # 순서 유지하며 중복 제거
    out = [p if phrases.count(p) == 1 else f"{p} {phrases.count(p)}곳" for p in uniq]
    return ", ".join(out) + " 발견."


# ----------------------------------------------------------------- 메인 로직
def load_resized(path, size):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)         # EXIF 회전 자동 적용
    if img is None:
        raise RuntimeError(f"읽을 수 없음: {path}")
    h, w = img.shape[:2]
    s = size / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def parse_name(stem):
    p = stem.split("_")
    space = p[0] if p else stem
    surface = p[1] if len(p) > 2 else "wall"
    return space, surface


def synth_one(before, surface, rng, negative, args, region=None):
    h, w = before.shape[:2]
    scale = max(h, w) / 1024.0
    img = before.astype(np.float32).copy()
    idx_mask = np.zeros((h, w), np.uint8)
    damages = []
    neg_kind = None
    region_soft = blur(region.astype(np.float32), 2.0)[..., None] if region is not None else None

    if not negative:
        allowed = SURFACE_TYPES.get(surface, TYPES)
        n_dmg = 2 if rng.random() < 0.3 else 1
        for _ in range(n_dmg):
            t = str(rng.choice(allowed))
            ok = False
            for _attempt in range(10):   # 위치·모양을 바꿔가며 재시도
                cand, m = RENDERERS[t](img, rng, scale)
                cand = np.clip(cand, 0, 255)
                if region is not None:
                    if m.sum() == 0 or (m & region).sum() / m.sum() < 0.9:
                        stats["region_reject"] += 1
                        continue
                    m = m & region
                    cand = img * (1 - region_soft) + cand * region_soft   # 영역 밖은 원본 유지
                if not m.any():
                    continue
                bb0 = bbox_of(m)
                if max(bb0[2], bb0[3]) / max(h, w) < args.min_extent:
                    stats["too_small"] += 1
                    continue
                vis = float(np.abs(cand - img).mean(-1)[m].mean())
                if vis < args.min_vis:
                    stats["low_vis"] += 1
                    continue
                ok = True
                break
            if not ok:
                stats["dropped"] += 1
                continue
            img = cand
            inst = m & (idx_mask == 0)          # 이 훼손 하나(instance)만의 마스크
            idx_mask[inst] = TYPE_ID[t]
            damages.append({"type": t, "m": inst, "vis": round(vis, 1)})
    else:
        neg_kind = str(rng.choice(["light", "shadow", "viewpoint"]))

    # after 전체에 시점·조명 변화 적용 (마스크도 같은 변환)
    mag = args.warp * (2.0 if neg_kind == "viewpoint" else 1.0)
    H = random_homography(h, w, rng, mag)
    img = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
    idx_mask = cv2.warpPerspective(idx_mask, H, (w, h), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img = photometric(img, rng, strong_shadow=(neg_kind == "shadow"))

    out_d = []
    for d in damages:  # 각 instance 마스크에 같은 변환을 적용해 bbox·면적을 개별 계산
        mw = cv2.warpPerspective(d["m"].astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        bb = bbox_of(mw)
        if bb is not None and mw.sum() >= 40:
            out_d.append({"type": d["type"], "bbox": bb,
                          "area": round(float(mw.mean()), 5), "vis": d["vis"]})
    if not negative and not out_d:   # 훼손이 전부 폐기되었거나 화면 밖으로 사라진 경우
        return None
    return img.astype(np.uint8), idx_mask, out_d, neg_kind


def split_of(space, val_spaces, test_spaces):
    return "test" if space in test_spaces else "val" if space in val_spaces else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="raw")
    ap.add_argument("--out", default="synth")
    ap.add_argument("--per-image", type=int, default=6)
    ap.add_argument("--neg-ratio", type=float, default=0.25)
    ap.add_argument("--size", type=int, default=1024, help="긴 변 기준 리사이즈")
    ap.add_argument("--warp", type=float, default=0.03, help="homography 코너 변위 비율")
    ap.add_argument("--min-area", type=float, default=0.0005, help="샘플 전체 훼손 면적 최소 비율")
    ap.add_argument("--min-extent", type=float, default=0.025,
                    help="훼손 하나의 bbox 긴 변이 이미지 긴 변에서 차지하는 최소 비율")
    ap.add_argument("--min-vis", type=float, default=12.0,
                    help="마스크 내부 평균 픽셀 변화 최소값(0~255). 미만이면 안 보이는 훼손으로 간주")
    ap.add_argument("--regions", default="", help="surface_regions.py 가 만든 영역 마스크 폴더")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-spaces", default="")
    ap.add_argument("--test-spaces", default="")
    ap.add_argument("--preview", type=int, default=12)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    for d in ("before", "after", "mask"):
        (out / d).mkdir(parents=True, exist_ok=True)
    val_sp = set(filter(None, args.val_spaces.split(",")))
    test_sp = set(filter(None, args.test_spaces.split(",")))
    files = sorted(p for p in src.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"{src} 에 이미지가 없습니다.")

    records, skipped = [], 0
    for si, p in enumerate(files):
        before = load_resized(p, args.size)
        h, w = before.shape[:2]
        space, surface = parse_name(p.stem)
        region = None
        if args.regions:
            rp = Path(args.regions) / f"{p.stem}.png"
            if rp.exists():
                rm = cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)
                region = cv2.resize(rm, (w, h), interpolation=cv2.INTER_NEAREST) > 127
            else:
                print(f"[경고] 영역 마스크 없음: {rp.name} (전체 화면 사용)")
        bpath = out / "before" / f"{p.stem}.jpg"
        cv2.imwrite(str(bpath), cv2.cvtColor(before, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        n_neg = int(round(args.per_image * args.neg_ratio))
        for k in range(args.per_image):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, si, k]))
            negative = k < n_neg
            res = None
            for _try in range(5):  # 너무 작은 훼손이면 재시도
                res = synth_one(before, surface, rng, negative, args, region)
                if res is None:
                    continue
                if negative or (res[1] > 0).mean() >= args.min_area:
                    break
                res = None
            if res is None:
                skipped += 1
                continue
            after, idx_mask, damages, neg_kind = res
            sid = f"{p.stem}_v{k:02d}"
            cv2.imwrite(str(out / "after" / f"{sid}.jpg"),
                        cv2.cvtColor(after, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 96))])
            cv2.imwrite(str(out / "mask" / f"{sid}.png"), idx_mask)
            records.append({
                "id": sid, "space": space, "surface": surface,
                "split": split_of(space, val_sp, test_sp),
                "before": f"before/{p.stem}.jpg", "after": f"after/{sid}.jpg",
                "mask": f"mask/{sid}.png",
                "is_negative": negative, "negative_kind": neg_kind,
                "damages": damages,
                "area_ratio": round(float((idx_mask > 0).mean()), 5),
                "report": make_report(damages, surface, w, h),
            })
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 통계
    c = Counter(d["type"] for r in records for d in r["damages"])
    print(f"원본 {len(files)}장 -> 샘플 {len(records)}쌍 (재시도 실패 {skipped})")
    print("음성(정상 변화):", sum(r["is_negative"] for r in records),
          "| 유형별:", dict(c))
    print("split:", dict(Counter(r["split"] for r in records)))
    print("재시도 사유 | 영역 밖:", stats["region_reject"], "| 너무 작음:", stats["too_small"], "| 안 보임:", stats["low_vis"],
          "| 최종 폐기된 훼손:", stats["dropped"])
    import statistics
    for t in TYPES:
        v = [d["vis"] for r in records for d in r["damages"] if d["type"] == t]
        if v:
            print(f"  가시성(마스크 내 평균 픽셀 변화) {t}: 중앙값 {statistics.median(v):.1f}, 최소 {min(v):.1f}")

    if args.preview > 0 and records:
        rows = []
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(records), min(args.preview, len(records)), replace=False)
        for i in pick:
            r = records[i]
            b = cv2.imread(str(out / r["before"]))
            a = cv2.imread(str(out / r["after"]))
            m = cv2.imread(str(out / r["mask"]), cv2.IMREAD_GRAYSCALE)
            ov = a.copy()
            ov[m > 0] = (0.4 * ov[m > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            row = np.concatenate([cv2.resize(x, (360, 270)) for x in (b, a, ov)], 1)
            cv2.putText(row, f"{r['id']} {[d['type'] for d in r['damages']] or r['negative_kind']}",
                        (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            rows.append(row)
        cv2.imwrite(str(out / "preview.jpg"), np.concatenate(rows, 0))
        print("미리보기:", out / "preview.jpg")


if __name__ == "__main__":
    main()
