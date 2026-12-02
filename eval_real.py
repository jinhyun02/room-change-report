#!/usr/bin/env python3
"""실제 쌍 평가. 예측 폴더(<tag>_A.png, <tag>_B.png)를 real_masks 정답과 비교한다.
python eval_real.py --pred preds_classical --name classical

지표 (모두 긴 변 1024 해상도에서 계산)
 - IoU            : 변화 17개 장면(A쌍, 정답 있음)
 - 허용 오차 F1    : 경계 +-3px 이내를 맞은 것으로 인정 (가는 나뭇가지처럼 IoU가 불안정한 물체용)
 - 탐지 성공률     : 허용 오차 F1 >= 0.5 인 장면 비율
 - 오탐률(FP)      : 정답이 비어 있어야 하는 쌍(B쌍 전체 + 밝기 장면 A쌍)에서 예측 면적이 0.05% 이상인 비율
 - 변화 유무 AUROC : 예측 면적으로 변화 있음(17) vs 없음(B쌍 23 + 밝기 A쌍 6)을 구분하는 정도
출력: results/<name>.json, results/<name>_scenes.csv, results/<name>_sheet_XX.jpg
"""
import argparse, csv, json
from pathlib import Path

import cv2
import numpy as np

WORK, TOL, FP_AREA = 1024, 3, 5e-4


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)


def to_work(m, shape=None):
    if shape is not None and m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    s = WORK / max(m.shape)
    if s < 1:
        m = cv2.resize(m, (int(round(m.shape[1] * s)), int(round(m.shape[0] * s))), interpolation=cv2.INTER_NEAREST)
    return m > 127


def dil(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def scores(pred, gt):
    inter, union = (pred & gt).sum(), (pred | gt).sum()
    iou = inter / union if union else 1.0
    prec = (pred & dil(gt, TOL)).sum() / pred.sum() if pred.sum() else (1.0 if gt.sum() == 0 else 0.0)
    rec = (gt & dil(pred, TOL)).sum() / gt.sum() if gt.sum() else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return float(iou), float(prec), float(rec), float(f1)


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(s / (len(pos) * len(neg)))


def group_of(memo):
    if "나뭇가지" in memo:
        return "나뭇가지"
    if "휴지" in memo:
        return "휴지"
    return "기타"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--pairs", default="real_pairs")
    ap.add_argument("--masks", default="real_masks")
    a = ap.parse_args()
    name = a.name or Path(a.pred).name
    pred_dir, pairs, masks = Path(a.pred), Path(a.pairs), Path(a.masks)
    Path("results").mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]

    chg, neg, per_scene, sheet = [], [], [], []
    for r in rows:
        tag = f"{r['space']}_{r['scene']}"
        bright = "밝기" in r["memo"]
        gt = to_work(rd(masks / f"{tag}.png"))
        pa = to_work(rd(pred_dir / f"{tag}_A.png"), rd(masks / f"{tag}.png").shape)
        pb = to_work(rd(pred_dir / f"{tag}_B.png"), rd(masks / f"{tag}.png").shape)
        row = {"tag": tag, "memo": r["memo"], "space": r["space"], "group": group_of(r["memo"]),
               "A_area": float(pa.mean()), "B_area": float(pb.mean())}
        if bright:
            row.update(kind="밝기(음성)")
            neg.append({"tag": tag + "_A", "area": float(pa.mean()), "space": r["space"]})
        else:
            iou, p, rc, f1 = scores(pa, gt)
            row.update(kind="변화", iou=iou, prec=p, rec=rc, f1=f1, area_ratio_gt=float(gt.mean()))
            chg.append(row)
            sheet.append((r, tag, pa, gt))
        neg.append({"tag": tag + "_B", "area": float(pb.mean()), "space": r["space"]})
        per_scene.append(row)

    def mean(xs):
        return float(np.mean(xs)) if xs else float("nan")

    res = {"name": name, "n_change": len(chg), "n_negative": len(neg),
           "IoU": mean([c["iou"] for c in chg]), "F1_tol3": mean([c["f1"] for c in chg]),
           "precision": mean([c["prec"] for c in chg]), "recall": mean([c["rec"] for c in chg]),
           "detect_rate": mean([c["f1"] >= 0.5 for c in chg]),
           "FP_rate": mean([n["area"] >= FP_AREA for n in neg]),
           "FP_mean_area": mean([n["area"] for n in neg]),
           "AUROC": auroc([c["A_area"] for c in chg], [n["area"] for n in neg]),
           "by_group": {}, "by_space": {}}
    for key, dst in (("group", "by_group"), ("space", "by_space")):
        for g in sorted({c[key] for c in chg}):
            sub = [c for c in chg if c[key] == g]
            res[dst][g] = {"n": len(sub), "IoU": mean([c["iou"] for c in sub]), "F1_tol3": mean([c["f1"] for c in sub]),
                           "detect_rate": mean([c["f1"] >= 0.5 for c in sub])}
    json.dump(res, open(f"results/{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(f"results/{name}_scenes.csv", "w", newline="", encoding="utf-8-sig") as f:
        keys = ["tag", "kind", "memo", "space", "group", "iou", "prec", "rec", "f1", "area_ratio_gt", "A_area", "B_area"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(per_scene)

    print(f"=== {name} ===")
    print(f"변화 {res['n_change']}개 | IoU {res['IoU']:.3f} | F1(±{TOL}px) {res['F1_tol3']:.3f} "
          f"(P {res['precision']:.3f} / R {res['recall']:.3f}) | 탐지 성공률 {res['detect_rate']:.0%}")
    print(f"음성 {res['n_negative']}쌍 | 오탐률 {res['FP_rate']:.0%} | 평균 오탐 면적 {res['FP_mean_area'] * 100:.2f}% | AUROC {res['AUROC']:.3f}")
    for g, v in res["by_group"].items():
        print(f"  [{g}] n={v['n']} IoU {v['IoU']:.3f} F1 {v['F1_tol3']:.3f} 탐지 {v['detect_rate']:.0%}")
    for g, v in res["by_space"].items():
        print(f"  [{g}] n={v['n']} IoU {v['IoU']:.3f} F1 {v['F1_tol3']:.3f} 탐지 {v['detect_rate']:.0%}")

    # 확인용 시트: after 위에 예측(빨강)과 정답 윤곽(노랑)
    tiles = []
    for r, tag, pa, gt in sheet:
        im = cv2.imdecode(np.fromfile(str(pairs / r["after"]), np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (pa.shape[1], pa.shape[0]))
        ov = im.copy()
        ov[pa] = (0.5 * ov[pa] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, (0, 255, 255), 2)
        s = 360 / max(ov.shape[:2])
        ov = cv2.resize(ov, None, fx=s, fy=s)
        t = np.zeros((380, 300, 3), np.uint8)
        t[20:20 + min(360, ov.shape[0]), :min(300, ov.shape[1])] = ov[:360, :300]
        cv2.putText(t, tag, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    for i in range(0, len(tiles), 6):
        ch = tiles[i:i + 6]
        while len(ch) < 6:
            ch.append(np.zeros_like(tiles[0]))
        cv2.imwrite(f"results/{name}_sheet_{i // 6 + 1:02d}.jpg", np.concatenate(ch, 1))
    print(f"-> results/{name}.json, results/{name}_scenes.csv, results/{name}_sheet_*.jpg")


if __name__ == "__main__":
    main()
