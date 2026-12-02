#!/usr/bin/env python3
"""실제 쌍 기준선(baseline) 예측기. 각 장면에 대해 두 쌍을 예측해 폴더에 저장한다.
  A쌍 = (before, after)  -> <tag>_A.png   (정답: real_masks/<tag>.png, 밝기 장면은 빈 마스크)
  B쌍 = (before, same)   -> <tag>_B.png   (정답: 항상 빈 마스크)
예측 마스크는 두 번째 사진(after/same)과 같은 크기, 변화=255.

python baselines.py --method classical --out preds_classical
python baselines.py --method dino      --out preds_dino
python baselines.py --method sam3      --out preds_sam3     (after/same 한 장만 보고 텍스트 프롬프트로 탐지: 변화검출 아님)
"""
import argparse, csv
from pathlib import Path

import cv2
import numpy as np

WORK = 1024


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def to_work(im):
    s = WORK / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im


def align(before, other):
    """ORB + RANSAC 호모그래피로 before 를 other 시점으로 맞춘다. (정렬된 before, 유효영역 마스크, 인라이어 수)"""
    g1, g2 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    h, w = other.shape[:2]
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return before.copy(), np.ones((h, w), np.uint8), 0
    good = []
    for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2):
        if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
            good.append(m[0])
    if len(good) < 12:
        return cv2.resize(before, (w, h)), np.ones((h, w), np.uint8), 0
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return cv2.resize(before, (w, h)), np.ones((h, w), np.uint8), 0
    warped = cv2.warpPerspective(before, H, (w, h))
    valid = cv2.warpPerspective(np.ones(before.shape[:2], np.uint8), H, (w, h))
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    return warped, valid, int(inl.sum())


def clean(m, min_px):
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_px:
            out[lab == i] = 1
    return out


def predict_classical(before, other, **kw):
    """정렬 + 조명 보정 + Lab 색 차이 임계값."""
    b, o = to_work(before), to_work(other)
    b = cv2.resize(b, (o.shape[1], o.shape[0]))
    bw, valid, _ = align(b, o)
    # 조명 차이 보정: 저주파 밝기 비율로 before 를 other 밝기에 맞춘다
    gb = cv2.GaussianBlur(cv2.cvtColor(bw, cv2.COLOR_BGR2GRAY), (0, 0), 25).astype(np.float32) + 1
    go = cv2.GaussianBlur(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), (0, 0), 25).astype(np.float32) + 1
    bw = np.clip(bw.astype(np.float32) * (go / gb)[..., None], 0, 255).astype(np.uint8)
    lb = cv2.cvtColor(cv2.GaussianBlur(bw, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    lo = cv2.cvtColor(cv2.GaussianBlur(o, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    tol = int(kw.get("tol", 0))
    if tol <= 0:
        d = np.sqrt(((lb - lo) ** 2).sum(2))
    else:
        # 남은 정렬 오차를 허용: before 를 +-tol px 이동시켜 가장 비슷한 위치와의 차이만 본다 (모서리·경계선 오탐 감소)
        d = None
        for dy in range(-tol, tol + 1, 2):
            for dx in range(-tol, tol + 1, 2):
                sh = cv2.warpAffine(lb, np.float32([[1, 0, dx], [0, 1, dy]]), (lb.shape[1], lb.shape[0]),
                                    borderMode=cv2.BORDER_REPLICATE)
                dd = np.sqrt(((sh - lo) ** 2).sum(2))
                d = dd if d is None else np.minimum(d, dd)
    v = valid > 0
    thr = max(kw.get("min_thr", 28.0), d[v].mean() + kw.get("k", 3.0) * d[v].std())
    m = ((d > thr) & v).astype(np.uint8)
    m = clean(m, kw.get("min_px", 40))
    return cv2.resize(m * 255, (other.shape[1], other.shape[0]), interpolation=cv2.INTER_NEAREST)


_DINO = {}


def predict_dino(before, other, **kw):
    """DINOv2 패치 특징의 코사인 거리(정렬 후). 학습 없음."""
    import torch
    from transformers import AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "m" not in _DINO:
        _DINO["m"] = AutoModel.from_pretrained(kw.get("model", "facebook/dinov2-base")).to(dev).eval()
    model = _DINO["m"]
    b, o = to_work(before), to_work(other)
    b = cv2.resize(b, (o.shape[1], o.shape[0]))
    bw, valid, _ = align(b, o)
    h, w = o.shape[:2]
    s = 896 / max(h, w)
    H2, W2 = int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def feats(im):
        x = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (W2, H2), interpolation=cv2.INTER_AREA) / 255.0
        x = torch.from_numpy(((x - mean) / std).transpose(2, 0, 1)).float()[None].to(dev)
        with torch.no_grad():
            f = model(pixel_values=x).last_hidden_state[:, 1:]
        return torch.nn.functional.normalize(f.reshape(H2 // 14, W2 // 14, -1), dim=-1)

    fb, fo = feats(bw), feats(o)
    dist = (1 - (fb * fo).sum(-1)).cpu().numpy()
    dist = cv2.resize(dist, (w, h), interpolation=cv2.INTER_LINEAR)
    v = valid > 0
    thr = max(kw.get("min_thr", 0.25), dist[v].mean() + kw.get("k", 2.5) * dist[v].std())
    m = ((dist > thr) & v).astype(np.uint8)
    m = clean(m, kw.get("min_px", 40))
    return cv2.resize(m * 255, (other.shape[1], other.shape[0]), interpolation=cv2.INTER_NEAREST)


_SAM = {}
SAM_PROMPTS = {"나뭇가지": ["stick", "twig"], "젖은휴지": ["tissue paper", "wet tissue"],
               "뭉친휴지": ["crumpled tissue", "tissue paper"]}


def predict_sam3(before, other, memo="", **kw):
    """SAM 3 텍스트 프롬프트(정답 물체 종류를 알려 줌 = oracle prompt). before 는 보지 않는다."""
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "m" not in _SAM:
        _SAM["m"] = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
        _SAM["p"] = Sam3Processor.from_pretrained("facebook/sam3")
    model, proc = _SAM["m"], _SAM["p"]
    ps = next((v for k, v in SAM_PROMPTS.items() if k in memo), ["stick", "tissue paper"])  # 밝기 장면은 두 프롬프트 모두 시도
    img = Image.fromarray(cv2.cvtColor(other, cv2.COLOR_BGR2RGB))
    out = np.zeros(other.shape[:2], np.uint8)
    thr = kw.get("thr", 0.4)
    for p in ps:
        inputs = proc(images=img, text=p, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inputs)
        res = proc.post_process_instance_segmentation(o, threshold=thr, mask_threshold=0.5,
                                                      target_sizes=inputs.get("original_sizes").tolist())[0]
        if len(res["scores"]):
            k = int(np.argmax([float(s) for s in res["scores"]]))
            m = res["masks"][k]
            m = np.asarray(m.cpu() if hasattr(m, "cpu") else m)
            out = np.maximum(out, (m > 0).astype(np.uint8) * 255)
    return out


def predict_classical_tol(before, other, **kw):
    kw = dict(kw); kw.setdefault("tol", 6); kw.setdefault("min_thr", 22.0)
    return predict_classical(before, other, **kw)


METHODS = {"classical": predict_classical, "classical_tol": predict_classical_tol,
           "dino": predict_dino, "sam3": predict_sam3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--pairs", default="real_pairs")
    ap.add_argument("--out", default="")
    ap.add_argument("--k", type=float, default=None, help="임계값 민감도(표준편차 배수)")
    a = ap.parse_args()
    out = Path(a.out or f"preds_{a.method}")
    out.mkdir(exist_ok=True)
    pairs = Path(a.pairs)
    rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]
    fn = METHODS[a.method]
    kw = {} if a.k is None else {"k": a.k}
    for r in rows:
        tag = f"{r['space']}_{r['scene']}"
        before = read(pairs / r["before"])
        for suffix, key in (("A", "after"), ("B", "same")):
            other = read(pairs / r[key])
            m = fn(before, other, memo=r["memo"], **kw)
            cv2.imwrite(str(out / f"{tag}_{suffix}.png"), m)
        print(f"{tag:16s} 완료")
    print(f"-> {out}/  (다음: python eval_real.py --pred {out} --name {a.method})")


if __name__ == "__main__":
    main()
