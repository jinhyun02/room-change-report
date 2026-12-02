"""합성 데이터(synth)의 마스크로 보고서 생성용 학습 데이터를 만든다.
facts(JSON)·오버레이 이미지·리포트가 모두 같은 마스크에서 나오므로 서로 어긋나지 않는다.
학습 변형에는 추론 때의 예측 오류를 흉내 낸 교란(성분 삭제, 가짜 성분 추가, 유형 오인, 낮은 확신도)이 들어간다.
실행: python make_report_data.py --data synth --out report_data
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from report_facts import build_facts, render_report, draw_overlay, components


def perturb(idx, rng):
    """예측 오류 흉내: 성분 삭제 / 가짜 성분 / 유형 오인. 교란 후 마스크 그대로 facts·오버레이를 만든다."""
    out = idx.copy()
    h, w = out.shape
    comps = components(out)
    low = set()
    for c in comps:
        if rng.random() < 0.15 and len(comps) > 1:
            out[c["mask"]] = 0
        elif rng.random() < 0.10:
            out[c["mask"]] = int(rng.integers(1, 6))
    if rng.random() < 0.10:                                   # 가짜 성분(오탐)
        cx, cy = int(rng.integers(w // 8, w * 7 // 8)), int(rng.integers(h // 8, h * 7 // 8))
        ax, ay = int(rng.integers(8, max(9, w // 14))), int(rng.integers(4, max(5, h // 14)))
        tmp = np.zeros((h, w), np.uint8)
        cv2.ellipse(tmp, (cx, cy), (ax, ay), float(rng.integers(0, 180)), 0, 360, 1, -1)
        out[(tmp > 0) & (out == 0)] = int(rng.integers(1, 6))
    return out


def sample_confs(n, rng, noisy):
    a, b = (2.0, 3.0) if noisy else (5.0, 2.0)
    return [float(np.clip(rng.beta(a, b), 0.2, 0.99)) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synth")
    ap.add_argument("--out", default="report_data")
    ap.add_argument("--train-variants", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.data), Path(a.out)
    (out / "overlay").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = [json.loads(l) for l in open(root / "manifest.jsonl", encoding="utf-8")]
    recs = {"train": [], "val": [], "test": []}
    for r in rows:
        idx0 = cv2.imread(str(root / r["mask"]), cv2.IMREAD_UNCHANGED)
        after = cv2.cvtColor(cv2.imread(str(root / r["after"])), cv2.COLOR_BGR2RGB)
        n_var = a.train_variants if r["split"] == "train" else 2     # val/test: 교란 없는 것 1 + 교란 1
        for v in range(n_var):
            noisy = v > 0
            idx = perturb(idx0, rng) if noisy else idx0
            comps = components(idx)
            confs = sample_confs(len(comps), rng, noisy)
            facts, used = build_facts(idx, r["surface"], confs)
            text = render_report(facts, rng)
            ov = draw_overlay(after, idx, used)
            name = f"{r['id']}_p{v}.jpg"
            cv2.imwrite(str(out / "overlay" / name), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            recs[r["split"]].append({"id": f"{r['id']}_p{v}", "src_id": r["id"], "space": r["space"], "surface": r["surface"],
                                     "split": r["split"], "perturbed": noisy, "image": f"overlay/{name}",
                                     "facts": facts, "report": text})
    for sp, lst in recs.items():
        with open(out / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in lst:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in recs.items()})
    ex = next(x for x in recs["train"] if x["facts"]["items"])
    print("--- 예시 facts ---"); print(json.dumps(ex["facts"], ensure_ascii=False, indent=1)); print("--- 예시 리포트 ---"); print(ex["report"])


if __name__ == "__main__":
    main()
