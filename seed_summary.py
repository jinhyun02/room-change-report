#!/usr/bin/env python3
"""같은 설정 반복 학습(base, base2~base5)의 합성 val 점수와 실제 평가 지표를 모은다.
python seed_summary.py --names base base2 base3 base4 base5 --out results/seed_summary.md
- 합성 val 점수 = ckpt/<name>_log.csv의 val_score 최댓값(= best 체크포인트를 고른 기준)
- 실제 지표 = results/<name>.json (eval_real.py --masks real_masks_blind)
- 표준편차는 표본 표준편차(n-1). 순위 일치는 Spearman 상관(동점 없음 가정)과 두 순서를 그대로 보여 준다.
"""
import argparse, csv, json, os, time

import numpy as np

COLS = [("IoU", "IoU", 3), ("F1_tol3", "F1±3px", 3), ("detect_rate", "탐지", 0), ("FP_rate", "오탐", 0), ("AUROC", "AUROC", 3)]


def fresh(p):
    if not os.path.exists(p):
        return p
    b, e = os.path.splitext(p)
    return f"{b}_{time.strftime('%m%d_%H%M%S')}{e}"


def f(v, d):
    return f"{v*100:.0f}%" if d == 0 else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["base", "base2", "base3", "base4", "base5"])
    ap.add_argument("--out", default="results/seed_summary.md")
    a = ap.parse_args()
    rows = []
    for n in a.names:
        log = list(csv.DictReader(open(f"ckpt/{n}_log.csv")))
        best = max(log, key=lambda r: float(r["val_score"]))
        res = json.load(open(f"results/{n}.json"))
        rows.append({"name": n, "val": float(best["val_score"]), "best_ep": int(best["epoch"]), "n_ep": len(log),
                     **{k: res[k] for k, _, _ in COLS}})
    md = ["# 같은 설정 반복 학습 (base ~ base5): 합성 val 점수 vs 실제 평가", "",
          f"생성: {time.strftime('%Y-%m-%d %H:%M')}. 설정 동일(`train_change.py --data synth --epochs 60`, 시드 고정 없음), "
          "예측 thr 0.5·긴 변 1024, 정답 `real_masks_blind`. 모델 선택은 각 학습의 합성 val 점수로만 했다.", "",
          "## 표 1. 모델별", "", "| 모델 | 합성 val 점수 (best epoch) | " + " | ".join(l for _, l, _ in COLS) + " |",
          "|---|---|" + "---|" * len(COLS)]
    for r in rows:
        md.append(f"| {r['name']} | {r['val']:.3f} ({r['best_ep']}/{r['n_ep']}) | " + " | ".join(f(r[k], d) for k, _, d in COLS) + " |")
    md += ["", f"## 표 2. {len(rows)}개 평균 ± 표준편차 (표본, n-1)", "", "| 지표 | 평균 ± 표준편차 | 최소 ~ 최대 |", "|---|---|---|"]
    for k, l, d in [("val", "합성 val 점수", 3)] + COLS:
        v = np.array([r[k] for r in rows])
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        md.append(f"| {l} | {f(v.mean(), d)} ± {f(sd, d)} | {f(v.min(), d)} ~ {f(v.max(), d)} |")
    by_val = [r["name"] for r in sorted(rows, key=lambda r: -r["val"])]
    by_f1 = [r["name"] for r in sorted(rows, key=lambda r: -r["F1_tol3"])]
    rk = lambda key: np.argsort(np.argsort([-r[key] for r in rows]))
    rho = float(np.corrcoef(rk("val"), rk("F1_tol3"))[0, 1])
    md += ["", "## 순위 일치 (합성 val 점수 vs 실제 F1±3px)", "",
           f"- 합성 val 순서: {' > '.join(by_val)}", f"- 실제 F1 순서: {' > '.join(by_f1)}",
           f"- 순서 완전 일치: {'예' if by_val == by_f1 else '아니오'}, 1위 일치: {'예' if by_val[0] == by_f1[0] else '아니오'}, "
           f"Spearman ρ = {rho:.2f} (n={len(rows)})"]
    out = fresh(a.out)
    open(out, "x", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md)); print("->", out)


if __name__ == "__main__":
    main()
