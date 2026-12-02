"""results/*.json 을 모아 발표/카드용 표를 만든다. 없는 항목은 건너뛴다.
실행: python make_tables.py   ->  results/summary.md, results/summary.csv
      둘 중 하나라도 이미 있으면 덮어쓰지 않고 results/summary_<날짜_시각>.md / .csv 로 쓴다(출력 마지막 줄에 경로).
"""
import csv, json, time
from pathlib import Path

GROUPS = [
    ("고전/기존 베이스라인", [("classical_blind", "Classical (ORB+조명비)"), ("classical_tol_blind", "Classical ±6px 정렬 허용"),
                       ("dino_blind", "DINOv2 패치 거리"), ("sam3_blind", "SAM 3 (정답 프롬프트, after만)")]),
    ("제안 모델 (합성 데이터만 학습)", [("base", "ChangeNet base"), ("base2", "ChangeNet base (재학습)")]),
    ("어블레이션/개선 시도", [("noneg", "hard negative 제거"), ("nowarp", "시점 변화 증강 제거"), ("ms", "스케일 증강 확대 (0.5~1.75)")]),
    ("민감도 분석 (base, 분석용)", [("base_thr0.2", "임계값 0.2"), ("base_thr0.3", "임계값 0.3"), ("base_thr0.7", "임계값 0.7"),
                            ("base_s768", "추론 해상도 768"), ("base_s1536", "추론 해상도 1536"), ("ms_s1536", "ms, 추론 해상도 1536")]),
]

def load(name):
    p = Path("results") / f"{name}.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None

rows, md = [], []
head = "| 방법 | IoU | F1(±3px) | 탐지 성공률 | 오탐률 | AUROC | r06 F1 | r07 F1 |\n|---|---|---|---|---|---|---|---|"
for title, items in GROUPS:
    part = []
    for key, label in items:
        r = load(key)
        if not r:
            continue
        n, m = r["n_change"], r["n_negative"]
        sp = r.get("by_space", {})
        f = lambda s: f"{sp[s]['F1_tol3']:.3f}" if s in sp else "-"
        det = f"{r['detect_rate']:.0%} ({round(r['detect_rate']*n)}/{n})"
        fp = f"{r['FP_rate']:.0%} ({round(r['FP_rate']*m)}/{m})"
        part.append(f"| {label} | {r['IoU']:.3f} | {r['F1_tol3']:.3f} | {det} | {fp} | {r['AUROC']:.3f} | {f('r06')} | {f('r07')} |")
        rows.append([title, key, label, r["IoU"], r["F1_tol3"], r["precision"], r["recall"], r["detect_rate"], r["FP_rate"], r["AUROC"]])
    if part:
        md.append(f"### {title}\n\n{head}\n" + "\n".join(part) + "\n")

out_md, out_csv = Path("results/summary.md"), Path("results/summary.csv")
if out_md.exists() or out_csv.exists():                     # 기존 결과는 덮어쓰지 않는다
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_md, out_csv = Path(f"results/summary_{stamp}.md"), Path(f"results/summary_{stamp}.csv")
    print(f"results/summary.md 또는 summary.csv 가 이미 있어 새 이름으로 씀: {out_md}, {out_csv}")
with open(out_md, "x", encoding="utf-8") as fh:
    fh.write("\n".join(md))
with open(out_csv, "x", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["group", "key", "label", "IoU", "F1_tol3", "precision", "recall", "detect_rate", "FP_rate", "AUROC"])
    w.writerows(rows)
print("\n".join(md))
print(f"-> {out_md}, {out_csv}")
