#!/usr/bin/env python3
"""docs_draft/*.template.md 의 자리표시자를 results/ 에서 채워 새 파일로 쓴다 (템플릿·기존 결과는 안 건드림).
python fill_cards.py [--publish publish_v2]   ->  docs_draft/filled/README.md, DATASET_CARD.md (있으면 시각 접미사)

자리표시자
  {{M:<key>.<col>}}             results/summary.csv 의 값 (classical·classical_tol·dino·sam3 는 *_blind 로 읽음) (IoU·F1_tol3·AUROC·precision·recall: 소수 3자리,
                                detect_rate: "59% (10/17)", FP_rate: "17% (5/29)")
  {{MEAN:<k1>,<k2>:<col>}}      여러 행 평균 (소수 3자리)
  {{T:<그룹 제목>}}              results/summary.md 의 해당 표
  {{VLM_TABLE}}                 results/vlm_summary.md 의 첫 표
  {{P:<항목>}}                  publish/PUBLISH_LOG.json (raw, synth_after, real_img, real_mask, report_overlay,
                                include_spaces, n_boxes_images, n_exclude, raw_max_side, train_ratio)
  {{TODO:...}}                  자동으로 채우지 않음 (직접 작성)
채우지 못한 자리표시자는 그대로 두고 목록을 출력한다.
"""
import argparse, csv, json, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N_CHANGE, N_NEG = 17, 29
# 베이스라인은 정답 real_masks_blind 기준 결과(<key>_blind)만 쓴다. 옛 키(real_masks 기준)는 자동으로 바꿔 읽는다.
BLIND = {"classical": "classical_blind", "classical_tol": "classical_tol_blind", "dino": "dino_blind", "sam3": "sam3_blind"}


def load_csv():
    p = ROOT / "results/summary.csv"
    return {r["key"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))} if p.exists() else {}


def md_sections(p):
    if not p.exists():
        return {}
    secs, cur = {}, None
    for ln in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^#{2,3} (.+)", ln)
        if m:
            cur = m.group(1).strip(); secs[cur] = []
        elif cur is not None:
            secs[cur].append(ln)
    return {k: "\n".join(v).strip() for k, v in secs.items()}


def first_table(p):
    if not p.exists():
        return None
    lines, out = p.read_text(encoding="utf-8").splitlines(), []
    for ln in lines:
        if ln.startswith("|"):
            out.append(ln)
        elif out:
            break
    return "\n".join(out) or None


def fmt_metric(key, col, rows):
    r = rows.get(BLIND.get(key, key))
    if not r or col not in r or r[col] == "":
        return None
    v = float(r[col])
    if col == "detect_rate":
        return f"{v:.0%} ({round(v * N_CHANGE)}/{N_CHANGE})"
    if col == "FP_rate":
        return f"{v:.0%} ({round(v * N_NEG)}/{N_NEG})"
    return f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", default="publish_v2")
    a = ap.parse_args()
    rows = load_csv()
    secs = md_sections(ROOT / "results/summary.md")
    v2 = ROOT / "results/vlm_summary_v2.md"          # v2 = 추가 감지 문구 지표 포함 (생성물은 v1과 같음)
    vlm = first_table(v2 if v2.exists() else ROOT / "results/vlm_summary.md")
    plog_p = ROOT / a.publish / "PUBLISH_LOG.json"
    plog = json.loads(plog_p.read_text(encoding="utf-8")) if plog_p.exists() else None

    def pub(k):
        if not plog:
            return None
        c = plog["counts"]
        if k in c:
            return str(c[k])
        if k == "include_spaces":
            return ", ".join(plog["include_spaces"])
        if k == "n_boxes_images":
            return str(plog["n_boxes_images"])
        if k == "n_exclude":
            return str(len(plog["exclude"]))
        if k == "raw_max_side":
            v = plog["config"].get("raw_max_side")
            return f"{v}px" if v else "원본 해상도"
        if k == "train_ratio":   # 공개된 학습 원본 사진 / 전체 학습 원본 사진(r01~r05 = 54장)
            tr = [s for s in plog["include_spaces"] if s in ("r01", "r02", "r03", "r04", "r05")]
            n = sum(1 for p in (ROOT / "raw").glob("*.jpg") if p.name[:3] in tr)
            return f"{n}/54장(약 {n / 54:.0%})"
        return None

    def sub(m):
        tag = m.group(1)
        if tag.startswith("TODO"):
            return m.group(0)
        if tag.startswith("M:"):
            key, col = tag[2:].rsplit(".", 1)
            v = fmt_metric(key, col, rows)
        elif tag.startswith("MEAN:"):
            keys, col = tag[5:].split(":")
            ks = [BLIND.get(k, k) for k in keys.split(",")]
            vals = [float(rows[k][col]) for k in ks if k in rows]
            v = f"{sum(vals) / len(vals):.3f}" if vals and len(vals) == len(keys.split(",")) else None
        elif tag.startswith("T:"):
            v = secs.get(tag[2:].strip())
        elif tag == "VLM_TABLE":
            v = vlm
        elif tag.startswith("P:"):
            v = pub(tag[2:])
        else:
            v = None
        return v if v is not None else m.group(0)

    out_d = ROOT / "docs_draft/filled"
    out_d.mkdir(parents=True, exist_ok=True)
    for t in sorted((ROOT / "docs_draft").glob("*.template.md")):
        text = re.sub(r"\{\{(.+?)\}\}", sub, t.read_text(encoding="utf-8"), flags=re.S)
        dst = out_d / t.name.replace(".template", "")
        if dst.exists():
            dst = dst.with_name(f"{dst.stem}_{time.strftime('%m%d_%H%M%S')}.md")
        dst.write_text(text, encoding="utf-8")
        left = re.findall(r"\{\{(.+?)\}\}", text, flags=re.S)
        auto = [x for x in left if not x.startswith("TODO")]
        todo = [x for x in left if x.startswith("TODO")]
        print(f"-> {dst}  (못 채운 자동 항목 {len(auto)}, 직접 쓸 TODO {len(todo)})")
        for x in auto:
            print("   미해결:", x.split("\n")[0][:80])
    if not plog:
        print(f"참고: {plog_p} 없음 — P: 항목은 privacy_prep.py build 후 채워진다.")
    if not vlm:
        print("참고: results/vlm_summary.md 없음 — VLM_TABLE은 run_vlm.sh 완료 후 채워진다.")


if __name__ == "__main__":
    main()
