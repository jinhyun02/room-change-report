#!/usr/bin/env python3
"""실제 사진 리포트의 항목이 정답 마스크(real_masks_blind)와 겹치는지 본다. 여러 설정(사실 추출 설정)을 나란히 비교한다.
사용: .venv-vlm/bin/python vlm_real_gt.py --run 초기=real_reports/base 사후수정=real_reports/base_minarea \
        --out results/vlm_real_compare_minarea.md
판정 규칙 (미리 정한 것, 해상도는 ChangeNet 입력과 같은 긴 변 1024):
- 리포트 항목: 생성문을 parse_report로 읽은 항목 줄. 번호 N은 masks/<id>.png에서 같은 MIN_AREA로 다시 구한 N번째 성분
  (면적 큰 순)에 대응한다. 유형·위치가 facts의 N번 항목과 다르면 겹침 판정 없이 틀린 항목으로 센다.
- 항목이 정답과 겹침: 성분 화소의 50% 이상이 정답을 ±3px 넓힌 영역 안에 있음 (eval_real.py의 허용 오차 TOL=3).
- 정답 물체: 정답 마스크를 ±3px 넓힌 뒤의 연결 성분 중 면적이 FP_AREA(0.05%) 이상인 것 (라벨 잔점 제외).
  정답 물체를 찾음: 그 물체 영역과 화소가 하나라도 겹치는 리포트 항목이 있음.
- 음성 쌍(B쌍 23 + 밝기 A쌍 6)은 정답이 비어 있으므로 여기 나온 항목은 모두 틀린 항목이다.
- 항목 정밀도 = 겹친 항목 / 전체 리포트 항목, 항목 재현율 = 찾은 정답 물체 / 정답 물체.
- 상위 5건만 리포트에 오르므로(MAX_ITEMS) 리포트에 없는 성분은 세지 않는다.
"""
import argparse, csv, json, os, time
from pathlib import Path

import cv2
import numpy as np

import report_facts
from report_facts import components, parse_report
from vlm_common import read_jsonl

TOL, FP_AREA, COVER = 3, 5e-4, 0.5


def fresh(path):
    if not os.path.exists(path):
        return path
    b, e = os.path.splitext(path)
    return f"{b}_{time.strftime('%m%d_%H%M%S')}{e}"


def dil(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def eval_run(root, masks_dir, gen_name):
    root = Path(root)
    cfg = json.load(open(root / "facts_config.json"))
    min_area = cfg.get("min_area", 0.00005)               # 초기 실행 설정에는 키가 없었음 = report_facts 기본값
    report_facts.MIN_AREA = min_area
    gens = {g["id"]: g for g in read_jsonl(root / f"{gen_name}_real.jsonl")}
    rows = []
    for r in read_jsonl(root / "facts.jsonl"):
        idx = cv2.imread(str(root / "masks" / f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE)
        h, w = idx.shape
        comps = components(idx)[:report_facts.MAX_ITEMS]
        F = r["facts"]["items"]
        assert len(comps) == len(F), (r["id"], len(comps), len(F))        # facts 재현 확인
        if r["kind"] == "change":
            g = cv2.imread(str(Path(masks_dir) / f"{r['space']}_{r['scene']}.png"), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        else:
            gt = np.zeros((h, w), bool)
        gd = dil(gt, TOL)
        n, lab, st, _ = cv2.connectedComponentsWithStats(gd.astype(np.uint8), connectivity=8)
        objs = [lab == i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] / (h * w) >= FP_AREA]
        p = parse_report(gens[r["id"]]["gen"])
        hit_items, found = 0, [False] * len(objs)
        for it in p["items"]:
            k = it["id"] - 1
            if not (0 <= k < len(comps)) or F[k]["type"] != it["type"] or F[k]["position"] != it["position"]:
                continue
            cm = comps[k]["mask"]
            hit_items += int((cm & gd).sum() / max(cm.sum(), 1) >= COVER)
            for j, o in enumerate(objs):
                found[j] |= bool((cm & o).any())
        rows.append({"id": r["id"], "kind": r["kind"], "space": r["space"], "memo": r["memo"],
                     "n_items": len(p["items"]), "hit_items": hit_items, "n_obj": len(objs), "found_obj": sum(found),
                     "says_none": int(p["says_none"] and not p["items"]), "n_detected": r["facts"]["n_detected"],
                     "pred_area_pct": r["pred_area_pct"]})
    return min_area, rows


def summarize(rows):
    neg = [x for x in rows if x["kind"] != "change"]
    chg = [x for x in rows if x["kind"] == "change"]
    pct = lambda a, b: a / b * 100 if b else float("nan")
    s = lambda xs, k: sum(x[k] for x in xs)
    return {
        "neg_none": (s(neg, "says_none"), len(neg)),
        "same_none": (s([x for x in neg if x["kind"] == "same"], "says_none"), sum(x["kind"] == "same" for x in neg)),
        "bright_none": (s([x for x in neg if x["kind"] == "brightness"], "says_none"), sum(x["kind"] == "brightness" for x in neg)),
        "chg_hit": (sum(x["hit_items"] > 0 for x in chg), len(chg)),
        "chg_none": (s(chg, "says_none"), len(chg)),
        "prec_all": (s(rows, "hit_items"), s(rows, "n_items")),
        "prec_chg": (s(chg, "hit_items"), s(chg, "n_items")),
        "recall": (s(chg, "found_obj"), s(chg, "n_obj")),
        "neg_items": (s(neg, "n_items"), len(neg)),
        "pct": pct,
    }


ROWS = [("neg_none", "음성 29쌍 중 '변화 없음'으로 쓴 비율↑"), ("same_none", "　└ 변화 없음(B) 23쌍"),
        ("bright_none", "　└ 밝기만 바뀜(A) 6쌍"), ("chg_hit", "변화 17쌍 중 정답과 겹친 항목이 1개 이상인 비율↑"),
        ("chg_none", "변화 17쌍 중 '변화 없음'으로 쓴 비율↓"), ("prec_all", "항목 정밀도(전체 46쌍)↑"),
        ("prec_chg", "항목 정밀도(변화 17쌍만)↑"), ("recall", "항목 재현율(정답 물체)↑")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="이름=real_reports/<dir>")
    ap.add_argument("--gen", default="ft_img")
    ap.add_argument("--masks", default="real_masks_blind")
    ap.add_argument("--out", default="results/vlm_real_compare_minarea.md")
    ap.add_argument("--title", default="실제 사진 리포트 항목 vs 정답 마스크: 초기 설정 vs 사후 수정(min_area)")
    a = ap.parse_args()
    res = []
    for spec in a.run:
        name, root = spec.split("=", 1)
        ma, rows = eval_run(root, a.masks, a.gen)
        res.append((name, ma, rows, summarize(rows)))
        with open(fresh(f"{root}/gt_overlap_{a.gen}.csv"), "x", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    md = [f"# {a.title}", "",
          f"생성: {time.strftime('%Y-%m-%d %H:%M')}. 리포트 `{a.gen}`(재학습 없음, 같은 어댑터), ChangeNet base, 정답 `{a.masks}`.",
          "**사후 수정**: min_area 0.0005는 실제 사진 결과(변화 없는 쌍에서 작은 오탐 조각이 항목으로 올라감)를 본 뒤 "
          "평가의 FP_AREA(0.05%)에 맞춘 값이다. 실제 세트로 고른 값이 아니라 미리 정해진 평가 기준에 맞춘 것이지만, "
          "변경 시점이 결과 확인 뒤이므로 분석으로만 해석한다.", "",
          "| 지표 | " + " | ".join(f"{n} (min_area {ma:g})" for n, ma, _, _ in res) + " |",
          "|---|" + "---|" * len(res)]
    for k, label in ROWS:
        cells = []
        for _, _, _, sm in res:
            a_, b_ = sm[k]
            cells.append(f"{sm['pct'](a_, b_):.1f}% ({a_}/{b_})")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("| 음성 쌍의 리포트 항목 수(합계, 모두 오탐) | " + " | ".join(f"{sm['neg_items'][0]}" for *_, sm in res) + " |")
    md += ["", "## 판정 규칙", "```", __doc__.split("판정 규칙", 1)[1].split("\n", 1)[1].strip(), "```",
           "", "쌍별 결과: `<run 폴더>/gt_overlap_<gen>.csv`"]
    out = fresh(a.out)
    with open(out, "x", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md)); print("->", out)


if __name__ == "__main__":
    main()
