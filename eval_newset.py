#!/usr/bin/env python3
"""새 장면 세트(newset) 평가(추론만, 학습 없음). eval_extra.py 복사본. 프로토콜: results/newset_protocol.md
python eval_newset.py
- 입력: real_pairs_extra / real_masks_extra (기존 46쌍과 합치지 않음).
- 추론·지표는 eval_extra.py와 같다(긴 변 1024, bf16, mit-b2, eval_real.py 함수). 임계값 0.5만.
- 구성: base 단독, base~base5 각각(mean±sd), 5모델 softmax 평균 앙상블, 앙상블+좌우 반전 TTA.
- '변화 없음'은 report_facts.build_facts(MIN_AREA 0.0005) n_detected == 0.
- 출력: results/newset_v1.md, results/newset_raw.json (이미 있으면 멈춤).
"""
import argparse, csv, json, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import report_facts
from report_facts import build_facts
from eval_real import to_work, scores, auroc, FP_AREA, rd
from train_change import ChangeNet, pad32, read_rgb, to_tensor

MODELS = ["base", "base2", "base3", "base4", "base5"]
THRS = [0.5]
MIN_AREA = 0.0005
PAIRS, MASKS = Path("real_pairs_extra"), Path("real_masks_extra")
OUTS = [Path("results/newset_v1.md"), Path("results/newset_raw.json")]


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for p in OUTS:
        if p.exists():
            raise SystemExit(f"{p} 이미 있음 -> 덮어쓰지 않고 멈춤")
    ck = [Path(f"ckpt/{m}_best.pt") for m in MODELS]
    miss = [str(p) for p in ck if not p.exists()]
    if miss:
        raise SystemExit(f"체크포인트 없음 -> 멈춤: {miss}")
    report_facts.MIN_AREA = MIN_AREA                     # 이 프로세스 안에서만(사후 수정과 동일)
    t0 = time.time()
    dev = torch.device("cuda")
    nets = []
    for p in ck:
        m = ChangeNet("nvidia/mit-b2", pretrained=True)
        sd = torch.load(p, map_location="cpu")
        m.load_state_dict(sd["model"] if "model" in sd else sd)
        nets.append(m.to(dev).eval())
    t_load = time.time() - t0

    pairs, masks = PAIRS, MASKS
    rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]

    def fit(im):
        s = 1024 / max(im.shape[:2])
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im

    @torch.no_grad()
    def softmax(net, a, b):
        h, w = a.shape[:2]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg = net(pad32(to_tensor(a)[None].to(dev)), pad32(to_tensor(b)[None].to(dev)))
        return F.softmax(lg.float(), 1)[0, :, :h, :w].cpu().numpy()

    configs = {f"{m}": ("single", i, THRS) for i, m in enumerate(MODELS)}
    configs["ens"] = ("ens", None, THRS)
    configs["ens+tta"] = ("ens_tta", None, THRS)
    recs = {f"{c}@{t}": [] for c, (_, _, ts) in configs.items() for t in ts}
    t1 = time.time()
    for r in rows:
        tag = f"{r['space']}_{r['scene']}"
        bright = "밝기" in r["memo"]
        gt_raw = rd(masks / f"{tag}.png")
        gt = to_work(gt_raw)
        before = read_rgb(pairs / r["before"])
        for suffix, key in (("A", "after"), ("B", "same")):
            other_full = read_rgb(pairs / r[key])
            other = fit(other_full)
            b = cv2.resize(fit(before), (other.shape[1], other.shape[0]))
            P = [softmax(n, b, other) for n in nets]
            Pf = [softmax(n, b[:, ::-1].copy(), other[:, ::-1].copy())[:, :, ::-1] for n in nets]
            for c, (kind, i, ts) in configs.items():
                if kind == "single":
                    p = P[i]
                elif kind == "ens":
                    p = sum(P) / len(P)
                else:
                    p = (sum(P) + sum(Pf)) / (2 * len(P))
                pfg = 1 - p[0]
                for t in ts:
                    m = ((pfg > t).astype(np.uint8) * 255)
                    m = cv2.resize(m, (other_full.shape[1], other_full.shape[0]), interpolation=cv2.INTER_NEAREST)
                    pw = to_work(m, gt_raw.shape)                         # eval_real.py와 같은 경로
                    idx = np.where(pfg > t, p[1:].argmax(0) + 1, 0).astype(np.uint8)
                    facts, _ = build_facts(idx, r["surface"])
                    rec = {"id": f"{tag}_{suffix}", "space": r["space"], "memo": r["memo"], "area": float(pw.mean()),
                           "none": facts["n_detected"] == 0, "n_detected": facts["n_detected"]}
                    if suffix == "A" and not bright:
                        iou, pr, rc, f1 = scores(pw, gt)
                        rec.update(kind="change", iou=iou, f1=f1)
                    else:
                        rec.update(kind="neg", neg_type="bright_A" if suffix == "A" else "same_B")
                    recs[f"{c}@{t}"].append(rec)
        print(f"{tag:18s} {time.time() - t1:6.0f}s", flush=True)
    t_inf = time.time() - t1

    def summarize(lst):
        ch = [x for x in lst if x["kind"] == "change"]; ng = [x for x in lst if x["kind"] == "neg"]
        f = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
        return {"n_change": len(ch), "n_neg": len(ng), "IoU": f([x["iou"] for x in ch]), "F1_tol3": f([x["f1"] for x in ch]),
                "detect_n": int(sum(x["f1"] >= 0.5 for x in ch)), "FP_n": int(sum(x["area"] >= FP_AREA for x in ng)),
                "detect_rate": f([x["f1"] >= 0.5 for x in ch]), "FP_rate": f([x["area"] >= FP_AREA for x in ng]),
                "AUROC": auroc([x["area"] for x in ch], [x["area"] for x in ng]),
                "neg_none": int(sum(x["none"] for x in ng)), "change_none": int(sum(x["none"] for x in ch)),
                "r08_F1": f([x["f1"] for x in ch if x["space"] == "r08"]), "r09_F1": f([x["f1"] for x in ch if x["space"] == "r09"])}
    S = {k: summarize(v) for k, v in recs.items()}
    singles = [f"{m}@0.5" for m in MODELS]
    NC, NN = S["base@0.5"]["n_change"], S["base@0.5"]["n_neg"]
    stamp = time.strftime("%Y-%m-%d %H:%M")
    mean_of = lambda keys, k: float(np.mean([S[x][k] for x in keys]))
    sd_of = lambda keys, k: float(np.std([S[x][k] for x in keys], ddof=1))

    hdr = (f"| 구성 | IoU | F1(±3px) | detect (/{NC}) | FP (/{NN}) | AUROC | 음성 '변화 없음' (/{NN}) | 변화 '변화 없음'=놓침 (/{NC}) | r08 F1 | r09 F1 |\n"
           "|---|---|---|---|---|---|---|---|---|---|")
    def line(name, s):
        return (f"| {name} | {s['IoU']:.3f} | {s['F1_tol3']:.3f} | {s['detect_n']}/{NC} | {s['FP_n']}/{NN} | {s['AUROC']:.3f} | "
                f"{s['neg_none']}/{NN} | {s['change_none']}/{NC} | {s['r08_F1']:.3f} | {s['r09_F1']:.3f} |")
    ms = lambda k, fmt="{:.3f}": f"{fmt.format(mean_of(singles, k))}±{fmt.format(sd_of(singles, k))}"
    md = ["# 새 장면 세트(newset) 평가 v1 — r08 강의실 / r09 야외", "",
          f"작성 {stamp}. 프로토콜 `results/newset_protocol.md`(결과 전 고정). 스크립트 `eval_newset.py`(eval_extra.py 복사, 입력 경로만 변경). "
          "학습·튜닝 없음, 임계값 0.5, 리포트 min-area 0.05%. **기존 46쌍과 합산하지 않은 별도 세트.**", "",
          f"쌍: 변화 {NC}(각 장면 A), 음성 {NN} = same B {NN - 2} + 밝기 장면 A 2. 중복 입력 없음.", "",
          "## 1. 설정별 요약", "", hdr, line("base (최종 선택 모델)", S["base@0.5"])]
    md += [line(f"단독 {m}", S[f"{m}@0.5"]) for m in MODELS[1:]]
    md.append(f"| base~base5 mean±sd(n-1) | {ms('IoU')} | {ms('F1_tol3')} | {ms('detect_n', '{:.1f}')} | {ms('FP_n', '{:.1f}')} | {ms('AUROC')} | "
              f"{ms('neg_none', '{:.1f}')} | {ms('change_none', '{:.1f}')} | {ms('r08_F1')} | {ms('r09_F1')} |")
    md += [line("5모델 앙상블(softmax 평균)", S["ens@0.5"]), line("앙상블 + 좌우 반전 TTA", S["ens+tta@0.5"])]

    cfg_cols = MODELS + ["ens", "ens+tta"]
    by = {c: {x["id"]: x for x in recs[f"{c}@0.5"]} for c in cfg_cols}
    ch_ids = [x["id"] for x in recs["base@0.5"] if x["kind"] == "change"]
    ng_ids = [x["id"] for x in recs["base@0.5"] if x["kind"] == "neg"]
    md += ["", "## 2. 장면별 — 변화 쌍 (F1 ±3px / IoU, 굵은 표시 없음, ✓ = F1 ≥ 0.5)", "",
           "| 쌍 | 대용물(memo) | GT 면적% | " + " | ".join(cfg_cols) + " | 5개 F1 평균 | 예측 면적%(base) | '변화 없음'(base) |",
           "|---|---|---|" + "---|" * len(cfg_cols) + "---|---|---|"]
    gt_area = {}
    for r in rows:
        tag = f"{r['space']}_{r['scene']}"
        gt_area[f"{tag}_A"] = float((rd(MASKS / f"{tag}.png") > 127).mean())
    for i in ch_ids:
        cells = [f"{by[c][i]['f1']:.3f}/{by[c][i]['iou']:.3f}{' ✓' if by[c][i]['f1'] >= 0.5 else ''}" for c in cfg_cols]
        m5 = np.mean([by[c][i]["f1"] for c in MODELS])
        md.append(f"| {i} | {by['base'][i]['memo']} | {gt_area[i]*100:.3f} | " + " | ".join(cells) +
                  f" | {m5:.3f} | {by['base'][i]['area']*100:.3f} | {'예' if by['base'][i]['none'] else '아니오'} |")
    md += ["", f"## 3. 밝기·정상(음성) 쌍 — 예측 면적% (FP = ≥ {FP_AREA*100:.2f}% 이면 *, '변화 없음'이면 ∅)", "",
           "| 쌍 | 종류 | " + " | ".join(cfg_cols) + " |", "|---|---|" + "---|" * len(cfg_cols)]
    for i in ng_ids:
        cells = [f"{by[c][i]['area']*100:.3f}{' *' if by[c][i]['area'] >= FP_AREA else ''}{' ∅' if by[c][i]['none'] else ''}" for c in cfg_cols]
        kind = "밝기 A" if by["base"][i]["neg_type"] == "bright_A" else "same B"
        md.append(f"| {i} | {kind} | " + " | ".join(cells) + " |")
    md += ["", "| 구성 | FP 밝기 A (/2) | FP same B (/" + str(NN - 2) + ") | '변화 없음' 밝기 A | '변화 없음' same B |", "|---|---|---|---|---|"]
    for c in cfg_cols:
        L = recs[f"{c}@0.5"]
        bA = [x for x in L if x["kind"] == "neg" and x["neg_type"] == "bright_A"]; sB = [x for x in L if x["kind"] == "neg" and x["neg_type"] == "same_B"]
        md.append(f"| {c} | {sum(x['area'] >= FP_AREA for x in bA)} | {sum(x['area'] >= FP_AREA for x in sB)} | "
                  f"{sum(x['none'] for x in bA)} | {sum(x['none'] for x in sB)} |")

    memos = sorted({by["base"][i]["memo"] for i in ch_ids})
    md += ["", "## 4. 대용물 종류별(memo 기준, 변화 쌍) — F1 평균 / detect", "",
           "| 대용물 | 장면 수 | base | base~base5 평균 F1 | 5개 모델 detect 합 (/5×장면) | 앙상블 | 앙상블+TTA |", "|---|---|---|---|---|---|---|"]
    for mm in memos:
        ids = [i for i in ch_ids if by["base"][i]["memo"] == mm]
        g = lambda c: f"{np.mean([by[c][i]['f1'] for i in ids]):.3f} ({sum(by[c][i]['f1'] >= 0.5 for i in ids)}/{len(ids)})"
        d5 = sum(by[c][i]["f1"] >= 0.5 for c in MODELS for i in ids)
        md.append(f"| {mm} | {len(ids)} | {g('base')} | {np.mean([by[c][i]['f1'] for c in MODELS for i in ids]):.3f} | {d5}/{5*len(ids)} | {g('ens')} | {g('ens+tta')} |")

    md += ["", "## 5. 한계", "",
           f"- 표본: 변화 {NC}장면, 음성 {NN}쌍(밝기 A 2 + same B {NN-2}). 장면 하나가 detect를 12.5%p, FP를 약 8%p 움직인다. "
           "기술 통계로만 보고하며 구성 간 차이·기존 46쌍과의 차이에 대해 유의성이나 우열을 주장하지 않는다.",
           "- 대용물(커피 가루, 휴지, 포스트잇, 보드마커, 테이프, 물)은 실제 시설 훼손이 아닌 proxy다. 긁힘·곰팡이·찍힘 같은 실제 훼손 유형은 없다.",
           "- 촬영 조건: 휴대폰 촬영 후 카카오톡 '원본'으로 전송한 파일. r08 강의실(실내), r09 야외. "
           "r08_wall_01·r08_wall_03은 before/same(4032×3024)과 after(5712×4284)의 해상도가 다르다(비율 같음, 코드에서 리사이즈).",
           "- 라벨: SAM 등 사전 라벨 없이 수동 작성, 라벨러 1명. 사람 간 일치도는 측정하지 않았다.",
           "- 장소 r08·r09는 학습(r01~r05)·val(r06)·기존 test(r07) 어디에도 없는 새 공간이다.",
           "- 앙상블·TTA는 사후 분석이며 최종 모델 선택(base)을 바꾸지 않는다. 임계값·min-area는 고정값이고 이 결과로 바꾸지 않는다.",
           "- pairs.csv의 `has_change`는 밝기 장면도 1로 적혀 있으나 판정은 eval_extra.py와 같이 memo의 '밝기'로 했다.",
           f"- 소요: 모델 5개 로드 {t_load:.0f}s, 추론+지표 {t_inf:.0f}s (RTX 3060 Ti)."]
    open(OUTS[0], "x", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump({"protocol": "results/newset_protocol.md", "pairs": str(PAIRS), "masks": str(MASKS), "thr": 0.5, "min_area": MIN_AREA,
               "summary": S, "mean_sd_single": {k: [mean_of(singles, k), sd_of(singles, k)] for k in
                                                ("IoU", "F1_tol3", "detect_n", "FP_n", "AUROC", "neg_none", "change_none")},
               "gt_area": gt_area, "per_pair": recs, "sec_load": t_load, "sec_infer": t_inf},
              open(OUTS[1], "x", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
