#!/usr/bin/env python3
"""추가 평가(추론만, 학습 없음): 5모델 균등 앙상블·좌우 반전 TTA·임계값 운영점. 프로토콜: results/extra_protocol.md
python eval_extra.py
- 추론은 predict_change.py와 같다(긴 변 1024, bf16, mit-b2). 지표는 eval_real.py의 함수를 그대로 쓴다.
- 픽셀 지표에는 성분 거르기를 하지 않는다(기존 평가와 동일). '변화 없음'은 report_facts.build_facts(MIN_AREA 0.0005) n_detected == 0.
- 출력: results/ensemble_v1.md, results/operating_points.md, results/extra_eval_raw.json (이미 있으면 멈춤).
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
THRS = [0.2, 0.3, 0.5, 0.7]
MIN_AREA = 0.0005
OUTS = [Path("results/ensemble_v1.md"), Path("results/operating_points.md"), Path("results/extra_eval_raw.json")]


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

    pairs, masks = Path("real_pairs"), Path("real_masks_blind")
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

    # 설정 이름 -> (확률맵 만드는 방법, 임계값 목록)
    configs = {f"{m}": ("single", i, THRS) for i, m in enumerate(MODELS)}
    configs.update({f"{m}+tta": ("single_tta", i, [0.5]) for i, m in enumerate(MODELS)})
    configs["ens"] = ("ens", None, THRS)
    configs["ens+tta"] = ("ens_tta", None, [0.5])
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
                elif kind == "single_tta":
                    p = (P[i] + Pf[i]) / 2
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
                    rec = {"id": f"{tag}_{suffix}", "space": r["space"], "area": float(pw.mean()),
                           "none": facts["n_detected"] == 0, "n_detected": facts["n_detected"]}
                    if suffix == "A" and not bright:
                        iou, pr, rc, f1 = scores(pw, gt)
                        rec.update(kind="change", iou=iou, f1=f1)
                    else:
                        rec.update(kind="neg")
                    recs[f"{c}@{t}"].append(rec)
        print(f"{tag:16s} {time.time() - t1:6.0f}s", flush=True)
    t_inf = time.time() - t1

    def summarize(lst):
        ch = [x for x in lst if x["kind"] == "change"]; ng = [x for x in lst if x["kind"] == "neg"]
        f = lambda xs: float(np.mean(xs))
        return {"n_change": len(ch), "n_neg": len(ng), "IoU": f([x["iou"] for x in ch]), "F1_tol3": f([x["f1"] for x in ch]),
                "detect_rate": f([x["f1"] >= 0.5 for x in ch]), "FP_rate": f([x["area"] >= FP_AREA for x in ng]),
                "AUROC": auroc([x["area"] for x in ch], [x["area"] for x in ng]),
                "neg_none": int(sum(x["none"] for x in ng)), "change_none": int(sum(x["none"] for x in ch)),
                "r06_F1": f([x["f1"] for x in ch if x["space"] == "r06"]), "r07_F1": f([x["f1"] for x in ch if x["space"] == "r07"])}
    S = {k: summarize(v) for k, v in recs.items()}

    # 재현 점검: 단독(TTA 없음) @0.5 vs 기존 results/<m>.json
    chk = []
    for m in MODELS:
        old = json.load(open(f"results/{m}.json"))
        d = {k: S[f"{m}@0.5"][k] - old[k] for k in ("IoU", "F1_tol3", "detect_rate", "FP_rate", "AUROC")}
        chk.append((m, d))
    stamp = time.strftime("%Y-%m-%d %H:%M")
    pc = lambda v: f"{v*100:.0f}%"
    cnt = lambda v, n: f"{v*100:.0f}% ({round(v*n)}/{n})"

    def line(name, s):
        return (f"| {name} | {s['IoU']:.3f} | {s['F1_tol3']:.3f} | {cnt(s['detect_rate'], 17)} | {cnt(s['FP_rate'], 29)} | "
                f"{s['AUROC']:.3f} | {s['r06_F1']:.3f} | {s['r07_F1']:.3f} |")
    hdr = "| 구성 | IoU | F1(±3px) | detect | FP | AUROC | r06 F1 | r07 F1 |\n|---|---|---|---|---|---|---|---|"
    mean_of = lambda keys, k: float(np.mean([S[x][k] for x in keys]))
    sd_of = lambda keys, k: float(np.std([S[x][k] for x in keys], ddof=1))
    md = [f"# 평가 1: 5모델 앙상블·좌우 반전 TTA (실제 46쌍, 임계값 0.5)", "",
          f"작성 {stamp}. 프로토콜 `results/extra_protocol.md`(결과 전 고정). 학습 없음, 기존 체크포인트 추론만. 스크립트 `eval_extra.py`.", "",
          "## 결과", "", hdr,
          line("(a) 5모델 균등 앙상블", S["ens@0.5"]), line("(b) (a) + 좌우 반전 TTA", S["ens+tta@0.5"])]
    md += [line(f"(c) {m} + TTA", S[f"{m}+tta@0.5"]) for m in MODELS]
    md += [line(f"단독 {m} (TTA 없음, 기준)", S[f"{m}@0.5"]) for m in MODELS]
    for lab, keys in (("단독 5개 평균", [f"{m}@0.5" for m in MODELS]), ("단독+TTA 5개 평균", [f"{m}+tta@0.5" for m in MODELS])):
        md.append(f"| {lab} (±표준편차) | {mean_of(keys,'IoU'):.3f}±{sd_of(keys,'IoU'):.3f} | {mean_of(keys,'F1_tol3'):.3f}±{sd_of(keys,'F1_tol3'):.3f} | "
                  f"{pc(mean_of(keys,'detect_rate'))}±{pc(sd_of(keys,'detect_rate'))} | {pc(mean_of(keys,'FP_rate'))}±{pc(sd_of(keys,'FP_rate'))} | "
                  f"{mean_of(keys,'AUROC'):.3f}±{sd_of(keys,'AUROC'):.3f} | {mean_of(keys,'r06_F1'):.3f} | {mean_of(keys,'r07_F1'):.3f} |")
    md += ["", "## 재현 점검 (단독, TTA 없음, 같은 코드로 다시 계산 − 기존 results/<모델>.json)", "",
           "| 모델 | ΔIoU | ΔF1 | Δdetect | ΔFP | ΔAUROC |", "|---|---|---|---|---|---|"]
    md += [f"| {m} | {d['IoU']:+.4f} | {d['F1_tol3']:+.4f} | {d['detect_rate']*100:+.0f}%p | {d['FP_rate']*100:+.0f}%p | {d['AUROC']:+.4f} |" for m, d in chk]
    md += ["", "## 주의", "- 실제 세트는 변화 17 + 음성 29쌍뿐이다. 장면 하나가 detect를 약 6%p, FP를 약 3%p 움직이므로 작은 차이는 주장하지 않는다.",
           "- 앙상블·TTA는 사후 분석이다. 최종 모델 선택(합성 val 기준 base)은 바꾸지 않는다.",
           f"- 소요: 모델 5개 로드 {t_load:.0f}s, 추론+지표 {t_inf:.0f}s (RTX 3060 Ti)."]
    op = ["# 평가 2: 운영점 (임계값별, 실제 46쌍)", "",
          f"작성 {stamp}. 프로토콜 `results/extra_protocol.md`. detect = F1 ≥ 0.5 장면 비율(변화 17쌍, 재현율에 해당), FP = 음성 29쌍 중 예측 면적 ≥ 0.05% 비율, "
          "F1 = ±3px F1 평균(변화 17쌍), '변화 없음' = build_facts(min-area 0.05%) 성분 0개(사후 수정 리포트와 같은 판정).",
          "base~base5 평균은 5개 모델 각각의 지표를 산술평균한 것(앙상블 아님).", "",
          "| 임계값 | 구성 | detect | FP | F1(±3px) | 음성 29쌍 중 '변화 없음' | 변화 17쌍 중 '변화 없음'(놓침) |", "|---|---|---|---|---|---|---|"]
    for t in THRS:
        s = S[f"ens@{t}"]
        op.append(f"| {t} | 5모델 앙상블 | {cnt(s['detect_rate'],17)} | {cnt(s['FP_rate'],29)} | {s['F1_tol3']:.3f} | {s['neg_none']}/29 | {s['change_none']}/17 |")
        keys = [f"{m}@{t}" for m in MODELS]
        nn = [S[k]["neg_none"] for k in keys]; cn = [S[k]["change_none"] for k in keys]
        op.append(f"| {t} | base~base5 평균 | {pc(mean_of(keys,'detect_rate'))} ± {pc(sd_of(keys,'detect_rate'))} | "
                  f"{pc(mean_of(keys,'FP_rate'))} ± {pc(sd_of(keys,'FP_rate'))} | {mean_of(keys,'F1_tol3'):.3f} ± {sd_of(keys,'F1_tol3'):.3f} | "
                  f"{np.mean(nn):.1f}/29 (범위 {min(nn)}~{max(nn)}) | {np.mean(cn):.1f}/17 (범위 {min(cn)}~{max(cn)}) |")
    op += ["", "- 임계값을 고르는 근거로 쓰지 않는다(실제 세트 튜닝 금지). 정밀도·재현율 맞교환을 보여 주는 분석용 표다.",
           "- 픽셀 FP(면적 ≥ 0.05%)와 '변화 없음'(성분 하나라도 ≥ 0.05%이면 항목 생성)은 기준이 달라 29에서 FP 수를 뺀 값과 다를 수 있다."]
    open(OUTS[0], "x", encoding="utf-8").write("\n".join(md) + "\n")
    open(OUTS[1], "x", encoding="utf-8").write("\n".join(op) + "\n")
    json.dump({"protocol": "results/extra_protocol.md", "summary": S, "per_pair": recs, "repro_check": dict(chk),
               "sec_load": t_load, "sec_infer": t_inf}, open(OUTS[2], "x", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md)); print(); print("\n".join(op))


if __name__ == "__main__":
    main()
