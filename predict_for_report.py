#!/usr/bin/env python3
"""실제 사진 끝에서 끝까지: 사진 쌍 -> ChangeNet 클래스 인덱스 마스크 + 성분별 평균 확신도 -> facts(JSON) -> VLM 리포트.
두 가상환경을 나눠 쓴다: facts 단계는 .venv(ChangeNet), report 단계는 .venv-vlm(Qwen).
  python predict_for_report.py --stage all                # 두 단계를 각 가상환경으로 차례로 실행
  .venv/bin/python predict_for_report.py --stage facts
  .venv-vlm/bin/python predict_for_report.py --stage report
출력(<out>): masks/<id>.png(0=배경, 1~5=유형), overlay/<id>.jpg, facts.jsonl, ft_img_real.jsonl(리포트), reports.md
id = <space>_<scene>_A(before->after) / _B(before->same). kind: change(나뭇가지·휴지) / brightness(밝기) / same.
확신도 = 성분 안의 변화 확률(1 - p_배경) 평균. 유형 = 변화 화소에서 p_1..p_5 중 최대.
--min-area: 사실 추출 때 버리는 성분 크기(전체 면적 대비). 기본 0.0005 = eval_real.py의 FP_AREA(0.05%).
  [사후 수정, 11/29] 처음(야간 작업)에는 report_facts.MIN_AREA(0.00005)를 그대로 써서, 변화 없는 쌍 17/23에서
  아주 작은 오탐 조각이 리포트 항목으로 올라갔다. 실제 사진 결과를 본 뒤 평가에 이미 있던 기준으로 맞춘 것이다.
  report_facts.py의 상수는 학습 데이터 생성에 쓰이므로 파일은 바꾸지 않고, 이 프로세스 안에서만 값을 바꾼다.
  초기 설정 재현: --min-area 0.00005 --out real_reports/base --summary results/vlm_real_summary.md
"""
import argparse, csv, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stage_facts(a):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    import report_facts
    from report_facts import build_facts, components, draw_overlay
    from train_change import ChangeNet, pad32, read_rgb, to_tensor

    out = Path(a.out)
    facts_p = out / "facts.jsonl"
    if facts_p.exists():
        cfg_p = out / "facts_config.json"
        old = json.load(open(cfg_p)).get("min_area", 0.00005) if cfg_p.exists() else None   # 초기 실행 설정에는 키가 없음
        if old is not None and abs(old - a.min_area) > 1e-12:
            sys.exit(f"{facts_p}는 min_area={old}로 만든 결과인데 지금 --min-area={a.min_area}입니다. --out을 바꾸세요.")
        print("facts 이미 있음, 건너뜀:", facts_p); return
    report_facts.MIN_AREA = a.min_area                                # 파일은 그대로, 이 프로세스에서만
    (out / "masks").mkdir(parents=True, exist_ok=True); (out / "overlay").mkdir(exist_ok=True)
    dev = torch.device("cuda")
    model = ChangeNet(a.backbone, pretrained=True)
    sd = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.to(dev).eval()
    pairs = Path(a.pairs)
    rows = [r for r in csv.DictReader(open(pairs / "pairs.csv", encoding="utf-8-sig")) if r["after"]]

    def fit(im):
        s = a.size / max(im.shape[:2])
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im

    recs = []
    for r in rows:
        before = read_rgb(pairs / r["before"])
        for suffix, key in (("A", "after"), ("B", "same")):
            other = fit(read_rgb(pairs / r[key]))
            b = cv2.resize(fit(before), (other.shape[1], other.shape[0]))
            h, w = other.shape[:2]
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lg = model(pad32(to_tensor(b)[None].to(dev)), pad32(to_tensor(other)[None].to(dev)))
            p = F.softmax(lg.float(), 1)[0, :, :h, :w].cpu().numpy()
            pfg = 1 - p[0]
            idx = np.where(pfg > a.thr, p[1:].argmax(0) + 1, 0).astype(np.uint8)
            comps = components(idx)                                   # build_facts와 같은 순서(면적 큰 순)
            confs = [float(pfg[c["mask"]].mean()) for c in comps]
            facts, used = build_facts(idx, r["surface"], confs)
            rid = f"{r['space']}_{r['scene']}_{suffix}"
            cv2.imwrite(str(out / "masks" / f"{rid}.png"), idx)
            ov = draw_overlay(other, idx, used)
            cv2.imwrite(str(out / "overlay" / f"{rid}.jpg"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            kind = "same" if suffix == "B" else ("brightness" if "밝기" in r["memo"] else "change")
            recs.append({"id": rid, "space": r["space"], "scene": r["scene"], "pair": suffix, "kind": kind, "memo": r["memo"],
                         "surface": r["surface"], "image": f"overlay/{rid}.jpg", "facts": facts,
                         "pred_area_pct": round(float((idx > 0).mean() * 100), 3)})
            print(f"{rid:20s} {kind:10s} 성분 {facts['n_detected']} 면적 {recs[-1]['pred_area_pct']}%", flush=True)
    with open(facts_p, "x", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(vars(a), open(out / "facts_config.json", "w"), ensure_ascii=False, indent=1)
    print("->", facts_p)


def stage_report(a):
    out = Path(a.out)
    py = sys.executable
    name = f"ft_{a.cond}"
    cmd = [py, str(HERE / "eval_vlm.py"), "--method", "ft", "--cond", a.cond, "--adapter", a.adapter, "--name", name,
           "--split", "real", "--data", str(out / "facts.jsonl"), "--root", str(out), "--outdir", str(out)]
    subprocess.run(cmd, check=True, cwd=HERE)
    gen_p = out / f"{name}_real.jsonl"
    subprocess.run([py, str(HERE / "vlm_metrics.py"), "--gt", str(out / "facts.jsonl"), "--gen", f"{name}={gen_p}",
                    "--groups", "kind,pair,space", "--logdir", str(out), "--out", a.summary,
                    "--title", f"실제 사진 리포트: ChangeNet facts 대비 사실 일관성 (정답 라벨 대비 정확도 아님), min_area {a.min_area}"
                    + (" [사후 수정: 실제 결과를 본 뒤 평가의 FP_AREA에 맞춤]" if abs(a.min_area - 0.00005) > 1e-12 else " [초기 설정]")],
                   check=True, cwd=HERE)
    from vlm_common import read_jsonl
    facts = {r["id"]: r for r in read_jsonl(out / "facts.jsonl")}
    md_p = out / "reports.md"
    if not md_p.exists():
        with open(md_p, "x", encoding="utf-8") as f:
            f.write(f"# 실제 사진 리포트 ({name}, ChangeNet {a.ckpt}, thr {a.thr}, min_area {a.min_area})\n\n")
            for g in read_jsonl(gen_p):
                r = facts[g["id"]]
                f.write(f"## {g['id']} ({r['kind']}, {r['memo']})\n\n![]({r['image']})\n\n"
                        f"facts: `{json.dumps(r['facts'], ensure_ascii=False)}`\n\n```\n{g['gen']}\n```\n\n")
    print("->", md_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "facts", "report"], default="all")
    ap.add_argument("--ckpt", default="ckpt/base_best.pt")
    ap.add_argument("--out", default="real_reports/base_minarea")
    ap.add_argument("--pairs", default="real_pairs")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--min-area", type=float, default=0.0005, help="성분 최소 면적 비율 (기본 = 평가 FP_AREA 0.05%%)")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--cond", choices=["img", "json"], default="img")
    ap.add_argument("--adapter", default="ckpt_vlm/ft_img/best")
    ap.add_argument("--summary", default="results/vlm_real_summary_minarea.md")
    a = ap.parse_args()
    os.chdir(HERE)
    if a.stage == "all":
        base, skip = [], False
        for x in sys.argv[1:]:
            if skip:
                skip = False; continue
            if x == "--stage":
                skip = True; continue
            if x.startswith("--stage="):
                continue
            base.append(x)
        subprocess.run([str(HERE / ".venv/bin/python"), __file__, "--stage", "facts", *base], check=True)
        subprocess.run([str(HERE / ".venv-vlm/bin/python"), __file__, "--stage", "report", *base], check=True)
    elif a.stage == "facts":
        stage_facts(a)
    else:
        stage_report(a)


if __name__ == "__main__":
    main()
