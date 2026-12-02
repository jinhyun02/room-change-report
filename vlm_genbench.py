"""생성 속도 시험: use_cache + 배치 크기별 시간/메모리 (제로샷 base 모델, val 16건).
사용: .venv-vlm/bin/python vlm_genbench.py --out logs/vlm_genbench.md
"""
import argparse, os, time
import torch
from vlm_common import build_messages, generate_batch, load_img, load_model, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="logs/vlm_genbench.md")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--bs", default="1,4,8")
a = ap.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"{a.out} 이미 존재 — 덮어쓰지 않음")

model, proc = load_model()
train = read_jsonl("report_data/train.jsonl")
lens = [len(proc.tokenizer(r["report"] + "<|im_end|>")["input_ids"]) for r in train]
max_len = max(lens)
val = read_jsonl("report_data/val.jsonl")
val = sorted(val, key=lambda r: -r["facts"]["n_listed"])[:a.n]     # 항목 많은 것 = 긴 출력
rows = []
for cond in ("img", "json"):
    for bs in [int(x) for x in a.bs.split(",")]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ntok, trunc = 0, 0
        torch.cuda.synchronize(); t = time.time()
        for i in range(0, len(val), bs):
            ch = val[i:i + bs]
            imgs = [load_img(os.path.join("report_data", r["image"])) if cond == "img" else None for r in ch]
            msgs = [build_messages(r["facts"], im, cond, zeroshot=True) for r, im in zip(ch, imgs)]
            texts, tr, _ = generate_batch(model, proc, msgs, imgs, max_len + 8)
            ntok += sum(len(proc.tokenizer(x)["input_ids"]) for x in texts); trunc += sum(tr)
        torch.cuda.synchronize(); dt = time.time() - t
        rows.append((cond, bs, dt / len(val), ntok / dt, torch.cuda.max_memory_allocated() / 2**30, trunc))
        print(rows[-1], flush=True)
md = [f"# 생성 속도 시험 ({time.strftime('%Y-%m-%d %H:%M')})", "",
      f"- 제로샷 base(4bit), greedy, use_cache=True, val에서 항목 많은 {len(val)}건, 형식 설명 포함 프롬프트",
      f"- 학습 정답 리포트 최장 {max_len} 토큰(im_end 포함, 평균 {sum(lens)/len(lens):.0f}) → max_new_tokens = {max_len + 8}", "",
      "| 조건 | 배치 | 건당 시간(s) | 생성 토큰/s | 최대 메모리(GB) | 잘림 |", "|---|---|---|---|---|---|"]
md += [f"| {c} | {b} | {s:.2f} | {tps:.0f} | {m:.2f} | {tr} |" for c, b, s, tps, m, tr in rows]
open(a.out, "x").write("\n".join(md) + "\n")
print("\n".join(md))
