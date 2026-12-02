"""리포트 생성(평가용). 결과는 jsonl에 배치 단위로 이어 쓰므로 중단돼도 재개된다.
method: template(생성 없이 render_report) | zeroshot(base + 형식 설명/예시) | ft(LoRA 어댑터)
사용:
  .venv-vlm/bin/python eval_vlm.py --method template --name template --split test
  .venv-vlm/bin/python eval_vlm.py --method zeroshot --cond img --name zeroshot_img --split test
  .venv-vlm/bin/python eval_vlm.py --method ft --cond img --adapter ckpt_vlm/ft_img/best --name ft_img --split test
입력 파일 지정(실제 사진): --data real_reports/base/facts.jsonl --root real_reports/base
"""
import argparse, json, os, time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--method", choices=["template", "zeroshot", "ft"], required=True)
ap.add_argument("--cond", choices=["img", "json"], default="img")
ap.add_argument("--adapter")
ap.add_argument("--name", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--data", help="facts/image가 있는 jsonl (기본 report_data/<split>.jsonl)")
ap.add_argument("--root", default="report_data", help="image 경로의 기준 폴더")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--max_new", type=int, default=0, help="0이면 학습 정답 최장 토큰 + 8")
ap.add_argument("--outdir", default="logs/vlm_gen")
a = ap.parse_args()

from vlm_common import build_messages, load_img, read_jsonl

data_p = a.data or f"report_data/{a.split}.jsonl"
rows = read_jsonl(data_p)
os.makedirs(a.outdir, exist_ok=True)
out_p = os.path.join(a.outdir, f"{a.name}_{a.split}.jsonl")
done_p = out_p + ".done"
if os.path.exists(done_p):
    print("이미 완료:", out_p); raise SystemExit(0)
done_ids = {r["id"] for r in read_jsonl(out_p)} if os.path.exists(out_p) else set()
todo = [r for r in rows if r["id"] not in done_ids]
print(f"{a.name}: {len(rows)}건 중 {len(todo)}건 남음", flush=True)


def write(recs):
    with open(out_p, "a", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


t0 = time.time()
meta = {"method": a.method, "cond": a.cond if a.method != "template" else "-", "adapter": a.adapter, "data": data_p}
if a.method == "template":
    from report_facts import render_report
    rng = np.random.default_rng(0)
    write([{"id": r["id"], "gen": render_report(r["facts"], rng), "truncated": False, **meta} for r in todo])
else:
    import torch
    from vlm_common import generate_batch, load_model
    if a.method == "ft" and not a.adapter:
        raise SystemExit("--adapter 필요")
    model, proc = load_model(adapter=a.adapter if a.method == "ft" else None)
    max_new = a.max_new
    if not max_new:
        tr = read_jsonl("report_data/train.jsonl")
        max_new = max(len(proc.tokenizer(r["report"] + "<|im_end|>")["input_ids"]) for r in tr) + 8
    meta["max_new_tokens"] = max_new
    prompt_p = os.path.join(a.outdir, f"prompt_{a.name}.txt")
    zs = a.method == "zeroshot"
    for i in range(0, len(todo), a.bs):
        ch = todo[i:i + a.bs]
        imgs = [load_img(os.path.join(a.root, r["image"])) if a.cond == "img" else None for r in ch]
        msgs = [build_messages(r["facts"], im, a.cond, zeroshot=zs) for r, im in zip(ch, imgs)]
        texts, trunc, prompts = generate_batch(model, proc, msgs, imgs, max_new)
        if not os.path.exists(prompt_p):
            with open(prompt_p, "x", encoding="utf-8") as f:
                f.write(f"# {a.name} 프롬프트 예시 (id={ch[0]['id']}, max_new_tokens={max_new}, greedy)\n")
                f.write(prompts[0].replace(proc.tokenizer.pad_token, ""))
        write([{"id": r["id"], "gen": t, "truncated": tr, **meta} for r, t, tr in zip(ch, texts, trunc)])
        print(f"  {i+len(ch)}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
open(done_p, "w").write(json.dumps({"n": len(rows), "sec": round(time.time() - t0, 1)}))
print("완료", out_p, f"{time.time()-t0:.0f}s")
