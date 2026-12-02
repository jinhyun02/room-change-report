"""Qwen3-VL-2B 4bit QLoRA 리포트 생성 학습 (.venv-vlm).
- 손실은 리포트(답변) 토큰에만. 시스템·사용자 프롬프트·이미지 토큰은 -100.
- 체크포인트 선택은 합성 val 손실로만 (test는 이 스크립트에서 읽지 않는다).
- 재개: <out>/last/state.pt 가 있으면 그 지점부터 이어서. 끝나면 <out>/done.json.
사용: .venv-vlm/bin/python train_vlm.py --cond img --out ckpt_vlm/ft_img --epochs 3 --seed 0
"""
import argparse, csv, json, math, os, random, shutil, time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from vlm_common import build_messages, load_img, load_model, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--cond", choices=["img", "json"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--accum", type=int, default=4, help="gradient accumulation (batch 1)")
ap.add_argument("--evals_per_epoch", type=int, default=4)
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--limit_val", type=int, default=0, help="시험용: val 앞 N개만 (0=전체)")
ap.add_argument("--stop_after", type=int, default=0, help="시험용: N step에서 중단(재개 테스트)")
a = ap.parse_args()

if os.path.exists(os.path.join(a.out, "done.json")):
    print("이미 완료됨:", a.out); raise SystemExit(0)
os.makedirs(a.out, exist_ok=True)
cfg_p = os.path.join(a.out, "config.json")
cfg = {k: v for k, v in vars(a).items() if k != "stop_after"}
if os.path.exists(cfg_p):
    old = json.load(open(cfg_p))
    diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
    if diff:
        raise SystemExit(f"기존 설정과 다름 — 재개 거부: {diff}")
else:
    json.dump(cfg, open(cfg_p, "w"), ensure_ascii=False, indent=1)

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
train = read_jsonl("report_data/train.jsonl")
val = read_jsonl("report_data/val.jsonl")
if a.limit_val:
    val = val[:a.limit_val]

model, proc = load_model(for_training=True)
proc.tokenizer.padding_side = "right"
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r"model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
steps_per_epoch = math.ceil(len(train) / a.accum)
total = steps_per_epoch * a.epochs
warm = max(1, int(total * a.warmup))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))


def encode(r):
    img = load_img(os.path.join("report_data", r["image"])) if a.cond == "img" else None
    msgs = build_messages(r["facts"], img, a.cond)
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = prompt + r["report"] + "<|im_end|>\n"
    imgs = [img] if img is not None else None
    enc = proc(text=[full], images=imgs, return_tensors="pt")
    plen = proc(text=[prompt], images=imgs, return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :plen] = -100                                  # 프롬프트(이미지 토큰 포함) 마스킹
    assert (labels != -100).sum() > 0
    enc["labels"] = labels
    return {k: v.to(0) for k, v in enc.items()}


@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0
    for r in val:
        b = encode(r)
        ntok = int((b["labels"][:, 1:] != -100).sum())
        tot += model(**b).loss.item() * ntok; n += ntok
    model.train()
    return tot / n


# 에폭별 순서는 seed로 고정 → 재개해도 같은 순서
orders = [np.random.default_rng(a.seed + e).permutation(len(train)).tolist() for e in range(a.epochs)]
last_d, best_d = os.path.join(a.out, "last"), os.path.join(a.out, "best")
state_p = os.path.join(last_d, "state.pt")
log_p = os.path.join(a.out, "log.csv")
step, best = 0, float("inf")
if os.path.exists(state_p):
    st = torch.load(state_p, map_location="cpu", weights_only=False)
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    for n, v in st["lora"].items():
        named[n].data.copy_(v.to(named[n].device))
    opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    step, best = st["step"], st["best"]
    torch.set_rng_state(st["rng_cpu"]); torch.cuda.set_rng_state(st["rng_cuda"])
    print(f"재개: step {step}/{total}, best val {best:.4f}", flush=True)


def save_last():
    os.makedirs(last_d, exist_ok=True)
    tmp = state_p + ".tmp"
    torch.save({"lora": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best,
                "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, tmp)
    os.replace(tmp, state_p)


def log_row(row):
    new = not os.path.exists(log_p)
    with open(log_p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


eval_every = max(1, steps_per_epoch // a.evals_per_epoch)
model.train()
torch.cuda.reset_peak_memory_stats()
t0, run_loss, run_n = time.time(), 0.0, 0
if step == 0:
    vl = val_loss()
    log_row({"step": 0, "epoch": 0.0, "train_loss": "", "val_loss": round(vl, 5), "lr": 0, "best": "", "sec": 0, "peak_gb": 0})
    print(f"step 0 val_loss {vl:.4f} (학습 전)", flush=True)
while step < total:
    ep, k = divmod(step, steps_per_epoch)
    idx = orders[ep][k * a.accum:(k + 1) * a.accum]
    for i in idx:
        loss = model(**encode(train[i])).loss
        (loss / len(idx)).backward()
        run_loss += loss.item(); run_n += 1
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 20 == 0:
        print(f"step {step}/{total} ep {step/steps_per_epoch:.2f} loss {run_loss/max(run_n,1):.4f} "
              f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
    if step % eval_every == 0 or step == total:
        vl = val_loss()
        flag = ""
        if vl < best:
            best = vl; flag = "*"
            tmp = best_d + ".tmp"
            if os.path.exists(tmp):
                shutil.rmtree(tmp)
            model.save_pretrained(tmp)
            json.dump({"step": step, "epoch": step / steps_per_epoch, "val_loss": vl}, open(os.path.join(tmp, "select.json"), "w"))
            if os.path.exists(best_d):
                shutil.rmtree(best_d)          # 자기 자신이 만든 이전 best만 교체
            os.replace(tmp, best_d)
        log_row({"step": step, "epoch": round(step / steps_per_epoch, 3), "train_loss": round(run_loss / max(run_n, 1), 5),
                 "val_loss": round(vl, 5), "lr": sched.get_last_lr()[0], "best": flag,
                 "sec": round(time.time() - t0), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        print(f"[eval] step {step} val_loss {vl:.4f} {flag}", flush=True)
        run_loss, run_n = 0.0, 0
        save_last()
    if a.stop_after and step >= a.stop_after:
        print("시험용 중단 at step", step); raise SystemExit(0)

json.dump({"best_val_loss": best, "total_steps": total, "seed": a.seed, "sec_this_run": round(time.time() - t0),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, open(os.path.join(a.out, "done.json"), "w"))
print("완료", a.out, "best val", best)
