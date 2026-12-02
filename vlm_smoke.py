"""Qwen3-VL-2B 4bit QLoRA 시험 실행: 8GB에서 학습이 되는지, step 시간/최대 메모리 측정.
사용: .venv-vlm/bin/python vlm_smoke.py --steps 40 --out logs/vlm_smoke.md
"""
import argparse, json, os, random, statistics, time
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
SYSTEM = "당신은 입주·퇴거 사진 비교 결과로 시설 훼손 증빙 리포트를 쓰는 도우미입니다. 주어진 사실(JSON)에 있는 내용만 쓰고, 정해진 형식을 지킵니다."

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--max_side", type=int, default=640)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--out", default="logs/vlm_smoke.md")
args = ap.parse_args()
if os.path.exists(args.out):
    raise SystemExit(f"{args.out} 이미 존재 — 덮어쓰지 않음")

def load_img(path, max_side):
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im

def messages(r, img):
    facts = json.dumps(r["facts"], ensure_ascii=False)
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"변화 탐지 오버레이 이미지와 사실(JSON)입니다.\n{facts}\n위 사실로 한국어 리포트를 작성하세요."}]},
    ]

rows = [json.loads(l) for l in open("report_data/train.jsonl")]
random.seed(0)
# 최악 메모리 확인용으로 가장 긴 리포트 4개 + 무작위
rows_sorted = sorted(rows, key=lambda r: -len(r["report"]))
samples = rows_sorted[:4] + random.sample(rows, 36)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, quantization_config=bnb,
                                                        dtype=torch.bfloat16, device_map={"": 0})
processor = AutoProcessor.from_pretrained(MODEL)
load_s = time.time() - t0
mem_load = torch.cuda.max_memory_allocated() / 2**30

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=r"model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = get_peft_model(model, lcfg)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

def encode(r):
    img = load_img(os.path.join("report_data", r["image"]), args.max_side)
    msgs = messages(r, img)
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = prompt + r["report"] + "<|im_end|>\n"
    enc = processor(text=[full], images=[img], return_tensors="pt")
    plen = processor(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :plen] = -100
    enc["labels"] = labels
    return {k: v.to(0) for k, v in enc.items()}, img.size

model.train()
times, losses, seqlens = [], [], []
torch.cuda.reset_peak_memory_stats()
for step in range(args.steps):
    r = samples[step % len(samples)]
    batch, size = encode(r)
    torch.cuda.synchronize(); ts = time.time()
    loss = model(**batch).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - ts
    times.append(dt); losses.append(loss.item()); seqlens.append(batch["input_ids"].shape[1])
    print(f"step {step+1:3d} loss {loss.item():.4f} len {seqlens[-1]} img {size} {dt:.2f}s "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
mem_train_alloc = torch.cuda.max_memory_allocated() / 2**30
mem_train_res = torch.cuda.max_memory_reserved() / 2**30

# 생성 1건 시간 측정 (학습된 지 수십 step이라 품질은 보지 않음)
model.eval()
test = [json.loads(l) for l in open("report_data/val.jsonl")]
r = next(x for x in test if x["facts"]["n_listed"] >= 2)
img = load_img(os.path.join("report_data", r["image"]), args.max_side)
prompt = processor.apply_chat_template(messages(r, img), tokenize=False, add_generation_prompt=True)
enc = processor(text=[prompt], images=[img], return_tensors="pt").to(0)
torch.cuda.synchronize(); ts = time.time()
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=300, do_sample=False)
torch.cuda.synchronize(); gen_s = time.time() - ts
gen_tokens = out.shape[1] - enc["input_ids"].shape[1]
gen_text = processor.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
mem_gen = torch.cuda.max_memory_allocated() / 2**30

steady = times[3:] if len(times) > 5 else times
mean_s = statistics.mean(steady)
n_train_rows = len(rows)
est = lambda ep: n_train_rows * ep * mean_s / 3600
md = f"""# Qwen3-VL-2B 4bit QLoRA 시험 실행 ({time.strftime('%Y-%m-%d %H:%M')})

## 설정
- 모델: {MODEL}, 4bit NF4 + double quant, compute bf16
- LoRA: r={args.rank}, alpha={2*args.rank}, 언어 모델 attention+MLP만 (비전 인코더 고정), 학습 파라미터 {n_train/1e6:.1f}M
- gradient checkpointing, batch 1, AdamW lr {args.lr}, {args.steps} step
- 이미지 긴 변 ≤ {args.max_side} (report_data 오버레이 원본이 이미 480×640)
- 샘플: train.jsonl에서 리포트가 가장 긴 4개 + 무작위 36개 (seed 0)
- 손실: 프롬프트 토큰은 마스킹, 리포트 토큰만

## 결과
| 항목 | 값 |
|---|---|
| GPU | {torch.cuda.get_device_name(0)} |
| 모델 로딩 시간 | {load_s:.1f}s |
| 로딩 후 메모리(allocated) | {mem_load:.2f} GB |
| 학습 최대 메모리 allocated / reserved | {mem_train_alloc:.2f} / {mem_train_res:.2f} GB |
| step 시간 평균 (첫 3 step 제외) | {mean_s:.2f}s (중앙값 {statistics.median(steady):.2f}s, 최대 {max(steady):.2f}s) |
| 첫 step 시간 | {times[0]:.2f}s |
| 시퀀스 길이 범위 | {min(seqlens)} ~ {max(seqlens)} 토큰 |
| 손실 처음 5 / 마지막 5 평균 | {statistics.mean(losses[:5]):.3f} / {statistics.mean(losses[-5:]):.3f} |
| 생성 1건 ({gen_tokens} 토큰) | {gen_s:.1f}s, 최대 메모리 {mem_gen:.2f} GB |

## 전체 학습 예상 (train {n_train_rows}개, batch 1)
- 1 epoch ≈ {est(1):.1f}h, 2 epoch ≈ {est(2):.1f}h, 3 epoch ≈ {est(3):.1f}h (평가·저장 시간 제외)
- 생성 평가: val+test {96+112}건 × 조건당 ≈ {208*gen_s/60:.0f}분

## step 로그
| step | loss | len | 시간(s) |
|---|---|---|---|
""" + "\n".join(f"| {i+1} | {l:.4f} | {s} | {t:.2f} |" for i, (l, s, t) in enumerate(zip(losses, seqlens, times))) + f"""

## 생성 예시 ({r['id']}, {args.steps} step 학습 후 — 품질 평가 아님)
```
{gen_text}
```
"""
with open(args.out, "x") as f:
    f.write(md)
print(md)
