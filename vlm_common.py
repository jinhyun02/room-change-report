"""VLM 리포트 생성 공통 코드 (.venv-vlm 전용). 학습·평가·실제 사진 추론이 같은 프롬프트와 로딩 코드를 쓴다."""
import json
import os

import torch
from PIL import Image

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
MAX_SIDE = 640
SYSTEM = "당신은 입주·퇴거 사진 비교 결과로 시설 훼손 증빙 리포트를 쓰는 도우미입니다. 주어진 사실(JSON)에 있는 내용만 쓰고, 정해진 형식을 지킵니다."

DISCLAIMER = "본 리포트는 사진 비교 기반의 자동 분석 초안이며 책임 소재를 판단하지 않습니다. 최종 확인은 관리자가 합니다."

# 제로샷 전용: 형식 설명 + 예시 2개(테스트 데이터가 아닌 손으로 만든 예시)
FORMAT_SPEC = f"""리포트 형식 규칙:
1. 첫 줄은 [요약]. 다음 줄에 표면 이름과 총 감지 건수(n_detected)를 한 문장으로 쓴다. 예: "문에서 총 3건의 변화가 감지되었습니다." 항목이 없으면 변화가 확인되지 않았다고 쓴다.
2. 항목(items)이 있으면 [상세] 줄을 쓰고, 항목마다 한 줄씩 정확히 이 형식으로 쓴다:
   {{id}}. {{position}}에 {{size}} {{type}}, 면적 약 {{area_pct를 소수 둘째 자리까지}}%, 신뢰도 {{confidence_level}}
   항목이 없으면 [상세]를 쓰지 않는다.
3. [유의사항] 줄을 쓰고, 그 아래에:
   - 신뢰도 '낮음' 항목이 있으면 그 번호를 들어 현장 확인이 필요하다고 쓴다.
   - n_detected가 n_listed보다 크면 "표시된 항목 외에 k건이 더 감지되었으나 상위 m건만 기재했습니다."라고 쓴다 (k = n_detected - n_listed, m = n_listed).
   - 항목이 없으면 조명과 촬영 각도 차이는 훼손으로 분류하지 않았다고 쓴다.
4. 마지막 줄은 정확히 다음 문장이다: {DISCLAIMER}
5. JSON에 없는 항목·수치·원인·책임은 절대 쓰지 않는다. 다른 설명 없이 리포트만 출력한다.

예시 1)
사실: {{"surface": "벽", "n_detected": 2, "n_listed": 2, "items": [{{"id": 1, "type": "얼룩", "position": "왼쪽 상단", "size": "중간 크기의", "area_pct": 1.2, "confidence": 0.91, "confidence_level": "높음"}}, {{"id": 2, "type": "긁힘", "position": "하단", "size": "작은", "area_pct": 0.08, "confidence": 0.45, "confidence_level": "낮음"}}]}}
리포트:
[요약]
벽에서 총 2건의 변화가 감지되었습니다.
[상세]
1. 왼쪽 상단에 중간 크기의 얼룩, 면적 약 1.20%, 신뢰도 높음
2. 하단에 작은 긁힘, 면적 약 0.08%, 신뢰도 낮음
[유의사항]
2번 항목은 신뢰도가 낮아 조명이나 촬영 각도의 영향일 수 있으니 현장 확인이 필요합니다.
{DISCLAIMER}

예시 2)
사실: {{"surface": "바닥", "n_detected": 0, "n_listed": 0, "items": []}}
리포트:
[요약]
바닥에서 두 사진을 비교한 결과, 훼손으로 볼 만한 변화는 확인되지 않았습니다.
[유의사항]
조명과 촬영 각도 차이는 훼손으로 분류하지 않았습니다.
{DISCLAIMER}
"""


def load_img(path, max_side=MAX_SIDE):
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def build_messages(facts, img, cond, zeroshot=False):
    """cond: 'img' (오버레이 이미지 + JSON) 또는 'json' (JSON만)."""
    fj = json.dumps(facts, ensure_ascii=False)
    if cond == "img":
        head = "변화 탐지 오버레이 이미지와 사실(JSON)입니다."
    else:
        head = "변화 탐지 결과 사실(JSON)입니다."
    text = f"{head}\n{fj}\n위 사실로 한국어 리포트를 작성하세요."
    if zeroshot:
        text = f"{FORMAT_SPEC}\n이제 실제 입력입니다.\n{text}"
    content = ([{"type": "image", "image": img}] if cond == "img" else []) + [{"type": "text", "text": text}]
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content}]


def load_model(adapter=None, for_training=False):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, quantization_config=bnb,
                                                            dtype=torch.bfloat16, device_map={"": 0})
    processor = AutoProcessor.from_pretrained(MODEL)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if not for_training:
        model.eval()
        model.config.use_cache = True
    return model, processor


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@torch.no_grad()
def generate_batch(model, processor, msgs_list, imgs_list, max_new_tokens):
    """왼쪽 패딩 배치 생성 (greedy, use_cache)."""
    tok = processor.tokenizer
    tok.padding_side = "left"
    prompts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
    imgs = [i for i in imgs_list if i is not None]
    enc = processor(text=prompts, images=imgs or None, return_tensors="pt", padding=True).to(0)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                         temperature=None, top_p=None, top_k=None)
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = processor.batch_decode(gen, skip_special_tokens=True)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}
    truncated = [bool(g[-1].item() not in eos) for g in gen]   # 끝까지 eos 없이 꽉 찼으면 잘린 것
    return [t.strip() for t in texts], truncated, prompts
