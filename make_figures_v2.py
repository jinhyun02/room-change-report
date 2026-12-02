#!/usr/bin/env python3
"""슬라이드용 그림 2차(figures_v2/). 글자는 '슬라이드 폭 6인치'에서도 읽히게 크게 만든다. GPU 안 씀, 원본 수정 안 함.
python make_figures_v2.py
- 합성 예시(5유형 × [전, 후, 정답]), 데모 실제 쌍(파일 4개), 표 PNG 2장, 기존 그림 큰 글자판(data_composition, seed_dots, fail_*).
- 사진은 공개 공간(r05~r07)만(assert). 선택 규칙은 figures/RULES.md 끝에 덧붙이고 figures_v2/RULES.md에도 쓴다.
- 기존 파일은 덮어쓰지 않는다(이미 있으면 시각 접미사).
"""
import argparse, csv, json, shutil, time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

import make_figures as mf          # 폰트 등록·팔레트·이미지 함수 재사용
from make_figures import (BLUE, ORANGE, INK, INK2, GRID, SEEDS, PUBLIC, pil_font, rd_rgb, rd_mask, tint, res,
                          scene_rows, pairs_csv, draw_text_block)

OUT = Path("figures_v2")                   # main()에서 만든다
DPI = 160                    # 12인치 × 160 = 1920px. 6인치로 줄여도 22pt 글자 ≈ 11pt
plt.rcParams.update({"font.size": 22})
RULES, WRITTEN = [], []
TYPES = [("scratch", "긁힘"), ("stain", "얼룩"), ("mold", "곰팡이"), ("dent", "찍힘·파손"), ("graffiti", "낙서")]


def fresh(name):
    p = OUT / name
    return p if not p.exists() else p.with_name(f"{p.stem}_{time.strftime('%m%d_%H%M%S')}{p.suffix}")


def save_fig(fig, name):
    p = fresh(name); fig.savefig(p, dpi=DPI, facecolor="white"); plt.close(fig); WRITTEN.append(str(p)); return p


def save_img(arr, name):
    p = fresh(name); Image.fromarray(arr).save(p); WRITTEN.append(str(p)); return p


def bar(w, text, h, size, fg=(25, 25, 25), bold=True, align="l", bg=(255, 255, 255)):
    im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im)
    if align == "c":
        d.text((w // 2, h // 2), text, font=pil_font(size, bold), fill=fg, anchor="mm")
    else:
        d.text((16, h // 2), text, font=pil_font(size, bold), fill=fg, anchor="lm")
    return np.array(im)


def hcat(ims, gap=14):
    h = max(i.shape[0] for i in ims)
    ims = [np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0)), constant_values=255) for i in ims]
    g = np.full((h, gap, 3), 255, np.uint8)
    return np.concatenate(sum([[i, g] for i in ims], [])[:-1], 1)


def vcat(ims, gap=0):
    w = max(i.shape[1] for i in ims)
    ims = [np.pad(i, ((0, 0), (0, w - i.shape[1]), (0, 0)), constant_values=255) for i in ims]
    out = []
    for i in ims:
        out += [i, np.full((gap, w, 3), 255, np.uint8)] if gap else [i]
    return np.concatenate(out[:-1] if gap else out, 0)


# ---------------------------------------------------------------- 4) 합성 예시
def fig_synth_examples(tile=360):
    root = Path("publish_v2/synth")                       # r01~r04가 없는 공개본
    man = [json.loads(l) for l in open(root / "manifest.jsonl", encoding="utf-8")]
    cols = []
    picks = []
    for t, ko in TYPES:
        r = sorted((r for r in man if r["space"] in PUBLIC and not r["is_negative"] and len(r["damages"]) == 1
                    and r["damages"][0]["type"] == t), key=lambda r: r["id"])[0]
        picks.append(r["id"])
        before, after = rd_rgb(root / r["before"]), rd_rgb(root / r["after"])
        before = cv2.resize(before, (after.shape[1], after.shape[0]))
        m = cv2.imread(str(root / r["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        # 확대: 훼손 bbox 중심, 한 변 = max(bbox 긴 변 × 2.2, 짧은 변 × 0.35)인 정사각형
        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        H, W = m.shape
        side = int(min(min(H, W), max(2.2 * max(np.ptp(ys) + 1, np.ptp(xs) + 1), 0.35 * min(H, W))))
        y0 = int(np.clip(cy - side / 2, 0, H - side)); x0 = int(np.clip(cx - side / 2, 0, W - side))
        crop = lambda im: cv2.resize(im[y0:y0 + side, x0:x0 + side], (tile, tile), interpolation=cv2.INTER_AREA)
        mk = np.zeros((H, W, 3), np.uint8); mk[m] = (255, 255, 255); mk[~m] = (40, 40, 40)
        mk_c = cv2.resize(mk[y0:y0 + side, x0:x0 + side], (tile, tile), interpolation=cv2.INTER_NEAREST)
        col = vcat([bar(tile, ko, 78, 46, align="c"), crop(before), np.full((10, tile, 3), 255, np.uint8),
                    crop(after), np.full((10, tile, 3), 255, np.uint8), mk_c,
                    bar(tile, f"확대 {side / min(H, W) * 100:.0f}%", 52, 30, fg=(102, 102, 102), bold=False, align="c")])
        cols.append(col)
    lab_w = 150
    lab = vcat([np.full((78, lab_w, 3), 255, np.uint8), bar(lab_w, "전", tile, 46, align="c"), np.full((10, lab_w, 3), 255, np.uint8),
                bar(lab_w, "후", tile, 46, align="c"), np.full((10, lab_w, 3), 255, np.uint8),
                bar(lab_w, "정답", tile, 46, align="c"), np.full((52, lab_w, 3), 255, np.uint8)])
    body = hcat([lab] + cols, gap=14)
    W = body.shape[1]
    head = bar(W, "합성 훼손 5종 (공개 공간 예시)", 84, 52)
    foot = bar(W, "확대 % = 잘라 낸 정사각형 한 변 / 사진 짧은 변. 정답 흰색 = 훼손.", 56, 30, fg=(102, 102, 102), bold=False)
    img = vcat([head, body, foot])
    img = np.pad(img, ((10, 10), (10, 10), (0, 0)), constant_values=255)
    RULES.append(("synth_examples.png", "공개 공간(r05~r07)의 합성 manifest에서 음성이 아니고 훼손이 정확히 1개인 쌍 중 "
                  "유형별 id 사전순 첫 번째. 확대 영역은 bbox 중심 정사각형(한 변 = max(bbox 긴 변×2.2, 짧은 변×0.35)). 사진은 publish_v2/synth", picks))
    return save_img(img, "synth_examples.png")


# ---------------------------------------------------------------- 5) 데모 실제 쌍
def demo_pair():
    root = Path("real_reports/base_minarea")
    G = sorted(csv.DictReader(open(root / "gt_overlap_ft_img.csv", encoding="utf-8-sig")), key=lambda r: r["id"])
    r = next(r for r in G if r["kind"] == "change" and int(r["hit_items"]) >= 1)
    assert r["space"] in PUBLIC
    rid = r["id"]; tag, pair = rid.rsplit("_", 1)
    P = pairs_csv()[tag]
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(root / "ft_img_real.jsonl", encoding="utf-8")}[rid]
    facts = {json.loads(l)["id"]: json.loads(l) for l in open(root / "facts.jsonl", encoding="utf-8")}[rid]
    d = OUT / "demo"
    if d.exists():
        raise SystemExit(f"{d} 가 이미 있음 -> 멈춤")
    d.mkdir()
    src_b = Path("publish/real_pairs") / P["before"]
    src_a = Path("publish/real_pairs") / P["after" if pair == "A" else "same"]
    shutil.copyfile(src_b, d / "1_before_입주.jpg")
    shutil.copyfile(src_a, d / "2_after_퇴거.jpg")
    # 마스크 오버레이: 리포트 입력과 같은 오버레이(예측 윤곽+번호) 원본 그대로 + 예측(빨강)·정답(노랑 윤곽) 비교판
    shutil.copyfile(root / facts["image"], d / "3_overlay_리포트입력.jpg")
    after = rd_rgb(src_a, 1600)
    pm = cv2.imread(str(root / "masks" / f"{rid}.png"), cv2.IMREAD_GRAYSCALE)      # 값 0/1로 저장됨 -> > 0
    pred = cv2.resize((pm > 0).astype(np.uint8), (after.shape[1], after.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    gt = rd_mask(Path("real_masks_blind") / f"{tag}.png", after.shape[:2])
    ov = after.copy()
    cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cs, -1, (255, 200, 0), 2)                                      # 정답 윤곽 먼저
    ov[pred] = (0.25 * ov[pred] + 0.75 * np.array([230, 40, 40])).astype(np.uint8)    # 예측을 위에
    Image.fromarray(ov).save(d / "4_overlay_예측빨강_정답노랑.jpg", quality=92)
    with open(d / "5_report_리포트전문.txt", "x", encoding="utf-8") as f:
        f.write(gen["gen"].strip() + "\n")
    with open(d / "README.md", "x", encoding="utf-8") as f:
        f.write(f"# 발표 데모용 실제 쌍: {rid}\n\n"
                f"- 선택 규칙: 사후 수정(min-area 0.05%) 실제 사진 리포트 중 변화 쌍이면서 항목이 정답과 겹친 것(hit_items ≥ 1), id 사전순 첫 번째 "
                f"(`real_reports/base_minarea/gt_overlap_ft_img.csv`).\n"
                f"- 장면: {tag} ({P['memo']}), 쌍 {pair}. 리포트 항목 {r['n_items']}개 중 정답과 겹침 {r['hit_items']}개, 예측 면적 {float(r['pred_area_pct']):.3f}%.\n"
                f"- 1·2: 공개본 사진(`publish/real_pairs`, 긴 변 2048, EXIF 없음). 3: 리포트 생성에 실제로 들어간 오버레이(ChangeNet base 예측, 0.05% 미만 성분 제거, 번호 = 리포트 항목). "
                f"4: 같은 after에 예측(빨강)과 정답(노랑 윤곽)을 겹친 확인용. 5: QLoRA 파인튜닝(이미지+JSON) 생성문 전문.\n"
                f"- 입력 사실(JSON): `{json.dumps(facts['facts'], ensure_ascii=False)}`\n")
    RULES.append(("demo/", "사후 수정(0.05%) 실제 사진 리포트 중 변화 쌍 & hit_items ≥ 1, id 사전순 첫 번째", [rid]))
    for p in sorted(d.iterdir()):
        WRITTEN.append(str(p))
    return rid, int(pred.sum())


# ---------------------------------------------------------------- 1)·2) 표 PNG (슬라이드용 요약, 전체·줄 번호는 *.md)
def table_png(rows, title, name, colw, foot):
    rows = [[c.replace("\u2212", "-") for c in r] for r in rows]          # 맑은 고딕에 U+2212 없음
    fig = plt.figure(figsize=(12, 0.58 * (len(rows) + 1) + 1.5))
    ax = fig.add_axes((0.02, 1.0 / (0.58 * (len(rows) + 1) + 1.5) * 0.6, 0.96, (0.58 * (len(rows) + 1)) / (0.58 * (len(rows) + 1) + 1.5)))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["항목", "값"], cellLoc="left", colWidths=colw, bbox=(0, 0, 1, 1))
    t.auto_set_font_size(False); t.set_fontsize(19)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID); cell.PAD = 0.02
        if r == 0:
            cell.set_facecolor("#3a3a3a"); cell.set_text_props(color="white", weight="bold")
        elif c == 0:
            cell.set_facecolor("#f2f2f2"); cell.set_text_props(weight="bold")
    fig.text(0.02, 0.985, title, fontsize=26, color=INK, va="top")
    fig.text(0.02, 0.012, foot, fontsize=15, color=INK2)
    return save_fig(fig, name)


def tables():
    cn = [["인코더", "SegFormer MiT-b2 (ImageNet-1k 사전학습), 두 사진 가중치 공유"],
          ["융합", "4단계마다 [A, B, |A−B|] → 1×1 conv 128ch"],
          ["디코더", "1/4 해상도로 모아 3×3 conv → 업샘플 + 전해상도 픽셀 차이 스템"],
          ["출력", "6채널 (배경 + 훼손 5종), 변화 확률 = 1 − p(배경)"],
          ["손실", "CE(훼손 가중치 3) + soft Dice(전경), 1 : 1"],
          ["최적화", "AdamW, lr 6e-5 (새 층 10배), OneCycle, wd 0.01"],
          ["배치 · crop · epoch", "4 · 512×512 · 60 (6,480 step)"],
          ["온라인 증강", "가짜 음성 20% (시점 ±2% + 강한 조명), 스케일 0.75~1.25"],
          ["", "훼손 중심 crop 70%, 좌우 뒤집기 50%, 상하 30%"],
          ["합성 시 증강", "after 시점 변화(코너 0~6%), 조명·그림자·노이즈·JPEG"],
          ["", "hard negative(훼손 없이 시점·조명만) 25%"],
          ["파라미터", "25.3M (인코더 24.2M + 새 층 1.1M)"]]
    table_png(cn, "ChangeNet 구조 · 학습 설정", "table_changenet.png", [0.25, 0.75],
              "출처: train_change.py, synth_damage.py (줄 번호는 table_changenet.md). base 이후 코드 수정 있음(base2~5와 동일 코드).")
    ql = [["베이스 모델", "Qwen3-VL-2B-Instruct"],
          ["양자화", "4bit NF4 + double quant, compute bf16"],
          ["LoRA", "r 16 · alpha 32 · dropout 0.05"],
          ["대상 모듈", "언어 모델 q, k, v, o, gate, up, down (비전 인코더 제외)"],
          ["학습 파라미터", "17.4M (17,432,576)"],
          ["학습률", "1e-4, warmup 3% → cosine"],
          ["배치", "1 × 누적 4, 3 epoch (972 step), best = step 891"],
          ["입력", "오버레이 긴 변 640px + 사실 JSON (또는 JSON만)"],
          ["손실", "리포트 토큰에만 (프롬프트·이미지 토큰 −100)"],
          ["자원", "최대 4.33 GB, 약 3시간 14분 (이미지+JSON)"]]
    table_png(ql, "리포트 생성 QLoRA 설정", "table_qlora.png", [0.25, 0.75],
              "출처: vlm_common.py, train_vlm.py, ckpt_vlm/*/config.json·done.json (줄 번호는 table_qlora.md). 최대 길이 자르기 설정 없음.")


# ---------------------------------------------------------------- 6) 기존 그림 큰 글자판
def style(ax):
    mf.style(ax); ax.tick_params(labelsize=20)


def seed_dots_large():
    R = {n: res(n) for n in SEEDS}; nw = res("nowarp")
    mets = [("F1_tol3", "F1 (±3px)", (0, 1)), ("FP_rate", "오탐률", (0, 1.08)), ("AUROC", "AUROC", (0, 1))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2))
    for ax, (k, lab, yl) in zip(axes, mets):
        v = np.array([R[n][k] for n in SEEDS]); m, sd = v.mean(), v.std(ddof=1)
        pct = k == "FP_rate"
        xs = np.linspace(-0.25, 0.25, len(v))
        ax.add_patch(plt.Rectangle((-0.45, m - sd), 0.9, 2 * sd, color=BLUE, alpha=0.13, lw=0))
        ax.hlines(m, -0.45, 0.45, color=BLUE, lw=3)
        ax.scatter(xs, v, s=150, color=BLUE, edgecolor="white", lw=2, zorder=3)
        ax.scatter([1.2], [nw[k]], s=220, marker="D", color=ORANGE, edgecolor="white", lw=2, zorder=3)
        f = (lambda x: f"{x*100:.0f}%") if pct else (lambda x: f"{x:.3f}")
        ax.annotate(f"{f(m)}\n± {f(sd)}", (0.45, m), xytext=(6, 0), textcoords="offset points", va="center", fontsize=19, color=INK)
        ax.annotate(f(nw[k]), (1.2, nw[k]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=19, color=INK)
        ax.set_xlim(-0.6, 1.65); ax.set_ylim(*yl)
        ax.set_xticks([0, 1.2]); ax.set_xticklabels(["5회", "nowarp"], fontsize=21)
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_yticks(np.linspace(0, 1, 3))
        ax.set_title(lab, fontsize=25, color=INK, loc="left")
        style(ax)
    fig.suptitle("같은 설정 5회 학습: 평균 ± 표준편차", fontsize=28, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.015, "파랑 = base~base5, 주황 = 시점 증강 제거(1회)", fontsize=19, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    return save_fig(fig, "seed_dots_large.png")


def data_composition_large():
    man = [json.loads(l) for l in open("synth/manifest.jsonl", encoding="utf-8")]
    P = list(csv.DictReader(open("real_pairs/pairs.csv", encoding="utf-8-sig")))
    sp = list(PUBLIC)
    syn_d = [sum(r["space"] == s and not r["is_negative"] for r in man) for s in sp]
    syn_n = [sum(r["space"] == s and r["is_negative"] for r in man) for s in sp]
    real_c = [sum(r["space"] == s and "밝기" not in r["memo"] for r in P) for s in sp]
    real_n = [2 * sum(r["space"] == s for r in P) - c for s, c in zip(sp, real_c)]
    split = {"r05": "학습", "r06": "val·실제", "r07": "test·실제"}
    hidden = sum(r["space"] not in PUBLIC for r in man)
    fig, ax = plt.subplots(figsize=(12, 6.6))
    y = np.arange(len(sp))[::-1]; h = 0.38
    ax.barh(y + h / 2, syn_d, h, color=BLUE, label="합성: 훼손", edgecolor="white", lw=2)
    ax.barh(y + h / 2, syn_n, h, left=syn_d, color="#9cc3f0", label="합성: 음성", edgecolor="white", lw=2)
    ax.barh(y - h / 2, real_c, h, color=ORANGE, label="실제: 변화", edgecolor="white", lw=2)
    ax.barh(y - h / 2, real_n, h, left=real_c, color="#f9b995", label="실제: 변화 없음", edgecolor="white", lw=2)
    for yi, a, b, c, d in zip(y, syn_d, syn_n, real_c, real_n):
        ax.text(a + b + 1.5, yi + h / 2, f"{a + b}", va="center", fontsize=21, color=INK)
        if c + d:
            ax.text(c + d + 1.5, yi - h / 2, f"{c + d}", va="center", fontsize=21, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([f"{s}\n{split[s]}" for s in sp], fontsize=21)
    ax.set_xlim(0, 135); ax.set_xlabel("쌍 수", fontsize=21, color=INK)
    style(ax); ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False, fontsize=19)
    ax.set_title(f"공개 공간 데이터: 합성 {sum(syn_d) + sum(syn_n)}쌍, 실제 평가 {sum(real_c) + sum(real_n)}쌍",
                 loc="left", fontsize=26, color=INK)
    fig.text(0.01, 0.015, f"학습에는 비공개 공간(r01~r04)의 합성 {hidden}쌍도 사용(그림에서 제외)", fontsize=18, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save_fig(fig, "data_composition_large.png")


def case_row_large(tag, pair, title, info, tile=530):
    """[전, 후, 정답, 예측] 한 줄, 큰 글자."""
    assert tag[:3] in PUBLIC
    Pr = pairs_csv()[tag]; root = Path("publish/real_pairs")
    before = rd_rgb(root / Pr["before"], tile * 2); other = rd_rgb(root / Pr["after" if pair == "A" else "same"], tile * 2)
    before = cv2.resize(before, (other.shape[1], other.shape[0]))
    has_gt = pair == "A" and "밝기" not in Pr["memo"]
    gt = rd_mask(Path("real_masks_blind") / f"{tag}.png", other.shape[:2]) if has_gt else np.zeros(other.shape[:2], bool)
    pred = rd_mask(Path("preds_base") / f"{tag}_{pair}.png", other.shape[:2])
    gt_im = tint(other, gt, (255, 200, 0), alpha=0.6) if gt.any() else (other * 0.55 + 255 * 0.45).astype(np.uint8)
    pr_im = tint(other, pred, (230, 40, 40), alpha=0.65)
    tiles = []
    for im, cap in ((before, "전"), (other, "후"), (gt_im, "정답" if gt.any() else "정답: 없음"), (pr_im, "예측")):
        s = tile / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        tiles.append(vcat([bar(im.shape[1], cap, 64, 40, align="c"), im]))
    body = hcat(tiles, gap=14)
    return vcat([bar(body.shape[1], title, 74, 44), bar(body.shape[1], info, 56, 32, fg=(90, 90, 90), bold=False), body,
                 np.full((26, body.shape[1], 3), 255, np.uint8)])


def failures_large():
    S = scene_rows(); chg = [r for r in S if r["kind"] == "변화"]
    a = sorted([r for r in chg if r["space"] == "r07"], key=lambda r: (float(r["f1"]), r["tag"]))[:2]
    used = {r["tag"] for r in a}
    neg = []
    for r in S:
        neg.append((float(r["B_area"]), r["tag"], "B", r))
        if r["kind"].startswith("밝기"):
            neg.append((float(r["A_area"]), r["tag"], "A", r))
    b = max(neg, key=lambda x: (x[0], x[1]))
    c = sorted([r for r in chg if "나뭇가지" in r["memo"] and r["tag"] not in used], key=lambda r: (float(r["f1"]), r["tag"]))[0]
    foot = lambda w, t: bar(w, t, 54, 28, fg=(90, 90, 90), bold=False)
    rows = [case_row_large(r["tag"], "A", f"r07 낯선 재질: {r['tag']} ({r['memo']})",
                           f"F1 {float(r['f1']):.2f} · 예측 면적 {float(r['A_area'])*100:.2f}%") for r in a]
    img = vcat(rows); img = vcat([img, foot(img.shape[1], "노랑 = 정답, 빨강 = 예측 (base). 규칙: r07 변화 장면 F1 최저 2개")])
    save_img(np.pad(img, ((10, 10), (10, 10), (0, 0)), constant_values=255), "fail_r07_domain_large.png")
    pn = "변화 없음 사진" if b[2] == "B" else "밝기만 바꾼 사진"
    img = case_row_large(b[1], b[2], f"오탐 최대: {b[1]} ({pn})", f"정답 = 변화 없음 · 예측 면적 {b[0]*100:.2f}% (기준 0.05%)")
    img = vcat([img, foot(img.shape[1], "규칙: 음성 29쌍 중 예측 면적 최대. 벽 도장 벗겨짐 부위에서 오탐")])
    save_img(np.pad(img, ((10, 10), (10, 10), (0, 0)), constant_values=255), "fail_fp_max_large.png")
    img = case_row_large(c["tag"], "A", f"가는 물체 놓침: {c['tag']} ({c['memo']})",
                         f"F1 {float(c['f1']):.2f} · 정답 {float(c['area_ratio_gt'])*100:.2f}% · 예측 {float(c['A_area'])*100:.2f}%")
    img = vcat([img, foot(img.shape[1], "규칙: 나뭇가지 장면 중 위 사례 제외 F1 최저")])
    save_img(np.pad(img, ((10, 10), (10, 10), (0, 0)), constant_values=255), "fail_thin_miss_large.png")
    RULES.append(("*_large.png", "figures/의 같은 이름 그림과 같은 데이터·같은 규칙, 글자만 키움(fail_*: r07_door_01_A, r07_wall_04_A / "
                  "r07_wall_03_A / r07_wall_05_A)", [r["tag"] + "_A" for r in a] + [f"{b[1]}_{b[2]}", c["tag"] + "_A"]))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(exist_ok=True)
    fig_synth_examples()
    demo_pair()
    tables()
    seed_dots_large(); data_composition_large(); failures_large()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = ["", f"## 추가 ({stamp}, make_figures_v2.py → figures_v2/)", "", "| 그림 | 규칙 | 선택된 id |", "|---|---|---|"]
    lines += [f"| {f} | {rule} | {', '.join(ids)} |" for f, rule, ids in RULES]
    with open("figures/RULES.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    p = OUT / "RULES.md"
    open(p if not p.exists() else fresh("RULES.md"), "x", encoding="utf-8").write(
        "# figures_v2 선택 규칙\n" + "\n".join(lines[1:]) + "\n\n## 생성 파일\n\n" + "\n".join(f"- {w}" for w in WRITTEN) + "\n")
    print("\n".join(lines)); print("\n".join(WRITTEN))


if __name__ == "__main__":
    main()
