#!/usr/bin/env python3
"""발표용 그림(figures/, PNG, 가로 1600px 이상). GPU 사용 안 함, 원본 수정 안 함.
python make_figures.py            # 모든 그림
- 사진은 공개 공간(r05~r07)만 쓴다(실제 평가는 r06·r07뿐). 사진 소스는 publish/real_pairs(축소·EXIF 제거본).
- 사례 선택 규칙은 figures/RULES.md에 기록된다(골라 쓰기 방지). 기존 파일은 덮어쓰지 않고 새 이름을 쓴다.
"""
import argparse, csv, json, os, re, sys, textwrap, time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

FONT = "/mnt/c/Windows/Fonts/malgun.ttf"
FONT_B = "/mnt/c/Windows/Fonts/malgunbd.ttf"
font_manager.fontManager.addfont(FONT)
font_manager.fontManager.addfont(FONT_B)
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                     "axes.unicode_minus": False, "font.size": 15})
OUT = Path("figures")                      # main()에서 만든다(--help·import 시 파일을 만들지 않음)
PUBLIC = ("r05", "r06", "r07")            # 공개 공간. r01~r04는 비공개
# 기준 팔레트(라이트)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SEEDS = ["base", "base2", "base3", "base4", "base5"]
RULES = []          # (그림, 규칙, 선택 id)
WRITTEN = []


def fresh(p):
    p = Path(p)
    if not p.exists():
        return p
    return p.with_name(f"{p.stem}_{time.strftime('%m%d_%H%M%S')}{p.suffix}")


def save_fig(fig, name):
    p = fresh(OUT / name)
    fig.savefig(p, dpi=120, facecolor="white")
    plt.close(fig)
    WRITTEN.append(str(p))
    return p


def save_img(img_rgb, name):
    p = fresh(OUT / name)
    Image.fromarray(img_rgb).save(p)
    WRITTEN.append(str(p))
    return p


def res(n):
    return json.load(open(f"results/{n}.json", encoding="utf-8"))


def val_score(n):
    return max(float(r["val_score"]) for r in csv.DictReader(open(f"ckpt/{n}_log.csv")))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- 1. 5개 모델 점 그림
def fig_seed_dots():
    R = {n: res(n) for n in SEEDS}
    nw = res("nowarp")
    mets = [("F1_tol3", "F1 (±3px)", (0, 1)), ("FP_rate", "오탐률", (0, 1.05)), ("AUROC", "변화 유무 AUROC", (0, 1))]
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.2))
    for ax, (k, lab, yl) in zip(axes, mets):
        v = np.array([R[n][k] for n in SEEDS])
        m, sd = v.mean(), v.std(ddof=1)
        xs = np.arange(len(v), dtype=float)
        ax.axhspan(m - sd, m + sd, xmin=0.03, xmax=0.64, color=BLUE, alpha=0.12, lw=0)
        ax.hlines(m, -0.4, len(v) - 0.6, color=BLUE, lw=2)
        ax.scatter(xs, v, s=90, color=BLUE, edgecolor="white", lw=2, zorder=3, label="같은 설정 5회 (base~base5)")
        pct = k == "FP_rate"
        ax.text(len(v) - 0.55, m, f"평균 {m*100:.0f}%\n± {sd*100:.0f}%" if pct else f"평균 {m:.3f}\n± {sd:.3f}",
                va="center", fontsize=12, color=INK)
        xn = len(v) + 1.3
        ax.scatter([xn], [nw[k]], s=140, marker="D", color=ORANGE, edgecolor="white", lw=2, zorder=3, label="nowarp (시점 증강 제거, 1회)")
        ax.annotate(f"{nw[k]*100:.0f}%" if pct else f"{nw[k]:.3f}", (xn, nw[k]), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=11, color=INK2)
        ax.set_xlim(-0.6, xn + 0.7); ax.set_ylim(*yl)
        ax.set_xticks(list(xs) + [xn]); ax.set_xticklabels(SEEDS + ["nowarp"], fontsize=11.5, rotation=0)
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(lab, fontsize=17, color=INK, loc="left")
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=13)
    fig.suptitle("같은 설정으로 5번 학습한 결과의 편차 (실제 평가: 변화 17장면, 음성 29쌍)  ·  띠 = 평균 ± 표준편차(n-1)",
                 fontsize=17, x=0.02, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return save_fig(fig, "seed_dots.png")


# ---------------------------------------------------------------- 2. 산점도
def fig_val_scatter():
    pts = [(n, val_score(n), res(n)["F1_tol3"]) for n in SEEDS]
    extra = [("noneg", "s", AQUA, "noneg (hard negative 제거)"), ("ms", "^", YELLOW, "ms (스케일 증강 확대)"),
             ("nowarp", "D", ORANGE, "nowarp (시점 증강 제거)")]
    v = np.array([p[1] for p in pts]); f = np.array([p[2] for p in pts])
    rk = lambda a: np.argsort(np.argsort(-a))
    rho = float(np.corrcoef(rk(v), rk(f))[0, 1])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [2.2, 1]})
    for a in (ax, ax2):
        a.scatter(v, f, s=110, color=BLUE, edgecolor="white", lw=2, zorder=3, label="같은 설정 5회 (base~base5)")
        for n, mk, c, lab in extra:
            a.scatter([val_score(n)], [res(n)["F1_tol3"]], s=140, marker=mk, color=c, edgecolor="white", lw=2, zorder=3, label=lab)
        style(a); a.grid(axis="x", color=GRID, lw=1)
        a.set_xlabel("합성 val 점수 (모델 선택 기준)", color=INK); a.set_ylabel("실제 평가 F1 (±3px)", color=INK)
    for n, x, y in pts:
        ax.annotate(n, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=12, color=INK2)
    ax.annotate("noneg", (val_score("noneg"), res("noneg")["F1_tol3"]), xytext=(-14, 4), textcoords="offset points", ha="right", fontsize=12, color=INK2)
    ax.annotate("ms", (val_score("ms"), res("ms")["F1_tol3"]), xytext=(8, -14), textcoords="offset points", fontsize=12, color=INK2)
    ax.set_xlim(0.81, 0.857); ax.set_ylim(0.35, 0.62)
    ax.set_title(f"확대: 같은 설정 5회의 Spearman ρ = {rho:.2f} (n = 5)", loc="left", fontsize=15, color=INK)
    ax2.annotate("nowarp", (val_score("nowarp"), res("nowarp")["F1_tol3"]), xytext=(8, 6), textcoords="offset points", fontsize=12, color=INK2)
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 0.7)
    ax2.set_title("전체 범위 (nowarp 포함)", loc="left", fontsize=15, color=INK)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=12)
    fig.suptitle("합성 val 점수와 실제 F1: n = 5에서는 관계를 구분할 수 없다 (‘관계 없음’을 보인 것이 아님)",
                 fontsize=17, x=0.02, ha="left", color=INK)
    fig.text(0.02, 0.905, "점수 차이가 0.03 이내로 좁고 n = 5라 순위 상관의 신뢰구간이 매우 넓다. nowarp만 두 점수 모두에서 크게 떨어진다.",
             fontsize=12.5, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.89))
    return save_fig(fig, "val_vs_real_scatter.png")


# ---------------------------------------------------------------- 3. 어블레이션 표
def fig_ablation_table():
    def row(lab, r, note=""):
        return [lab, f"{r['IoU']:.3f}", f"{r['F1_tol3']:.3f}", f"{r['detect_rate']*100:.0f}%", f"{r['FP_rate']*100:.0f}%", f"{r['AUROC']:.3f}", note]
    S = [res(n) for n in SEEDS]
    ms = lambda k, pct=False: (f"{np.mean([s[k] for s in S])*100:.0f}±{np.std([s[k] for s in S], ddof=1)*100:.0f}%" if pct
                               else f"{np.mean([s[k] for s in S]):.3f}±{np.std([s[k] for s in S], ddof=1):.3f}")
    rows = [
        ["기준선", "", "", "", "", "", ""],
        row("Classical (ORB 정렬 + 조명비)", res("classical_blind")),
        row("Classical ±6px 정렬 허용", res("classical_tol_blind")),
        row("DINOv2 패치 거리", res("dino_blind")),
        row("SAM 3 (정답 프롬프트, after만)", res("sam3_blind"), "정답 정보 사용 → 참고 상한"),
        ["제안: ChangeNet (합성 데이터만 학습)", "", "", "", "", "", ""],
        ["같은 설정 5회 평균±표준편차", ms("IoU"), ms("F1_tol3"), ms("detect_rate", True), ms("FP_rate", True), ms("AUROC"), "발표 대표값"],
        row("  base (합성 val로 사전 선택)", res("base"), "5회 중 하나"),
        ["어블레이션 (각 1회 학습)", "", "", "", "", "", ""],
        row("hard negative 제거 (noneg)", res("noneg"), "5회 편차 범위 안 → 판단 보류"),
        row("시점 변화 증강 제거 (nowarp)", res("nowarp"), "편차 범위를 크게 벗어남"),
        row("스케일 증강 확대 0.5~1.75 (ms)", res("ms"), "편차 범위 안"),
    ]
    cols = ["방법", "IoU", "F1±3px", "탐지", "오탐↓", "AUROC", "해석"]
    fig, ax = plt.subplots(figsize=(17, 6.9)); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center",
                 colWidths=[0.27, 0.09, 0.1, 0.08, 0.08, 0.1, 0.24])
    t.auto_set_font_size(False); t.set_fontsize(14); t.scale(1, 2.35)
    sect = {1, 6, 9}
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID); cell.set_linewidth(1)
        if c in (0, 6):
            cell.set_text_props(ha="left"); cell.PAD = 0.03
        if r == 0:
            cell.set_text_props(weight="bold", color="white"); cell.set_facecolor("#3a3a3a")
        elif r in sect:
            cell.set_facecolor("#f2f2f2"); cell.set_text_props(weight="bold", color=INK)
            if c > 0: cell.visible_edges = "TB"
        elif r == 7:
            cell.set_facecolor("#e8f1fc"); cell.set_text_props(weight="bold")
        elif r == 11:
            cell.set_facecolor("#fdeee6")
    ax.set_title("실제 평가 세트 결과 (변화 17장면 · 음성 29쌍, 정답 real_masks_blind, thr 0.5 · 긴 변 1024)",
                 fontsize=17, loc="left", color=INK)
    fig.text(0.02, 0.03, "어블레이션은 1회 학습이라 같은 설정 5회의 편차(F1 표준편차 0.067, 오탐 17~62%)와 비교해 해석한다. "
             "탐지 = F1 ≥ 0.5 장면 비율, 오탐 = 음성 쌍 중 예측 면적 ≥ 0.05% 비율.", fontsize=12, color=INK2)
    return save_fig(fig, "ablation_table.png")


# ---------------------------------------------------------------- 공통: 이미지 처리
def pil_font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def rd_rgb(p, maxside=None):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if maxside:
        s = maxside / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return im


def rd_mask(p, shape):
    m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 127


def tint(im, m, color, alpha=0.55, contour=True):
    o = im.copy()
    c = np.array(color, np.float32)
    o[m] = ((1 - alpha) * o[m] + alpha * c).astype(np.uint8)
    if contour:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(o, cs, -1, tuple(int(x) for x in color), 3)
    return o


def label_bar(w, text, h=44, size=24, bg=(255, 255, 255), fg=(25, 25, 25), bold=True):
    bar = Image.new("RGB", (w, h), bg)
    ImageDraw.Draw(bar).text((10, h // 2), text, font=pil_font(size, bold), fill=fg, anchor="lm")
    return np.array(bar)


def pad_to(im, w, h):
    out = np.full((h, w, 3), 255, np.uint8)
    out[:im.shape[0], :im.shape[1]] = im
    return out


def scene_rows():
    return list(csv.DictReader(open("results/base_scenes.csv", encoding="utf-8-sig")))


def pairs_csv():
    return {f"{r['space']}_{r['scene']}": r for r in csv.DictReader(open("publish/real_pairs/pairs.csv", encoding="utf-8-sig"))}


def case_row(tag, pair, title, info, tile=560):
    """[전, 후, 정답, 예측] 한 줄. pair: 'A'(before→after) 또는 'B'(before→same)."""
    assert tag[:3] in PUBLIC
    P = pairs_csv()[tag]
    root = Path("publish/real_pairs")
    before = rd_rgb(root / P["before"], tile * 2)
    other = rd_rgb(root / P["after" if pair == "A" else "same"], tile * 2)
    before = cv2.resize(before, (other.shape[1], other.shape[0]))
    if pair == "A" and "밝기" not in P["memo"]:
        gt = rd_mask(Path("real_masks_blind") / f"{tag}.png", other.shape[:2])
    else:
        gt = np.zeros(other.shape[:2], bool)
    pred = rd_mask(Path("preds_base") / f"{tag}_{pair}.png", other.shape[:2])
    gt_im = tint(other, gt, (255, 200, 0)) if gt.any() else other.copy()
    if not gt.any():
        ov = gt_im.astype(np.float32) * 0.55 + 255 * 0.45
        gt_im = ov.astype(np.uint8)
    pr_im = tint(other, pred, (230, 40, 40))
    tiles = []
    for im, cap in ((before, "전 (입주)"), (other, "후 (퇴거)" if pair == "A" else "후 (변화 없음 사진)"),
                    (gt_im, "정답" + ("" if gt.any() else ": 변화 없음")), (pr_im, f"예측 (base) 면적 {pred.mean()*100:.2f}%")):
        s = tile / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        im = pad_to(im, im.shape[1], tile)
        tiles.append(np.concatenate([label_bar(im.shape[1], cap, size=20, bold=False), im], 0))
    gap = np.full((tiles[0].shape[0], 12, 3), 255, np.uint8)
    body = np.concatenate(sum([[t, gap] for t in tiles], [])[:-1], 1)
    head = label_bar(body.shape[1], title, h=52, size=26)
    sub = label_bar(body.shape[1], info, h=36, size=19, fg=(102, 102, 102), bold=False)
    return np.concatenate([head, sub, body, np.full((24, body.shape[1], 3), 255, np.uint8)], 0)


def stack(rows, footer=None):
    w = max(r.shape[1] for r in rows) + 40
    rows = [np.pad(r, ((0, 0), (20, w - 20 - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    if footer:
        rows.append(label_bar(w, footer, h=40, size=17, fg=(102, 102, 102), bold=False))
    img = np.concatenate(rows, 0)
    if img.shape[1] < 1600:
        img = np.pad(img, ((0, 0), (0, 1600 - img.shape[1]), (0, 0)), constant_values=255)
    return img


# ---------------------------------------------------------------- 4. 실패 사례
def fig_failures():
    S = scene_rows()
    chg = [r for r in S if r["kind"] == "변화"]
    used = set()
    # (a) r07 도메인 이동: r07 변화 장면 F1 오름차순, 동점은 tag 순, 상위 2개
    a = sorted([r for r in chg if r["space"] == "r07"], key=lambda r: (float(r["f1"]), r["tag"]))[:2]
    used |= {r["tag"] for r in a}
    RULES.append(("fail_r07_domain.png", "r07 변화 장면 중 base F1 오름차순(동점은 tag 사전순) 상위 2개", [r["tag"] + "_A" for r in a]))
    # (b) 오탐 최대: 모든 음성 쌍(B쌍 23 + 밝기 A쌍 6) 중 base 예측 면적 최대 1개
    neg = []
    for r in S:
        neg.append((float(r["B_area"]), r["tag"], "B", r))
        if r["kind"].startswith("밝기"):
            neg.append((float(r["A_area"]), r["tag"], "A", r))
    b = max(neg, key=lambda x: (x[0], x[1]))
    RULES.append(("fail_fp_max.png", "음성 29쌍 중 base 예측 면적 최대 1개", [f"{b[1]}_{b[2]}"]))
    # (c) 가는 물체 놓침: 나뭇가지 변화 장면 중 (a)에 쓰지 않은 것, F1 최저(동점 tag 순)
    c = sorted([r for r in chg if "나뭇가지" in r["memo"] and r["tag"] not in used], key=lambda r: (float(r["f1"]), r["tag"]))[0]
    RULES.append(("fail_thin_miss.png", "나뭇가지(가는 물체) 변화 장면 중 (a)에 쓰지 않은 것의 base F1 최저 1개(동점 tag 순)", [c["tag"] + "_A"]))

    rows = [case_row(r["tag"], "A", f"r07 도메인 이동: {r['tag']} ({r['memo']})",
                     f"base F1 {float(r['f1']):.2f} · 정답 면적 {float(r['area_ratio_gt'])*100:.2f}% · 예측 면적 {float(r['A_area'])*100:.2f}%") for r in a]
    save_img(stack(rows, "노랑 = 정답, 빨강 = 예측. 규칙: r07 변화 장면 중 F1 최저 2개(동점은 이름순). 사진은 공개본(긴 변 2048)."), "fail_r07_domain.png")
    pair_name = "B (전 → 변화 없음 사진)" if b[2] == "B" else "A (전 → 밝기만 바꾼 사진)"
    row = case_row(b[1], b[2], f"오탐 면적 최대: {b[1]} {pair_name}",
                   f"정답은 변화 없음 · base 예측 면적 {b[0]*100:.2f}% (오탐 기준 0.05%)")
    save_img(stack([row], "규칙: 음성 29쌍 중 예측 면적 최대 1쌍. 빨강 = 예측."), "fail_fp_max.png")
    row = case_row(c["tag"], "A", f"가는 물체 놓침: {c['tag']} ({c['memo']})",
                   f"base F1 {float(c['f1']):.2f} · 정답 면적 {float(c['area_ratio_gt'])*100:.2f}% · 예측 면적 {float(c['A_area'])*100:.2f}%")
    save_img(stack([row], "규칙: 나뭇가지 장면 중 위 r07 사례에 쓰지 않은 것의 F1 최저 1개. 노랑 = 정답, 빨강 = 예측."), "fail_thin_miss.png")
    return a, b, c


# ---------------------------------------------------------------- 5. VLM 텍스트 패널
def draw_text_block(draw, xy, text, width_chars, font, fill, marks=(), line_h=30, mark_fill=(214, 40, 40)):
    x, y = xy
    for para in text.split("\n"):
        para = para.rstrip()
        lines = textwrap.wrap(para, width_chars) or [""]
        for ln in lines:
            hit = any(m in ln for m in marks)
            if hit:
                bb = draw.textbbox((x, y), ln, font=font)
                draw.rectangle((bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3), fill=(253, 230, 226))
            draw.text((x, y), ln, font=font, fill=mark_fill if hit else fill)
            y += line_h
    return y


def fig_vlm_cases():
    T = {json.loads(l)["id"]: json.loads(l) for l in open("report_data/test.jsonl", encoding="utf-8")}
    Z = {json.loads(l)["id"]: json.loads(l) for l in open("logs/vlm_gen/zeroshot_img_test.jsonl", encoding="utf-8")}
    F = {json.loads(l)["id"]: json.loads(l) for l in open("logs/vlm_gen/ft_img_test.jsonl", encoding="utf-8")}
    sys.path.insert(0, ".")
    from vlm_metrics import score
    cats = {"spell": [], "extra": [], "leak": []}
    for i in sorted(Z):
        z = Z[i]; s = score(z["gen"], T[i]["facts"], z["truncated"])
        if "찰힘" in z["gen"]:
            cats["spell"].append(i)
        if not s["more_note_ok"]:
            cats["leak" if ("k건" in z["gen"] or "m건" in z["gen"]) else "extra"].append(i)
    pick = {k: v[0] for k, v in cats.items()}
    RULES.append(("vlm_zeroshot_vs_ft.png", "제로샷(이미지+JSON) 합성 test 생성문을 id 사전순으로 훑어 유형별 첫 사례: "
                  "철자='찰힘' 포함, 추가 감지=추가 감지 문구 지표 실패 중 규칙 문장(k건/m건) 미포함, 유출=지표 실패 중 'k건' 또는 'm건' 포함. "
                  f"(해당 건수: 철자 {len(cats['spell'])}, 추가 감지 {len(cats['extra'])}, 유출 {len(cats['leak'])})",
                  [pick["spell"], pick["extra"], pick["leak"]]))
    spec = [("spell", "① 철자 오류", ["찰힘"]), ("extra", "② 없는 ‘추가 감지’ 주장", ["건이 더 감지"]), ("leak", "③ 프롬프트 규칙 문장 유출", ["k건", "n_detected", "k = 0"])]
    W, colw = 2000, 900
    f_t, f_h, f_b, f_s = pil_font(34, True), pil_font(25, True), pil_font(21), pil_font(18)
    blocks = []
    for key, title, marks in spec:
        i = pick[key]
        fc = T[i]["facts"]
        img = Image.new("RGB", (W, 900), "white"); d = ImageDraw.Draw(img)
        d.text((40, 20), f"{title}   ·   {i}", font=f_h, fill=(25, 25, 25))
        fj = json.dumps({"n_detected": fc["n_detected"], "n_listed": fc["n_listed"],
                         "items": [{k: it[k] for k in ("id", "type", "position", "size", "area_pct", "confidence_level")} for it in fc["items"]]},
                        ensure_ascii=False)
        y = draw_text_block(d, (40, 62), "입력 JSON: " + fj, 150, f_s, (102, 102, 102), line_h=26)
        y0 = y + 10
        for cx, lab, txt, mk in ((40, "제로샷 (파인튜닝 전)", Z[i]["gen"], marks), (40 + colw + 60, "QLoRA 파인튜닝 (이미지+JSON)", F[i]["gen"], ())):
            d.text((cx, y0), lab, font=f_h, fill=(37, 125, 224) if mk == () else (214, 40, 40))
            txt = re.sub(r"[ \t]+\n", "\n", txt); txt = re.sub(r"\n{2,}", "\n", txt).strip()
            yy = draw_text_block(d, (cx, y0 + 40), txt, 40, f_b, (25, 25, 25), marks=mk, line_h=31)
            y = max(y, yy)
        d.line((40 + colw + 30, y0, 40 + colw + 30, y), fill=(229, 229, 229), width=2)
        blocks.append(np.array(img)[:y + 30])
    head = Image.new("RGB", (W, 110), "white"); d = ImageDraw.Draw(head)
    d.text((40, 18), "같은 입력에서 제로샷 vs 파인튜닝 리포트 (Qwen3-VL-2B, 합성 test)", font=f_t, fill=(25, 25, 25))
    d.text((40, 68), "빨간 줄 = 오류가 있는 줄. 사례는 오류 유형별로 id 순 첫 번째(골라 쓰지 않음). 제로샷 오류 건수(112건 중): "
           f"철자 {len(cats['spell'])} · 추가 감지 {len(cats['extra'])} · 문장 유출 {len(cats['leak'])}", font=f_s, fill=(102, 102, 102))
    sep = np.full((3, W, 3), 229, np.uint8)
    img = np.concatenate([np.array(head)] + sum([[b, sep] for b in blocks], [])[:-1], 0)
    save_img(img, "vlm_zeroshot_vs_ft.png")
    return pick, cats


# ---------------------------------------------------------------- 6. 실제 사진 리포트 예시 (사후 수정 0.05%)
def fig_real_reports():
    root = Path("real_reports/base_minarea")
    G = list(csv.DictReader(open(root / "gt_overlap_ft_img.csv", encoding="utf-8-sig")))
    R = {json.loads(l)["id"]: json.loads(l) for l in open(root / "ft_img_real.jsonl", encoding="utf-8")}
    G.sort(key=lambda r: r["id"])
    neg = lambda r: r["kind"] in ("same", "brightness")
    sel = [
        ("ok", "변화 성공", "변화 쌍 중 항목이 모두 정답과 겹친 것(hit_items = n_items ≥ 1) id 순 첫 번째",
         next(r for r in G if r["kind"] == "change" and int(r["n_items"]) >= 1 and r["hit_items"] == r["n_items"])),
        ("miss", "변화 놓침", "변화 쌍 중 '변화 없음'으로 쓴 것 id 순 첫 번째",
         next(r for r in G if r["kind"] == "change" and r["says_none"] == "1")),
        ("none", "변화 없음 정상", "음성 쌍(같은 사진·밝기) 중 '변화 없음'으로 쓴 것 id 순 첫 번째",
         next(r for r in G if neg(r) and r["says_none"] == "1")),
        ("fp", "오탐 항목 남음", "음성 쌍 중 항목이 1개 이상 남은 것 가운데 예측 면적 최대",
         max((r for r in G if neg(r) and int(r["n_items"]) >= 1), key=lambda r: (float(r["pred_area_pct"]), r["id"]))),
    ]
    f_h, f_b, f_s = pil_font(30, True), pil_font(23), pil_font(19)
    out = []
    for key, title, rule, r in sel:
        assert r["space"] in PUBLIC
        RULES.append((f"real_report_{key}.png", f"사후 수정(min-area 0.05%) 실제 사진 리포트: {rule}", [r["id"]]))
        ov = rd_rgb(root / "overlay" / f"{r['id']}.jpg")
        s = 760 / max(ov.shape[:2]); ov = cv2.resize(ov, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        W, H = 1800, ov.shape[0] + 190
        img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
        kind = {"change": "변화 있음(정답 있음)", "same": "변화 없음(같은 장면 재촬영)", "brightness": "변화 없음(밝기만 다름)"}[r["kind"]]
        d.text((40, 20), f"{title}  ·  {r['id']}", font=f_h, fill=(25, 25, 25))
        obj = f", 대용 물체 = {r['memo']}" if r["kind"] == "change" else ""
        d.text((40, 66), f"실제 상황: {kind}{obj} · 예측 면적 {float(r['pred_area_pct']):.3f}% · "
                         f"리포트 항목 {r['n_items']}개 중 정답과 겹침 {r['hit_items']}개", font=f_s, fill=(102, 102, 102))
        img.paste(Image.fromarray(ov), (40, 120))
        txt = R[r["id"]]["gen"]
        draw_text_block(d, (40 + ov.shape[1] + 50, 130), txt, 38, f_b, (25, 25, 25), line_h=36)
        d.text((40, H - 34), "오버레이 = 리포트 입력 이미지(ChangeNet base 예측, 0.05% 미만 성분 제거). 리포트 = QLoRA 파인튜닝(이미지+JSON) 생성문 전문.",
               font=pil_font(16), fill=(102, 102, 102))
        out.append((key, r["id"]))
        save_img(np.array(img), f"real_report_{key}.png")
    return out


# ---------------------------------------------------------------- 7. 데이터 구성
def fig_data():
    man = [json.loads(l) for l in open("synth/manifest.jsonl", encoding="utf-8")]
    P = list(csv.DictReader(open("real_pairs/pairs.csv", encoding="utf-8-sig")))
    sp = list(PUBLIC)
    syn_d = [sum(r["space"] == s and not r["is_negative"] for r in man) for s in sp]
    syn_n = [sum(r["space"] == s and r["is_negative"] for r in man) for s in sp]
    real_c = [sum(r["space"] == s and "밝기" not in r["memo"] for r in P) for s in sp]           # 변화 A쌍
    real_n = [2 * sum(r["space"] == s for r in P) - c for s, c in zip(sp, real_c)]                # B쌍 + 밝기 A쌍
    split = {"r05": "학습", "r06": "val + 실제 평가", "r07": "test + 실제 평가"}
    hidden = sum(r["space"] not in PUBLIC for r in man)
    fig, ax = plt.subplots(figsize=(16, 7.5))
    y = np.arange(len(sp))[::-1]
    h = 0.36
    ax.barh(y + h / 2, syn_d, h, color=BLUE, label="합성 쌍: 훼손 있음", edgecolor="white", lw=2)
    ax.barh(y + h / 2, syn_n, h, left=syn_d, color="#9cc3f0", label="합성 쌍: hard negative(시점·조명만)", edgecolor="white", lw=2)
    ax.barh(y - h / 2, real_c, h, color=ORANGE, label="실제 쌍: 변화 있음", edgecolor="white", lw=2)
    ax.barh(y - h / 2, real_n, h, left=real_c, color="#f9b995", label="실제 쌍: 변화 없음(재촬영·밝기)", edgecolor="white", lw=2)
    for yi, a, b, c, d in zip(y, syn_d, syn_n, real_c, real_n):
        ax.text(a + b + 1.5, yi + h / 2, f"합성 {a + b}", va="center", fontsize=13, color=INK)
        ax.text(c + d + 1.5, yi - h / 2, f"실제 {c + d}" if c + d else "실제 0", va="center", fontsize=13, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([f"{s}\n({split[s]})" for s in sp], fontsize=14)
    ax.set_xlabel("쌍 수", color=INK); style(ax); ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False, fontsize=12.5)
    tot_s, tot_r = sum(syn_d) + sum(syn_n), sum(real_c) + sum(real_n)
    ax.set_title(f"공개 공간(r05~r07) 데이터 구성: 합성 {tot_s}쌍 vs 실제 평가 {tot_r}쌍 (변화 {sum(real_c)} · 음성 {sum(real_n)})",
                 loc="left", fontsize=17, color=INK)
    fig.text(0.01, 0.015, f"학습에는 비공개 공간 4곳(r01~r04)의 합성 {hidden}쌍도 쓰였으나 그림·공개본에서는 제외했다. 실제 쌍은 대용 물체(나뭇가지·휴지)로 만든 변화다.",
             fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save_fig(fig, "data_composition.png"), dict(syn_d=syn_d, syn_n=syn_n, real_c=real_c, real_n=real_n, hidden=hidden)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(exist_ok=True)
    fig_seed_dots(); fig_val_scatter(); fig_ablation_table()
    fig_failures(); fig_vlm_cases(); fig_real_reports(); fig_data()
    md = ["# 그림 사례 선택 규칙 (make_figures.py가 자동 기록)", "",
          f"생성 {time.strftime('%Y-%m-%d %H:%M')}. 사진은 공개 공간 r06·r07만 사용(r01~r04 미포함, 실행 중 assert로 확인). "
          "실패 사례는 최종 모델 base의 원본 평가(`results/base_scenes.csv`) 기준. 결과를 본 뒤 규칙을 바꾸지 않았다.", "",
          "| 그림 | 규칙 | 선택된 pair id |", "|---|---|---|"]
    for f, rule, ids in RULES:
        md.append(f"| {f} | {rule} | {', '.join(ids)} |")
    md += ["", "## 생성 파일", ""] + [f"- {p}" for p in WRITTEN]
    p = fresh(OUT / "RULES.md")
    open(p, "x", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
