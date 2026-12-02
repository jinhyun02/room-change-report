#!/usr/bin/env python3
"""리포트 사람 평가용 시트(블라인드). GPU 사용 안 함, 원본 수정 안 함.
python make_rating_sheet.py
- 실제 사진: real_reports/base_minarea/ft_img_real.jsonl (사후 수정 min-area 0.05%, 46쌍)에서 10건
- 합성 test: logs/vlm_gen/ft_img_test.jsonl (QLoRA 파인튜닝 이미지+JSON, 112건)에서 10건
- 추출: random.Random(SEED). id를 사전순 정렬한 뒤 실제에서 sample(10), 이어서 같은 rng로 합성에서 sample(10),
  다시 같은 rng로 20건 순서를 섞어 item_01~item_20 번호를 매긴다.
- 출력: results/report_rating/{sheet.md, rating.csv, img/item_XX_before.jpg, img/item_XX_after_overlay.jpg}
  출처 대응표는 results/report_rating_key/key.csv (평가가 끝날 때까지 열지 않는다).
"""
import argparse, csv, json, random, shutil, time
from pathlib import Path

import cv2
import numpy as np

SEED = 20261201
N_REAL, N_SYN = 10, 10
OUT, KEY = Path("results/report_rating"), Path("results/report_rating_key")
MAXSIDE = 1024


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def save_resized(src, dst):
    im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
    s = MAXSIDE / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])   # 재인코딩으로 원본 파일명·메타데이터를 남기지 않는다


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for d in (OUT, KEY):
        if d.exists():
            raise SystemExit(f"{d} 가 이미 있음 -> 멈춤(덮어쓰지 않음)")
    rng = random.Random(SEED)
    real = {r["id"]: r for r in jl("real_reports/base_minarea/ft_img_real.jsonl")}
    real_f = {r["id"]: r for r in jl("real_reports/base_minarea/facts.jsonl")}
    pairs = {f"{r['space']}_{r['scene']}": r for r in csv.DictReader(open("publish/real_pairs/pairs.csv", encoding="utf-8-sig"))}
    syn = {r["id"]: r for r in jl("logs/vlm_gen/ft_img_test.jsonl")}
    syn_t = {r["id"]: r for r in jl("report_data/test.jsonl")}
    man = {r["id"]: r for r in jl("synth/manifest.jsonl")}
    pick_real = rng.sample(sorted(real), N_REAL)
    pick_syn = rng.sample(sorted(syn), N_SYN)
    items = [("real", i) for i in pick_real] + [("synth", i) for i in pick_syn]
    rng.shuffle(items)

    (OUT / "img").mkdir(parents=True); KEY.mkdir(parents=True)
    md = ["# 리포트 사람 평가 시트 (블라인드)", "",
          f"작성 {time.strftime('%Y-%m-%d %H:%M')}. 20건, 순서는 무작위. 이미지 이름에는 출처·모델·설정을 넣지 않았다. "
          "출처 대응표(`results/report_rating_key/key.csv`)는 평가를 마칠 때까지 열지 않는다.", "",
          "## 평가 기준 (각 항목을 읽기 전에 먼저 확인)", "",
          "- **사실 일치 (O/X)**: 리포트의 [상세] 항목(개수·위치·크기)과 '변화 없음' 판단이 **전/후 사진에서 보이는 실제 변화**와 맞으면 O, "
          "하나라도 틀리면 X. 유형 이름(긁힘·얼룩 등)은 실제 물체(나뭇가지·휴지)와 다를 수 있으므로 **유형은 보지 않는다**. "
          "애매하면 X로 하고 메모에 이유를 적는다.",
          "- **읽기 쉬움 (1~5)**: 1 = 무슨 말인지 다시 읽어야 함, 3 = 이해되나 어색하거나 장황함, 5 = 한 번에 이해되고 군더더기 없음. "
          "사실 일치와 무관하게 문장만 본다.",
          "- **증빙 활용도 (1~5)**: 이 리포트를 사진과 함께 입주·퇴거 확인서에 첨부한다고 할 때. 1 = 쓸 수 없음(틀리거나 오해 소지), "
          "3 = 사람이 고쳐서 쓸 수 있음, 5 = 그대로 첨부 가능. 사실이 틀리면 3 이하로 한다.",
          "- **메모**: X 이유, 놓친 변화, 지어낸 항목 등 자유롭게.",
          "- 오버레이 그림의 번호 윤곽은 모델이 찾은 영역이다(리포트 항목 번호와 같다). 입력은 `rating.csv`의 빈 칸에 적는다.", "",
          f"추출 규칙: `make_rating_sheet.py`, 시드 {SEED}. 실제 사진 리포트 46건·합성 test 리포트 112건을 각각 id 사전순 정렬 후 "
          f"`random.Random({SEED})`로 {N_REAL}건·{N_SYN}건 sample, 같은 rng로 20건 순서를 섞음.", ""]
    rows, keys = [], []
    for k, (src, i) in enumerate(items, 1):
        tag = f"item_{k:02d}"
        if src == "real":
            r = real_f[i]
            p = pairs[f"{r['space']}_{r['scene']}"]
            before = Path("publish/real_pairs") / p["before"]
            ov = Path("real_reports/base_minarea") / r["image"]
            text = real[i]["gen"]
            setting = "실제 사진 · ChangeNet base · min-area 0.05% · QLoRA ft_img"
        else:
            t = syn_t[i]
            before = Path("synth") / man[t["src_id"]]["before"]
            ov = Path("report_data") / t["image"]
            text = syn[i]["gen"]
            setting = f"합성 test · 정답 마스크 기반 facts(perturbed={t['perturbed']}) · QLoRA ft_img"
        assert i[:3] in ("r05", "r06", "r07"), i
        save_resized(before, OUT / "img" / f"{tag}_before.jpg")
        save_resized(ov, OUT / "img" / f"{tag}_after_overlay.jpg")
        md += [f"## {tag}", "", f"| 전 | 후 + 모델이 찾은 영역 |", "|---|---|",
               f"| ![](img/{tag}_before.jpg) | ![](img/{tag}_after_overlay.jpg) |", "", "```", text.strip(), "```", "",
               "- 사실 일치 (O/X): ___   읽기 쉬움 (1~5): ___   증빙 활용도 (1~5): ___", "- 메모:", ""]
        rows.append({"item": tag, "fact_match_OX": "", "readability_1to5": "", "evidence_1to5": "", "memo": ""})
        keys.append({"item": tag, "source": src, "id": i, "setting": setting})
    open(OUT / "sheet.md", "x", encoding="utf-8").write("\n".join(md))
    with open(OUT / "rating.csv", "x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(KEY / "key.csv", "x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(keys[0])); w.writeheader(); w.writerows(keys)
    print(f"-> {OUT}/sheet.md, {OUT}/rating.csv, {OUT}/img/ ({len(items)*2}장), key: {KEY}/key.csv")


if __name__ == "__main__":
    main()
