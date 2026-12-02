"""변화 마스크 -> 구조화된 사실(JSON) -> 한국어 리포트. 학습 데이터 생성과 추론이 같은 코드를 쓴다.

핵심 원칙: 리포트의 모든 사실은 facts(JSON)에서만 나온다. 항목 줄은 고정 형식이라 파싱해서 일관성을 잴 수 있다.
"""
import re
import cv2
import numpy as np

TYPE_KO = {1: "긁힘", 2: "얼룩", 3: "곰팡이", 4: "찍힘·파손", 5: "낙서"}      # synth_damage.TYPE_ID 순서와 같음
SURFACE_KO = {"wall": "벽", "floor": "바닥", "door": "문", "window": "창틀", "pillar": "기둥",
              "sink": "싱크대", "bath": "욕실 벽면", "furniture": "가구"}
COLORS = {1: (255, 60, 60), 2: (255, 170, 0), 3: (60, 200, 60), 4: (60, 120, 255), 5: (200, 60, 255)}   # RGB
MIN_AREA = 0.00005          # 전체 면적 대비 최소 성분 크기 (긴 변 1024 기준 약 40px)
MAX_ITEMS = 5


def position_ko(bbox, w, h):
    cx, cy = (bbox[0] + bbox[2] / 2) / w, (bbox[1] + bbox[3] / 2) / h
    px = "왼쪽" if cx < 0.33 else "오른쪽" if cx > 0.66 else "중앙"
    py = "상단" if cy < 0.33 else "하단" if cy > 0.66 else "중간"
    if px == "중앙" and py == "중간":
        return "중앙"
    if py == "중간":
        return px
    if px == "중앙":
        return py
    return f"{px} {py}"


def size_ko(bbox, w, h):
    diag = (bbox[2] ** 2 + bbox[3] ** 2) ** 0.5 / (w ** 2 + h ** 2) ** 0.5
    return "작은" if diag < 0.06 else "중간 크기의" if diag < 0.18 else "넓은"


def band(conf):
    return "높음" if conf >= 0.8 else "보통" if conf >= 0.6 else "낮음"


def components(idx_mask):
    """클래스 인덱스 마스크 -> 성분 리스트(면적 큰 순). 유형별로 가까운 조각을 닫기 연산으로 묶는다.
    곰팡이는 작은 점이 흩어지므로 훨씬 크게 묶는다."""
    h, w = idx_mask.shape
    m = max(h, w)
    out = []
    for cls in range(1, 6):
        fg = (idx_mask == cls).astype(np.uint8)
        if not fg.any():
            continue
        k = max(3, int(round(m / (18 if cls == 3 else 200))) | 1)
        closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab = cv2.connectedComponents(closed, connectivity=8)
        for i in range(1, n):
            comp = (lab == i) & (fg > 0)
            a = int(comp.sum())
            if a / (h * w) < MIN_AREA:
                continue
            ys, xs = np.nonzero(comp)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
            out.append({"cls": cls, "bbox": bbox, "area": a / (h * w), "mask": comp})
    out.sort(key=lambda c: -c["area"])
    return out


def build_facts(idx_mask, surface, confs=None):
    """confs: 성분(면적 큰 순)별 확신도 0~1 리스트. None이면 1.0."""
    h, w = idx_mask.shape
    comps = components(idx_mask)
    items = []
    for i, c in enumerate(comps[:MAX_ITEMS]):
        conf = float(confs[i]) if confs is not None and i < len(confs) else 1.0
        items.append({"id": i + 1, "type": TYPE_KO[c["cls"]], "position": position_ko(c["bbox"], w, h),
                      "size": size_ko(c["bbox"], w, h), "area_pct": round(c["area"] * 100, 2),
                      "confidence": round(conf, 2), "confidence_level": band(conf)})
    return {"surface": SURFACE_KO.get(surface, "표면"), "n_detected": len(comps), "n_listed": len(items), "items": items}, comps[:MAX_ITEMS]


# --------------------------------------------------------------------------- 문장 생성 (정답을 바꾸지 않는 표현 변형만)
SUMMARY_NONE = [
    "{s}에서 두 사진을 비교한 결과, 훼손으로 볼 만한 변화는 확인되지 않았습니다.",
    "{s}에 대한 입주·퇴거 사진 비교에서 변화가 감지되지 않았습니다.",
    "{s} 비교 결과 새로 생긴 훼손은 발견되지 않았습니다.",
]
SUMMARY_SOME = [
    "{s}에서 총 {n}건의 변화가 감지되었습니다.",
    "{s} 비교 결과 {n}건의 훼손 의심 변화가 확인되었습니다.",
    "입주 시점 대비 {s}에서 {n}건의 변화가 나타났습니다.",
]
NOTE_NONE = ["조명과 촬영 각도 차이는 훼손으로 분류하지 않았습니다.", "밝기나 시점 차이만 있는 부분은 변화로 보지 않았습니다."]
NOTE_LOW = ["{ids}번 항목은 신뢰도가 낮아 조명이나 촬영 각도의 영향일 수 있으니 현장 확인이 필요합니다.",
            "신뢰도가 낮은 {ids}번 항목은 오탐 가능성이 있어 직접 확인해 주세요."]
NOTE_MORE = "표시된 항목 외에 {k}건이 더 감지되었으나 상위 {m}건만 기재했습니다."
DISCLAIMER = "본 리포트는 사진 비교 기반의 자동 분석 초안이며 책임 소재를 판단하지 않습니다. 최종 확인은 관리자가 합니다."


def render_report(facts, rng):
    s, items = facts["surface"], facts["items"]
    lines = ["[요약]"]
    if not items:
        lines.append(SUMMARY_NONE[rng.integers(len(SUMMARY_NONE))].format(s=s))
    else:
        lines.append(SUMMARY_SOME[rng.integers(len(SUMMARY_SOME))].format(s=s, n=facts["n_detected"]))
        lines.append("[상세]")
        for it in items:
            lines.append(f"{it['id']}. {it['position']}에 {it['size']} {it['type']}, 면적 약 {it['area_pct']:.2f}%, 신뢰도 {it['confidence_level']}")
    lines.append("[유의사항]")
    if not items:
        lines.append(NOTE_NONE[rng.integers(len(NOTE_NONE))])
    else:
        low = [str(it["id"]) for it in items if it["confidence_level"] == "낮음"]
        if low:
            lines.append(NOTE_LOW[rng.integers(len(NOTE_LOW))].format(ids=", ".join(low)))
        if facts["n_detected"] > facts["n_listed"]:
            lines.append(NOTE_MORE.format(k=facts["n_detected"] - facts["n_listed"], m=facts["n_listed"]))
    lines.append(DISCLAIMER)
    return "\n".join(lines)


ITEM_RE = re.compile(r"^(\d+)\. (.+?)에 (작은|중간 크기의|넓은) (.+?), 면적 약 ([\d.]+)%, 신뢰도 (높음|보통|낮음)\s*$", re.M)


def parse_report(text):
    """생성된 리포트의 항목 줄을 사실로 되돌린다 (일관성·환각 평가용)."""
    items = [{"id": int(m[1]), "position": m[2], "size": m[3], "type": m[4], "area_pct": float(m[5]), "confidence_level": m[6]}
             for m in ITEM_RE.finditer(text)]
    nm = re.search(r"총 (\d+)건|(\d+)건의", text)
    return {"items": items, "n_detected": int(next(g for g in nm.groups() if g)) if nm else 0,
            "says_none": ("[상세]" not in text)}


def draw_overlay(after_rgb, idx_mask, comps, long_side=640):
    """윤곽선 + 항목 번호를 얹은 after 이미지 (VLM 입력)."""
    h, w = idx_mask.shape
    img = after_rgb.copy()
    th = max(2, int(round(max(h, w) / 300)))
    for i, c in enumerate(comps):
        cnts, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, COLORS[c["cls"]], th)
        x, y = c["bbox"][0], max(c["bbox"][1] - 4, int(th * 8))
        cv2.putText(img, str(i + 1), (x, y), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, max(h, w) / 900), COLORS[c["cls"]], th, cv2.LINE_AA)
    s = long_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
