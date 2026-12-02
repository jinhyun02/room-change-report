"""생성 리포트를 parse_report로 되돌려 facts(JSON)와 비교한다.
사용: .venv-vlm/bin/python vlm_metrics.py --gt report_data/test.jsonl --gen template=logs/vlm_gen/template_test.jsonl ... --out results/vlm_summary.md
판정 규칙 (요약표 아래에도 출력):
- 형식 실패: [요약]/[유의사항] 없음, 항목이 있는데 [상세] 없음, [상세] 안의 '숫자.' 줄이 항목 정규식에 안 맞음, 또는 길이 초과로 잘림.
- 항목 대응: 같은 번호(id)끼리 비교. 속성 정확도(유형·위치·크기·신뢰도 단계·area_pct)의 분모는 JSON 항목 수(누락은 오답).
- area_pct 정확 일치: 소수 둘째 자리까지 같음(|차| < 0.005).
- 환각 항목: 생성 항목 중 (유형, 위치)가 같은 JSON 항목이 없는 것 (1:1 매칭). 분모 = 생성 항목 수.
- 누락 항목: JSON 항목 중 (유형, 위치)가 같은 생성 항목이 없는 것. 분모 = JSON 항목 수.
  (유형을 잘못 쓰면 환각 1 + 누락 1로 센다.)
- 총 건수 문장: parse_report의 n_detected == JSON n_detected, 그리고 '변화 없음' 여부 일치.
- 저신뢰 안내: [유의사항]에서 '낮' 이 들어간 줄의 번호 집합 == JSON의 신뢰도 낮음 항목 번호 집합.
- 면책 문구: 정확 일치 / '책임 소재를 판단하지 않' 포함.
- 추가 감지 문구(11/29 추가): [유의사항]의 'N건이 더'(또는 '외에') 주장이 JSON과 맞는지.
  n_detected > n_listed면 N == n_detected - n_listed (그리고 '상위 M건'이 있으면 M == n_listed), 아니면 그런 문구가 없어야 맞음.
"""
import argparse, csv, json, os, re, time
from collections import defaultdict

from report_facts import ITEM_RE, parse_report
from vlm_common import DISCLAIMER, read_jsonl


def fresh(path):
    """기존 파일을 덮어쓰지 않도록, 있으면 시각 접미사를 붙인 새 경로."""
    if not os.path.exists(path):
        return path
    b, e = os.path.splitext(path)
    return f"{b}_{time.strftime('%m%d_%H%M%S')}{e}"


def section(text, name):
    m = re.search(rf"\[{name}\](.*?)(?=\n\[|\Z)", text, re.S)
    return m.group(1) if m else None


def score(text, facts, truncated=False):
    p = parse_report(text)
    G, P = facts["items"], p["items"]
    detail = section(text, "상세")
    note = section(text, "유의사항")
    bad_lines = 0
    if detail:
        for ln in detail.strip().splitlines():
            if re.match(r"^\s*\d+\.", ln) and not ITEM_RE.match(ln.strip()):
                bad_lines += 1
    fmt_fail = ("[요약]" not in text or note is None or (bool(G) and detail is None) or bad_lines > 0 or truncated)
    pid = {}
    for it in P:
        pid.setdefault(it["id"], it)
    attr = {k: 0 for k in ("type", "position", "size", "confidence_level", "area")}
    for g in G:
        q = pid.get(g["id"])
        if not q:
            continue
        for k in ("type", "position", "size", "confidence_level"):
            attr[k] += int(q[k] == g[k])
        attr["area"] += int(abs(q["area_pct"] - g["area_pct"]) < 0.005)
    pool = [(g["type"], g["position"]) for g in G]
    halluc = 0
    for q in P:
        key = (q["type"], q["position"])
        if key in pool:
            pool.remove(key)
        else:
            halluc += 1
    missing = len(pool)
    total_ok = (p["n_detected"] == facts["n_detected"]) and (p["says_none"] == (len(G) == 0)) if G else (p["says_none"] and not P)
    low = {str(g["id"]) for g in G if g["confidence_level"] == "낮음"}
    said = set()
    if note:
        for ln in note.splitlines():
            if "낮" in ln and "책임" not in ln:
                said |= set(re.findall(r"\d+(?=번|,|\s|및|과|와)", ln))
    extra = facts["n_detected"] - facts["n_listed"]
    km = re.search(r"(\d+)\s*건이?\s*더", note or "")
    claim = int(km.group(1)) if km else (-1 if note and "외에" in note else 0)   # -1: 숫자 없는 '외에' 주장
    mm = re.search(r"상위\s*(\d+)\s*건", note or "")
    more_ok = claim == extra and (extra == 0 or mm is None or int(mm.group(1)) == facts["n_listed"])
    return {"fmt_fail": int(fmt_fail), "count_match": int(len(P) == len(G)), "n_gt": len(G), "n_pred": len(P),
            **{f"ok_{k}": v for k, v in attr.items()}, "halluc": halluc, "missing": missing,
            "any_halluc": int(halluc > 0), "total_ok": int(total_ok), "low_note_ok": int(said == low), "more_note_ok": int(more_ok),
            "disc_exact": int(DISCLAIMER in text), "disc_kw": int("책임 소재를 판단하지 않" in text),
            "truncated": int(truncated)}


def agg(rs):
    n = len(rs)
    if not n:
        return None
    s = lambda k: sum(r[k] for r in rs)
    ngt, npred = s("n_gt"), s("n_pred")
    d = lambda a, b: a / b if b else float("nan")
    return {"n": n, "fmt_fail": s("fmt_fail") / n, "count_match": s("count_match") / n,
            "type": d(s("ok_type"), ngt), "position": d(s("ok_position"), ngt), "size": d(s("ok_size"), ngt),
            "conf": d(s("ok_confidence_level"), ngt), "area": d(s("ok_area"), ngt),
            "total_ok": s("total_ok") / n, "halluc": d(s("halluc"), npred), "any_halluc": s("any_halluc") / n,
            "missing": d(s("missing"), ngt), "low_note": s("low_note_ok") / n,
            "more_note": s("more_note_ok") / n if "more_note_ok" in rs[0] else float("nan"),
            "disc_exact": s("disc_exact") / n, "disc_kw": s("disc_kw") / n, "truncated": s("truncated") / n,
            "n_gt_items": ngt, "n_pred_items": npred}


COLS = [("fmt_fail", "형식 실패↓"), ("count_match", "개수 일치"), ("type", "유형"), ("position", "위치"), ("size", "크기"),
        ("conf", "신뢰도 단계"), ("area", "area 정확"), ("total_ok", "총 건수 문장"), ("halluc", "환각 항목↓"),
        ("any_halluc", "환각 포함 샘플↓"), ("missing", "누락 항목↓"), ("low_note", "저신뢰 안내"), ("more_note", "추가 감지 문구"),
        ("disc_exact", "면책 정확"), ("disc_kw", "면책 포함")]
SHORT = ["fmt_fail", "count_match", "type", "position", "area", "total_ok", "halluc", "missing"]


def fmt(v):
    return "-" if v != v else f"{v*100:.1f}"


def table(res, cols, title_col="방법"):
    hdr = f"| {title_col} | n | " + " | ".join(dict(COLS)[c] for c in cols) + " |"
    lines = [hdr, "|" + "---|" * (len(cols) + 2)]
    for name, m in res:
        if m is None:
            continue
        lines.append(f"| {name} | {m['n']} | " + " | ".join(fmt(m[c]) for c in cols) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="report_data/test.jsonl")
    ap.add_argument("--gen", nargs="+", required=True, help="name=path.jsonl")
    ap.add_argument("--out", default="results/vlm_summary.md")
    ap.add_argument("--title", default="리포트 생성 평가 (합성 test, 공간 r07)")
    ap.add_argument("--groups", default="perturbed,nbin", help="쉼표 구분. nbin=항목 수 0/1/2/3+")
    ap.add_argument("--logdir", default="logs")
    a = ap.parse_args()
    gt = {r["id"]: r for r in read_jsonl(a.gt)}
    allres, per_group, fails = [], defaultdict(list), {}
    raw = {}
    for spec in a.gen:
        name, path = spec.split("=", 1)
        if not os.path.exists(path):
            print("없음, 건너뜀:", path); continue
        gens = {g["id"]: g for g in read_jsonl(path)}
        missing_ids = [i for i in gt if i not in gens]
        rs = []
        for i, r in gt.items():
            if i not in gens:
                continue
            sc = score(gens[i]["gen"], r["facts"], gens[i].get("truncated", False))
            nl = r["facts"]["n_listed"]
            sc.update({"id": i, "perturbed": str(r.get("perturbed", "-")), "nbin": str(nl) if nl < 3 else "3+",
                       **{g: str(r.get(g, "-")) for g in a.groups.split(",") if g not in ("perturbed", "nbin")}})
            rs.append(sc)
        raw[name] = rs
        m = agg(rs)
        if missing_ids:
            m["note"] = f"생성 누락 {len(missing_ids)}건"
        allres.append((name, m))
        for g in a.groups.split(","):
            for v in sorted({r[g] for r in rs}):
                per_group[(g, v)].append((name, agg([r for r in rs if r[g] == v])))
        bad = [r for r in rs if r["fmt_fail"] or r["halluc"] or r["missing"] or not r["count_match"]]
        fails[name] = bad
        with open(fresh(os.path.join(a.logdir, f"vlm_metrics_{name}.csv")), "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
        with open(fresh(os.path.join(a.logdir, f"vlm_failures_{name}.md")), "x", encoding="utf-8") as f:
            f.write(f"# {name} 실패 사례 {len(bad)}/{len(rs)}건 (형식 실패·환각·누락·개수 불일치)\n\n")
            for r in bad[:40]:
                f.write(f"## {r['id']}  fmt_fail={r['fmt_fail']} halluc={r['halluc']} missing={r['missing']} "
                        f"n_gt={r['n_gt']} n_pred={r['n_pred']}\n")
                f.write("facts: " + json.dumps(gt[r['id']]["facts"], ensure_ascii=False) + "\n```\n" + gens[r["id"]]["gen"] + "\n```\n\n")

    md = [f"# {a.title}", "", f"생성: {time.strftime('%Y-%m-%d %H:%M')}, 정답: `{a.gt}`. 수치는 % (↓는 낮을수록 좋음).", ""]
    md += table(allres, [c for c, _ in COLS])
    for name, m in allres:
        if m and m.get("note"):
            md.append(f"- {name}: {m['note']}")
    for (g, v), res in sorted(per_group.items()):
        label = {"perturbed": f"교란={v}", "nbin": f"항목 수={v}"}.get(g, f"{g}={v}")
        md += ["", f"## {label}" + (" (n이 작아 참고만)" if res and res[0][1] and res[0][1]["n"] < 10 else "")]
        md += table(res, SHORT)
    md += ["", "## 판정 규칙", "```", __doc__.split("판정 규칙 (요약표 아래에도 출력):\n")[1].strip(), "```",
           "", "샘플별 결과: `logs/vlm_metrics_<name>.csv`, 실패 사례: `logs/vlm_failures_<name>.md`"]
    out = fresh(a.out)
    with open(out, "x", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    json.dump({n: m for n, m in allres}, open(out.replace(".md", ".json"), "x"), ensure_ascii=False, indent=1)
    print("\n".join(md)); print("->", out)


if __name__ == "__main__":
    main()
