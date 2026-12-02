#!/usr/bin/env python3
"""제출용 소스코드 압축파일 생성 + 점검 (GPU 사용 안 함, 기존 파일 수정 안 함).
python make_submission.py [--no-check] [--tmpdir DIR] [--final]
  -> submission/source_code.zip (이미 있으면 source_code_<날짜_시각>.zip)
  --final: zip에 들어갈 문서(.md·.txt·DATASET_PATH.txt)에 {{TODO 가 남아 있으면 zip을 만들지 않고 중단 (기본은 경고만)
python make_submission.py --with-data [--data-dir publish_v2]
  -> submission/source_code_with_data.zip : 위 소스 + publish_v2/ 를 zip 안 data/ 로, DATASET_PATH.txt 추가
     - publish/raw/(원본 사진 폴더)는 넣지 않는다.
     - 비공개 공간(r01~r04) 파일·레코드가 하나라도 있으면 중단한다(걸러서 넣지 않고 build 설정을 고치게 함).
     - 추가 평가 세트(r08·r09, *_extra 폴더) 파일이 있어도 중단한다(사진·마스크 비공개).
     - 넣기 전에 총 용량을 계산해 --max-gb(기본 1.8GB)를 넘으면 zip을 만들지 않고 용량 내역을 보여 준다.
포함(허용 목록): 루트의 LICENSE(필수), *.py·*.sh, README.md, docs_draft/filled/*.md, requirements-*.txt, REPRODUCE.md, RESULT_FILES(필수)
  - 루트 README.md·DATASET_CARD.md가 없으면 docs_draft/filled/의 같은 이름 파일을 zip 루트에도 넣는다(README의 상대 링크가
    루트와 원래 위치 양쪽에서 열리도록. 원래 위치의 사본도 그대로 넣음).
  - zip 루트에 README.md가, 데이터 포함 zip에는 DATASET_PATH.txt가 들어갈 예정이 아니면 zip을 만들지 않고 중단한다.
제외: 사진·마스크·체크포인트·가상환경·캐시·logs·backup·CLAUDE.md·publish*·데이터 폴더 전부(허용 목록에 없으므로),
      그리고 토큰·비밀번호로 보이는 문자열이 든 파일(내용 검사).
점검: 임시 폴더에 풀어서 .py는 --help(인자 없는 모듈은 import, 실행 코드가 최상위에 있는 스크립트는 문법·의존성만),
      .sh는 bash -n. CUDA_VISIBLE_DEVICES="" 로 CPU만 쓴다.
"""
import argparse, ast, os, re, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOP = "source_code"
VLM_SCRIPTS = {"train_vlm.py", "eval_vlm.py", "vlm_metrics.py", "vlm_common.py", "vlm_smoke.py",
               "vlm_genbench.py", "privacy_prep.py", "fill_cards.py"}
IMPORT_ONLY = {"report_facts.py", "vlm_common.py"}         # 모듈: import만 시험
NO_RUN = {"make_tables.py"}                                 # 최상위에서 바로 파일을 쓰므로 실행하지 않음
NEVER = {"CLAUDE.md", ".env", "blur_boxes.json", "publish_config.json"}
SECRET_RES = [re.compile(p) for p in (
    r"hf_[A-Za-z0-9]{30,}",                                  # Hugging Face 토큰
    r"gh[pousr]_[A-Za-z0-9]{30,}",                           # GitHub 토큰
    r"sk-[A-Za-z0-9_\-]{20,}",                               # API 키 형태
    r"(?i)(password|passwd|secret|api[_-]?key|token)\s*[=:]\s*['\"][^'\"\s]{6,}['\"]",
)]
SECRET_NAME = re.compile(r"(?i)(token|secret|credential|passw|\.env$|\.netrc$)")
HOME_SPACES = ("r01", "r02", "r03", "r04")                  # 비공개 공간
HOME_RE = re.compile(r"\br0[1234]_")
RESULT_FILES = ["results/summary_v2.md", "results/seed_summary.md", "results/publish_recheck.md",
                "results/vlm_summary_v2.md", "results/vlm_real_compare_minarea.md",
                "results/extra_protocol.md", "results/ensemble_v1.md", "results/operating_points.md",
                "results/dedup_negatives_v1.md",
                "results/newset_protocol.md", "results/newset_v1.md", "results/newset_raw.json"]
                # zip의 results/ (summary.md·extra_eval_raw.json은 넣지 않음)
EXTRA_SPACES = ("r08", "r09")                               # 추가 평가 세트(비공개): 사진·마스크를 zip에 넣지 않음
TODO_RE = re.compile(r"\{\{TODO")
DATA_EXCLUDE_DIRS = {"raw"}                                 # publish/raw = 원본 사진 폴더
STORE_EXT = {".jpg", ".jpeg", ".png"}                       # 이미 압축된 형식은 그대로 저장
DATASET_PATH_TXT = """데이터 위치 안내

1) Hugging Face 데이터셋 (공개용 데이터 원본 위치)
   https://huggingface.co/datasets/chojh/room-change-report-data

2) GitHub 저장소 (소스코드)
   https://github.com/jinhyun02/room-change-report

3) 이 zip 안의 데이터
   source_code/data/ = 공개용 데이터 폴더 {data_dir}/ 에서 원본 사진 폴더 raw/ 만 뺀 것 ({n_files}개 파일, {size_mb} MB)
     {data_dir}/ 생성 명령: .venv-vlm/bin/python privacy_prep.py build --config publish_config_r05_r07.json --out publish_v2
     (공개 공간 r05–r07만, 사진 긴 변 2048·JPEG 품질 92·EXIF 제거. 생성 기록은 data/PUBLISH_LOG.json)
     data/synth/        합성 변화 쌍 (before/after/mask, manifest.jsonl)
     data/real_pairs/   실제 평가 사진 쌍 (+ pairs.csv), data/real_masks_blind/ 정답 마스크
     data/report_data/  리포트 생성 학습 데이터 (jsonl + overlay/)
     data/PUBLISH_LOG.json  공개본 생성 기록(포함 공간, 축소 크기, 메타데이터 검사 결과)
   - 포함 공간: {spaces}. 나머지 공간(r01–r04)은 비공개라 포함하지 않는다.
   - 추가 평가 세트(r08·r09, real_pairs_extra/·real_masks_extra/)의 사진·마스크는 비공개라 넣지 않았다(결과 파일 results/newset_*만 포함).
   - 원본 사진 폴더(raw/)는 이 zip에 넣지 않았다(Hugging Face 데이터셋에는 있음). 합성 데이터의 before 이미지(1024px)는 data/synth/before/에 있다.
   - 코드에서 쓰려면 data/ 안의 폴더들을 source_code/ 바로 아래로 옮기거나 링크한다(스크립트는 저장소 루트 기준 경로 사용).
   - 학습은 비공개 공간(r01–r04)을 포함해 진행했으므로 공개 데이터만으로는 학습을 그대로 재현할 수 없다.
     평가(실제 평가 쌍 r06·r07)는 공개본으로 재현 가능하다(축소본 기준 F1 차이 0.007 이하, REPRODUCE.md 참고).
"""


def collect():
    if not (ROOT / "LICENSE").is_file():
        raise SystemExit("LICENSE 없음 — 코드 zip 루트에 넣을 LICENSE(MIT) 파일을 먼저 만들 것")
    files = [ROOT / "LICENSE"] + sorted(p for p in ROOT.glob("*.py")) + sorted(ROOT.glob("*.sh"))
    files += [p for p in [ROOT / "README.md", ROOT / "REPRODUCE.md"] if p.exists()]
    missing = [r for r in RESULT_FILES if not (ROOT / r).is_file()]
    if missing:
        raise SystemExit(f"결과 파일 없음 — {missing}")
    files += [ROOT / r for r in RESULT_FILES]
    files += sorted(ROOT.glob("requirements-*.txt"))
    filled = sorted((ROOT / "docs_draft/filled").glob("*.md")) if (ROOT / "docs_draft/filled").is_dir() else []
    files += filled
    notes = []
    if not (ROOT / "README.md").exists() and not any(p.name.startswith("README") for p in filled):
        notes.append("README 없음: 루트 README.md도 docs_draft/filled/README*.md도 없다 (fill_cards.py 실행 후 다시 만들 것)")
    return files, notes


def scan(p):
    if p.name in NEVER or SECRET_NAME.search(p.name):
        return "파일 이름이 제외 규칙에 걸림"
    text = p.read_text(encoding="utf-8", errors="ignore")
    for r in SECRET_RES:
        m = r.search(text)
        if m:
            return f"비밀값으로 보이는 문자열: {m.group(0)[:12]}..."
    return None


def out_path(base="source_code", out_dir=None):
    d = Path(out_dir) if out_dir else ROOT / "submission"
    d.mkdir(exist_ok=True)
    p = d / f"{base}.zip"
    return p if not p.exists() else d / f"{base}_{time.strftime('%Y%m%d_%H%M%S')}.zip"


def collect_data(data_dir):
    """(포함할 파일 목록, 뺀 폴더 메모, 비공개 공간 위반 목록, 공개 공간 문자열)"""
    if not data_dir.is_dir():
        raise SystemExit(f"{data_dir} 없음 — 먼저 `.venv-vlm/bin/python privacy_prep.py build` 실행 (야간 학습이 끝난 뒤)")
    log_p = data_dir / "PUBLISH_LOG.json"
    if not log_p.exists():
        raise SystemExit(f"{log_p} 없음 — privacy_prep.py build 로 만든 폴더가 아님")
    import json
    plog = json.loads(log_p.read_text(encoding="utf-8"))
    viol = [f"PUBLISH_LOG include_spaces에 {s}" for s in plog.get("include_spaces", []) if s in HOME_SPACES]
    files, dropped = [], {}
    for p in sorted(data_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(data_dir)
        if rel.parts[0] in DATA_EXCLUDE_DIRS:
            dropped[rel.parts[0]] = dropped.get(rel.parts[0], 0) + p.stat().st_size
            continue
        if any(part[:3] in HOME_SPACES + EXTRA_SPACES or part.endswith("_extra") for part in rel.parts):
            viol.append(str(rel)); continue
        if p.suffix in (".jsonl", ".csv", ".json") and p.name != "PUBLISH_LOG.json":
            for i, ln in enumerate(p.read_text(encoding="utf-8-sig", errors="ignore").splitlines()):
                if HOME_RE.search(ln) or re.search(r'"space":\s*"r0[1234]"|^r0[1234],', ln):
                    viol.append(f"{rel}:{i+1} 에 비공개 공간 레코드"); break
        files.append(p)
    return files, dropped, viol, ", ".join(plog.get("include_spaces", []))


def size_report(groups, limit):
    tot = sum(groups.values())
    lines = [f"  {k:28s} {v/2**20:10,.1f} MB" for k, v in sorted(groups.items(), key=lambda x: -x[1])]
    lines.append(f"  {'합계':28s} {tot/2**20:10,.1f} MB  (제한 {limit/2**30:.2f} GB)")
    return tot, "\n".join(lines)


def has_toplevel_work(src):
    """argparse 없이 최상위에서 바로 작업하는 스크립트인지(대략)."""
    tree = ast.parse(src)
    return not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in tree.body) and "argparse" not in src


def check(zip_p, tmpdir):
    work = Path(tempfile.mkdtemp(prefix="subcheck_", dir=tmpdir))
    with zipfile.ZipFile(zip_p) as z:
        z.extractall(work, members=[m for m in z.namelist() if not m.startswith(f"{TOP}/data/")])
    src = work / TOP
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    results = []
    for p in sorted(src.glob("*.py")) + sorted(src.glob("*.sh")):
        if p.suffix == ".sh":
            r = subprocess.run(["bash", "-n", p.name], cwd=src, capture_output=True, text=True)
            results.append((p.name, "bash -n", r.returncode == 0, r.stderr.strip()[-300:])); continue
        py = str(ROOT / (".venv-vlm" if p.name in VLM_SCRIPTS else ".venv") / "bin/python")
        if p.name in NO_RUN:
            code = ("import ast,sys,importlib.util; t=ast.parse(open(sys.argv[1]).read()); "
                    "mods={(n.module if isinstance(n,ast.ImportFrom) else a.name).split('.')[0] "
                    "for n in ast.walk(t) if isinstance(n,(ast.Import,ast.ImportFrom)) "
                    "for a in (n.names if isinstance(n,ast.Import) else [n])}; "
                    "miss=[m for m in mods if importlib.util.find_spec(m) is None]; "
                    "print('missing',miss) if miss else None; sys.exit(1 if miss else 0)")
            cmd, how = [py, "-c", code, p.name], "문법·의존성(실행 안 함)"
        elif p.name in IMPORT_ONLY:
            cmd, how = [py, "-c", f"import {p.stem}"], "import"
        else:
            cmd, how = [py, p.name, "--help"], "--help"
        try:
            r = subprocess.run(cmd, cwd=src, env=env, capture_output=True, text=True, timeout=180)
            ok, err = r.returncode == 0, (r.stderr or r.stdout).strip().splitlines()[-1:] if r.returncode else []
        except subprocess.TimeoutExpired:
            ok, err = False, ["시간 초과(180s)"]
        results.append((p.name, f"{how} [{Path(py).parent.parent.name}]", ok, " ".join(err)[-300:]))
        print(f"  {'OK ' if ok else 'FAIL'} {p.name:24s} {how}", flush=True)
    return work, results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--tmpdir", default=None, help="점검용 압축 해제 위치(기본: 시스템 임시 폴더)")
    ap.add_argument("--with-data", action="store_true", help="publish/ 를 zip 안 data/ 로 포함")
    ap.add_argument("--data-dir", default="publish_v2", help="공개용 데이터 폴더 (privacy_prep.py build 결과)")
    ap.add_argument("--max-gb", type=float, default=1.8, help="이 용량(압축 전 합계)을 넘으면 중단")
    ap.add_argument("--out-dir", default=None, help="zip 저장 폴더(기본 submission/, 시험용)")
    ap.add_argument("--final", action="store_true", help="문서에 {{TODO 가 남아 있으면 중단(기본: 경고만)")
    a = ap.parse_args()
    files, notes = collect()
    keep, skipped = [], []
    for p in files:
        why = scan(p)
        (skipped.append((p, why)) if why else keep.append(p))
    data_files, spaces = [], ""
    if a.with_data:
        dd = Path(a.data_dir) if Path(a.data_dir).is_absolute() else ROOT / a.data_dir
        data_files, dropped, viol, spaces = collect_data(dd)
        if viol:
            print("!! 비공개 공간(r01~r04) 데이터가 들어 있어 중단 — build 설정의 include_spaces 확인 후 다시 build:")
            for v in viol[:30]:
                print("   ", v)
            sys.exit(2)
        for p in [p for p in data_files if p.suffix in (".json", ".jsonl", ".csv", ".md", ".txt")]:
            why = scan(p)
            if why:
                print(f"!! 데이터 파일에서 비밀값 의심, 중단: {p} — {why}"); sys.exit(2)
        for k, v in dropped.items():
            notes.append(f"data에서 제외: {k}/ ({v/2**20:,.1f} MB, 원본 사진 폴더)")
        groups = {"code·문서": sum(p.stat().st_size for p in keep)}
        for p in data_files:
            rel = p.relative_to(dd)
            k = "data/" + "/".join(rel.parts[:2]) if len(rel.parts) > 2 else "data/" + rel.parts[0]
            groups[k] = groups.get(k, 0) + p.stat().st_size
        limit = a.max_gb * 2**30
        tot, rep = size_report(groups, limit)
        print("== 용량 내역 (압축 전)\n" + rep)
        if tot > limit:
            print(f"!! 합계 {tot/2**30:.2f} GB > {a.max_gb} GB — zip을 만들지 않고 중단 "
                  "(privacy_prep.py의 raw_max_side 축소나 포함 폴더 조정을 검토)")
            sys.exit(3)
    # zip에 넣을 (원본, zip 안 이름) 목록. 루트 README가 없으면 filled/README.md를 루트 README.md로도 넣는다.
    entries = [(p, f"{TOP}/{p.relative_to(ROOT).as_posix()}") for p in keep]
    for name in ("README.md", "DATASET_CARD.md"):
        src = ROOT / "docs_draft/filled" / name
        if not (ROOT / name).exists() and src in keep:
            entries.append((src, f"{TOP}/{name}"))
    dataset_txt = (DATASET_PATH_TXT.replace("{spaces}", spaces or "?").replace("{data_dir}", dd.name)
                   .replace("{n_files}", f"{len(data_files):,}")
                   .replace("{size_mb}", f"{sum(p.stat().st_size for p in data_files) / 1e6:,.1f}")) if a.with_data else None
    planned = {arc for _, arc in entries} | ({f"{TOP}/DATASET_PATH.txt"} if dataset_txt else set())
    need = [f"{TOP}/README.md", f"{TOP}/DATASET_CARD.md"] + ([f"{TOP}/DATASET_PATH.txt"] if a.with_data else [])
    lack = [n for n in need if n not in planned]
    if lack:
        print(f"!! 필수 파일이 zip에 들어가지 않음, 중단: {lack}"); sys.exit(4)
    # {{TODO 점검: zip에 들어갈 문서만(.md·.txt + DATASET_PATH.txt)
    todo = []
    for p, arc in entries:
        if p.suffix in (".md", ".txt"):
            for i, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if TODO_RE.search(ln):
                    todo.append(f"{arc}:{i}: {ln.strip()[:90]}")
    if dataset_txt:
        todo += [f"{TOP}/DATASET_PATH.txt:{i}: {ln.strip()[:90]}" for i, ln in enumerate(dataset_txt.splitlines(), 1) if TODO_RE.search(ln)]
    if todo:
        print(f"{'!! ' if a.final else ''}{{{{TODO}}}} {len(todo)}곳 남음" + (" — --final 이라 zip을 만들지 않고 중단:" if a.final else " (경고, --final 이면 중단):"))
        for t in todo:
            print("   ", t)
        if a.final:
            sys.exit(5)
    zp = out_path("source_code_with_data" if a.with_data else "source_code", a.out_dir)
    with zipfile.ZipFile(zp, "x", zipfile.ZIP_DEFLATED) as z:
        for p, arc in entries:
            z.write(p, arc)
        if dataset_txt:
            z.writestr(f"{TOP}/DATASET_PATH.txt", dataset_txt)
            for p in data_files:
                z.write(p, f"{TOP}/data/{p.relative_to(dd)}",
                        compress_type=zipfile.ZIP_STORED if p.suffix.lower() in STORE_EXT else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
    print(f"\n== {zp}  ({len(infos)}개 파일)")
    shown = [i for i in infos if not i.filename.startswith(f"{TOP}/data/")]
    for i in shown:
        print(f"  {i.file_size:>9,d}  {i.filename}")
    if a.with_data:
        dg = {}
        for i in infos:
            if i.filename.startswith(f"{TOP}/data/"):
                k = "/".join(i.filename.split("/")[1:4]) if i.filename.count("/") > 3 else "/".join(i.filename.split("/")[1:3])
                c, sz = dg.get(k, (0, 0)); dg[k] = (c + 1, sz + i.file_size)
        for k, (c, sz) in sorted(dg.items()):
            print(f"  {sz:>12,d}  {k}  ({c}개)")
        if zp.stat().st_size > a.max_gb * 2**30:
            print(f"!! zip 크기 {zp.stat().st_size/2**30:.2f} GB가 제한을 넘음 — 제출 전에 확인")
    raw = sum(i.file_size for i in infos)
    print(f"  압축 전 {raw/1024:,.1f} KB, zip {zp.stat().st_size/1024:,.1f} KB")
    for p, why in skipped:
        print(f"  !! 제외: {p.relative_to(ROOT)} — {why}")
    for n in notes:
        print("  참고:", n)
    if a.no_check:
        return
    print("\n== 점검 (CPU, 임시 폴더에 풀어서)")
    work, res = check(zp, a.tmpdir)
    bad = [r for r in res if not r[2]]
    print(f"\n점검 결과: {len(res) - len(bad)}/{len(res)} 통과  (풀린 위치: {work})")
    for name, how, ok, err in bad:
        print(f"  FAIL {name} ({how}): {err}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
