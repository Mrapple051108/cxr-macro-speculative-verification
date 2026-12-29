import json, re, hashlib
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(r"C:\Users\17189\.gemini\antigravity\brain\87baea0d-f26f-49b9-a65e-1f1ae3ee6c14\scratch")

FILES = {
    "A_train_20k": BASE / "v2_large_scale_data/routeA/train_20k.jsonl",
    "A_dev_1200": BASE / "v2_large_scale_data/routeA/dev_1200.jsonl",
    "A_cal_prob_600": BASE / "v2_large_scale_data/routeA/cal_prob_600.jsonl",
    "A_cal_risk_600": BASE / "v2_large_scale_data/routeA/cal_risk_600.jsonl",
    "A_locked_test_1200": BASE / "v2_large_scale_data/routeA/locked_test_1200.jsonl",
    "B_train_15k": BASE / "v2_large_scale_data/routeB/b_train_15k.jsonl",
    "B_dev_1000": BASE / "v2_large_scale_data/routeB/b_dev_1000.jsonl",
    "B_cal_1000": BASE / "v2_large_scale_data/routeB/b_cal_1000.jsonl",
    "B_locked_test_1000": BASE / "v2_large_scale_data/routeB/b_locked_test_1000.jsonl",
    "HIST_mimic_300": BASE / "mimic_ext/mimic_ext_300.jsonl",
    "HIST_longitudinal": BASE / "mimic_ext/mimic_longitudinal_patients.jsonl",
}

def norm_txt(s):
    if not s:
        return ""
    return re.sub(r"\s+", " ", str(s).strip().lower())

def load_jsonl(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

data = {}
for name, path in FILES.items():
    if path.exists():
        data[name] = load_jsonl(path)
    else:
        print(f"[MISSING] {name}: {path}")

print("=== 1. SCHEMA & BASIC COUNTS ===")
for name, rows in data.items():
    keys = sorted(rows[0].keys()) if rows else []
    print(f"{name:20s}: n={len(rows):6d} | keys={keys}")

def extract_ids(name, rows):
    subjs, studies, dicoms = set(), set(), set()
    refs, cands, pairs = Counter(), Counter(), Counter()
    banks = Counter()
    for r in rows:
        sid = r.get("subject_id")
        if sid is not None:
            subjs.add(str(sid))
        # longitudinal has visits list
        if "visits" in r and isinstance(r["visits"], list):
            for v in r["visits"]:
                if v.get("study_id") is not None:
                    studies.add(str(v["study_id"]))
        st = r.get("study_id")
        if st is not None:
            studies.add(str(st))
        for dk in ("dicom_id", "frontal_dicom_id", "image_path", "frontal_image_path", "img_relpath", "image_relpath"):
            if r.get(dk):
                val = str(r[dk])
                if "/" in val or "\\" in val:
                    val = Path(val).stem
                dicoms.add(val)
        ref = r.get("reference_report") or r.get("reference") or r.get("ref") or r.get("ref_report") or ""
        cand = r.get("candidate_report") or r.get("candidate") or r.get("cand") or r.get("cand_report") or ""
        nr, nc = norm_txt(ref), norm_txt(cand)
        if nr:
            refs[nr] += 1
        if nc:
            cands[nc] += 1
        if nr or nc:
            pairs[(nr, nc)] += 1
        for bk in ("gen_family", "level", "regime", "err_type"):
            if bk in r:
                banks[f"{bk}={r[bk]}"] += 1
    return {
        "subjs": subjs, "studies": studies, "dicoms": dicoms,
        "refs": refs, "cands": cands, "pairs": pairs, "banks": banks
    }

info = {k: extract_ids(k, v) for k, v in data.items()}

print("\n=== 2. UNIQUE IDENTIFIER SUMMARY ===")
for name, d in info.items():
    print(f"{name:20s}: subj={len(d['subjs']):5d}, study={len(d['studies']):5d}, dicom={len(d['dicoms']):5d}, uniq_ref={len(d['refs']):5d}, uniq_cand={len(d['cands']):5d}, banks={dict(d['banks'])}")

names = list(info.keys())

def report_overlap(field, label):
    print(f"\n=== {label} ===")
    any_ov = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            s1 = set(info[n1][field].keys()) if isinstance(info[n1][field], Counter) else info[n1][field]
            s2 = set(info[n2][field].keys()) if isinstance(info[n2][field], Counter) else info[n2][field]
            ov = s1 & s2
            if ov:
                any_ov = True
                # skip expected Route A <-> Route B same-split sharing if flagged
                print(f"  OVERLAP {n1:18s} <-> {n2:18s}: {len(ov):6d} (of {len(s1)} / {len(s2)})")
    if not any_ov:
        print("  NONE (0 overlaps across all pairs)")

report_overlap("subjs", "3. SUBJECT_ID OVERLAPS")
report_overlap("studies", "4. STUDY_ID OVERLAPS")
report_overlap("dicoms", "5. DICOM_ID / IMAGE OVERLAPS")
report_overlap("pairs", "6. EXACT (REF, CAND) PAIR OVERLAPS")
report_overlap("refs", "7. NORMALIZED REFERENCE TEXT OVERLAPS")
report_overlap("cands", "8. NORMALIZED CANDIDATE TEXT OVERLAPS")

# Deep dive into text overlaps between A_train_20k and A_locked_test_1200, and B_train_15k and B_locked_test_1000
print("\n=== 9. DEEP DIVE: TEXT OVERLAP EXAMPLES (TRAIN vs LOCKED_TEST) ===")
for tr, te in [("A_train_20k", "A_locked_test_1200"), ("A_train_20k", "A_dev_1200"), ("A_train_20k", "HIST_mimic_300"), ("B_train_15k", "B_locked_test_1000")]:
    for field in ("refs", "cands"):
        ov = set(info[tr][field].keys()) & set(info[te][field].keys())
        if not ov:
            print(f"  {tr} vs {te} [{field}]: 0 overlaps")
            continue
        # count rows in te whose text appears in tr
        te_rows_hit = sum(info[te][field][t] for t in ov)
        te_total = sum(info[te][field].values())
        # sort by frequency in te
        top_ex = sorted(ov, key=lambda t: (-info[te][field][t], len(t)))[:5]
        print(f"  {tr} vs {te} [{field}]: {len(ov)} unique texts overlapping, covering {te_rows_hit}/{te_total} ({100*te_rows_hit/max(1,te_total):.2f}%) of {te} rows")
        for ex in top_ex:
            print(f"      [tr={info[tr][field][ex]}, te={info[te][field][ex]}, len={len(ex)}] {ex[:140]}")

# Check if exact same (ref, cand) pair or same text with same/different labels occurs
print("\n=== 10. CHECK RULE BANK / PERTURBATION METADATA IN TRAIN vs EVAL ===")
for name in ("A_train_20k", "A_dev_1200", "A_cal_prob_600", "A_cal_risk_600", "A_locked_test_1200", "B_train_15k", "B_dev_1000", "B_cal_1000", "B_locked_test_1000"):
    rows = data[name]
    sample = rows[0]
    print(f"  Sample {name}: { {k: (str(v)[:80] if isinstance(v, (str, list, dict)) else v) for k, v in sample.items()} }")
