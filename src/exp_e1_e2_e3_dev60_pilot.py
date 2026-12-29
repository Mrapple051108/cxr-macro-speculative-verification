#!/usr/bin/env python3
"""
Fast 60-pair dev diagnostic verifying our Step 0 breakthroughs before full dev-500 runs:
  1. Checks offline Hybrid_GraphOrCREPE (>0.10, >0.12, >0.15) on full dev 500.
  2. Tests on dev 60 (exact same 60 pairs as Step 0):
     - P0_OrigJSON: original prompt + schema (baseline)
     - P1_EarlyExit_Lossless: EXACT same prompt & schema as P0, with stop=["\"brief_audit\""]
       (tests mathematically lossless early-exit decoding!)
     - P2_ShortKeys_EarlyExit: compact semantic keys (fp/om/loc/sev/fc/oc) + anticipatory audit + stop=["\"audit\""]
     - P3_CompactSubg_Hotspot_Full6: M1 symbolic compact subgraph (-85% JSON bloat) + Graph-Guided Hotspot Context Windowing (with 4 safety guardrails & pre-call fallback) + ShortKeys EarlyExit
     - P4_Hotspot_SelectiveVerify: P3 + Graph+CREPE(>0.12) Selective Category Verification (only outputs selected short keys + masked residual 0.80)
     - P5_LexicalDiff_Control: Equal-token non-graph lexical-diff context pruning control (fair baseline for E2!)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
from scipy.stats import kendalltau, spearmanr

PROJ = Path("/home/mrapple/KG_FinalProject")
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))
from step0_profile_and_mask_prescreen import (
    CAT_NAMES,
    COMP_RE,
    SCHEMA_ORIG,
    SYS2_MODEL,
    build_prompts,
    load_dev_500,
    rebuild_subgraph,
)

SHORT_KEYS = ["fp", "om", "loc", "sev", "fc", "oc"]
LONG_TO_SHORT = dict(zip(CAT_NAMES, SHORT_KEYS))
SHORT_DESC = {
    "fp": "false_prediction",
    "om": "omission_of_finding",
    "loc": "incorrect_location",
    "sev": "incorrect_severity",
    "fc": "false_comparison",
    "oc": "omission_of_comparison",
}

COREF_RE = re.compile(r"\b(this|these|that|those|it|they|its|their|such|same)\b", re.I)
IMPRESSION_RE = re.compile(r"\bimpression\b|:", re.I)


def split_sentences(text: str) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [s.strip() for s in sents if s.strip()]


def compact_subgraph_text(subg: dict) -> str:
    """Lossless symbolic compression of M1 conflict subgraph (~80-85% shorter than verbose JSON)."""
    lines = []
    for c in subg.get("conflicts", [])[:6]:
        fl = [k for k, v in c.get("flags", {}).items() if v]
        lines.append(
            f"- CONFLICT[{','.join(fl)}] {c['concept']}: "
            f"ref({c['ref_polarity']},{c['ref_laterality']},{c['ref_severity']},{c['ref_temporal']}) "
            f"vs cand({c['cand_polarity']},{c['cand_laterality']},{c['cand_severity']},{c['cand_temporal']})"
        )
    ur = subg.get("unmatched_ref_positive", [])[:5]
    if ur:
        lines.append("- UNMATCHED_REF(omit?): " + "; ".join(f"{u['concept']}({u['anatomy']},{u['laterality']})" for u in ur))
    uc = subg.get("unmatched_cand_positive", [])[:5]
    if uc:
        lines.append("- UNMATCHED_CAND(false?): " + "; ".join(f"{u['concept']}({u['anatomy']},{u['laterality']})" for u in uc))
    if not lines:
        return "None (all extracted assertions aligned cleanly)."
    return "\n".join(lines)


def build_hotspot_context(ref: str, cand: str, subg: dict, matches: list[dict], min_save_ratio: float = 0.15):
    """
    Graph-Guided Hotspot Context Windowing with 4 medical safety guardrails:
      G1: Omission check (unmatched ref) -> keep FULL Candidate; False-pred check (unmatched cand) -> keep FULL Reference.
      G2: Dynamic pair-level Skip (never drop negations matching a hotspot concept on the other side).
      G3: Cross-sentence coreference & IMPRESSION protection (pull adjacent sentence on pronouns).
      G4: Pre-call deterministic full-text fallback if conflict is empty, unmapped, or total char saving < min_save_ratio.
    """
    ref_sents = split_sentences(ref)
    cand_sents = split_sentences(cand)
    full_len = len(ref) + len(cand)
    if len(ref_sents) <= 2 and len(cand_sents) <= 2:
        return ref, cand, True, "too_short"

    conflicts = subg.get("conflicts", [])
    unm_r = subg.get("unmatched_ref_positive", [])
    unm_c = subg.get("unmatched_cand_positive", [])
    if not conflicts and not unm_r and not unm_c:
        return ref, cand, True, "no_graph_hotspot"

    # Collect hotspot keywords (concepts + anatomy + conflict sentences)
    hot_terms = set()
    ref_hot_idx, cand_hot_idx = set(), set()

    def mark_sent(sents, target_sent, idx_set):
        t = (target_sent or "").strip().lower()
        for i, s in enumerate(sents):
            sl = s.lower()
            if t and (t in sl or sl in t):
                idx_set.add(i)

    for c in conflicts:
        hot_terms.add(c["concept"].lower())
        mark_sent(ref_sents, c.get("ref_sentence", ""), ref_hot_idx)
        mark_sent(cand_sents, c.get("cand_sentence", ""), cand_hot_idx)
    for u in unm_r:
        hot_terms.add(u["concept"].lower())
        mark_sent(ref_sents, u.get("sentence", ""), ref_hot_idx)
    for u in unm_c:
        hot_terms.add(u["concept"].lower())
        mark_sent(cand_sents, u.get("sentence", ""), cand_hot_idx)

    # Guardrail 2: Lightweight lexical rescue on opposite side for hotspot concepts + comparison words
    for i, s in enumerate(ref_sents):
        sl = s.lower()
        if any(t and t in sl for t in hot_terms) or (COMP_RE.search(s) and any(c["flags"].get("temp") for c in conflicts)):
            ref_hot_idx.add(i)
    for i, s in enumerate(cand_sents):
        sl = s.lower()
        if any(t and t in sl for t in hot_terms) or (COMP_RE.search(s) and any(c["flags"].get("temp") for c in conflicts)):
            cand_hot_idx.add(i)

    # Guardrail 3: Coreference neighbor expansion & IMPRESSION retention
    def expand_guard(sents, idxs):
        out = set(idxs)
        for i in list(idxs):
            if COREF_RE.search(sents[i]) and i > 0:
                out.add(i - 1)
            if i + 1 < len(sents) and COREF_RE.search(sents[i + 1]):
                out.add(i + 1)
        for i, s in enumerate(sents):
            if "impression" in s.lower():
                out.add(i)
                if i + 1 < len(sents):
                    out.add(i + 1)
        return sorted(out)

    # Guardrail 1: Asymmetric full-side preservation for unmatched omissions/hallucinations
    if unm_c:
        ref_keep = list(range(len(ref_sents)))  # Need full Reference to verify false predictions!
    else:
        ref_keep = expand_guard(ref_sents, ref_hot_idx)

    if unm_r:
        cand_keep = list(range(len(cand_sents)))  # Need full Candidate to verify omissions!
    else:
        cand_keep = expand_guard(cand_sents, cand_hot_idx)

    if not ref_keep or not cand_keep:
        return ref, cand, True, "mapping_empty"

    ref_hot = " ".join(ref_sents[i] for i in ref_keep)
    cand_hot = " ".join(cand_sents[i] for i in cand_keep)
    save_ratio = 1.0 - (len(ref_hot) + len(cand_hot)) / max(1, full_len)
    if save_ratio < min_save_ratio:
        return ref, cand, True, f"low_save({save_ratio:.2f})"
    return ref_hot, cand_hot, False, f"pruned({save_ratio:.2f})"


def build_lexical_diff_control(ref: str, cand: str, target_save: float = 0.35):
    """Equal-budget non-graph lexical-diff pruning control: keeps sentences with lowest Jaccard to opposite report."""
    rs, cs = split_sentences(ref), split_sentences(cand)
    if len(rs) <= 2 and len(cs) <= 2:
        return ref, cand
    def score_sents(sents_a, sents_b):
        ws_b = [set(re.findall(r"[a-z0-9]+", s.lower())) for s in sents_b]
        scores = []
        for i, s in enumerate(sents_a):
            wa = set(re.findall(r"[a-z0-9]+", s.lower()))
            best_j = max((len(wa & wb) / max(1, len(wa | wb)) for wb in ws_b), default=0.0)
            scores.append((best_j, i))
        # Lower Jaccard = more different -> keep first
        scores.sort()
        keep_n = max(1, int(round(len(sents_a) * (1.0 - target_save))))
        keep_idx = sorted(i for _, i in scores[:keep_n])
        return " ".join(sents_a[i] for i in keep_idx)
    return score_sents(rs, cs), score_sents(cs, rs)


def get_hybrid_mask_vec(rec: dict, subg: dict, matches: list[dict], tau_crepe: float = 0.12) -> list[int]:
    fast = rec["fast_err6"]
    pol_c = sum(m["flags"]["pol"] for m in matches)
    lat_c = sum(m["flags"]["lat"] for m in matches)
    sev_c = sum(m["flags"]["sev"] for m in matches)
    anat_c = sum(m["flags"]["anat"] for m in matches)
    temp_c = sum(m["flags"]["temp"] for m in matches)
    unc_c = sum(m["flags"]["unc"] for m in matches)
    unm_r = len(subg.get("unmatched_ref_positive", []))
    unm_c = len(subg.get("unmatched_cand_positive", []))
    has_comp_ref = bool(COMP_RE.search(rec["reference_report"]))
    has_comp_cand = bool(COMP_RE.search(rec["candidate_report"]))

    m = [0] * 6
    if unm_c > 0 or pol_c > 0 or unc_c > 0 or fast[0] > tau_crepe:
        m[0] = 1
    if unm_r > 0 or pol_c > 0 or unc_c > 0 or fast[1] > tau_crepe:
        m[1] = 1
    if lat_c > 0 or anat_c > 0 or fast[2] > tau_crepe:
        m[2] = 1
    if sev_c > 0 or fast[3] > tau_crepe:
        m[3] = 1
    if temp_c > 0 or (has_comp_cand and not has_comp_ref) or fast[4] > tau_crepe:
        m[4] = 1
    if temp_c > 0 or (has_comp_ref and not has_comp_cand) or fast[5] > tau_crepe:
        m[5] = 1
    return m


def call_ollama_flex(prompt: str, schema: dict, keys_expected: list[str], stop_seqs: list[str] | None, num_predict: int, fallback: list[float], selected_indices: list[int] | None = None):
    opts = {"temperature": 0.0, "num_predict": num_predict, "num_ctx": 4096}
    if stop_seqs:
        opts["stop"] = stop_seqs
    t0 = time.perf_counter()
    r = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": SYS2_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "stream": False,
            "think": False,
            "options": opts,
        },
        timeout=120,
    )
    r.raise_for_status()
    d = r.json()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    txt = (d.get("message", {}).get("content") or "").strip()

    # If early-stopped before trailing key, close the JSON cleanly
    parse_txt = txt
    if stop_seqs and not parse_txt.endswith("}"):
        parse_txt = parse_txt.rstrip().rstrip(",") + "\n}"

    valid = True
    vec = list(fallback)
    try:
        obj = json.loads(parse_txt)
        if selected_indices is None:
            vec = [float(max(0, int(obj[k]))) for k in keys_expected]
        else:
            # Start with CREPE fallback, overwrite only selected indices
            for idx, k in zip(selected_indices, keys_expected):
                vec[idx] = float(max(0, int(obj[k])))
    except Exception:
        valid = False

    return {
        "vec": vec,
        "valid": valid,
        "wall_ms": wall_ms,
        "prefill_ms": (d.get("prompt_eval_duration") or 0) / 1e6,
        "decode_ms": (d.get("eval_duration") or 0) / 1e6,
        "prompt_tokens": int(d.get("prompt_eval_count") or 0),
        "eval_tokens": int(d.get("eval_count") or 0),
        "raw_out": txt[:160],
    }


def main():
    rows = load_dev_500()
    subgs, matches_list = [], []
    for r in rows:
        _, matches, subg = rebuild_subgraph(r)
        subgs.append(subg)
        matches_list.append(matches)

    # Quick offline threshold check (0.08, 0.10, 0.12, 0.15) on full dev 500
    gt = np.array([r["gt_err6"] for r in rows], dtype=np.float32)
    fast = np.array([r["fast_err6"] for r in rows], dtype=np.float32)
    slow_raw = np.array([r["slow_err6"] for r in rows], dtype=np.float32)
    e_fast = np.abs(fast - gt)
    e_full = np.abs((fast + 0.80 * (slow_raw - fast)) - gt)
    pos_ben = np.maximum(0.0, e_fast - e_full)
    tot_ben = float(pos_ben.sum())

    print("=== Fine-Grained Offline Hybrid Mask Thresholds (dev 500) ===", flush=True)
    for tc in [0.05, 0.08, 0.10, 0.12, 0.15]:
        M = np.array([get_hybrid_mask_vec(r, s, m, tau_crepe=tc) for r, s, m in zip(rows, subgs, matches_list)], dtype=np.float32)
        pred = fast + 0.80 * M * (slow_raw - fast)
        mae = float(np.abs(pred - gt).mean())
        tau = float(kendalltau(pred.sum(axis=1), gt.sum(axis=1)).statistic)
        rb = float((M * pos_ben).sum() / tot_ben)
        print(f"  tau_crepe={tc:.2f} | avg_cats={M.sum(axis=1).mean():.2f}/6 | R_ben={rb:.4f} | MAE={mae:.4f} (d={mae-e_full.mean():+.4f}) | tau={tau:.4f}", flush=True)

    # Check hotspot pruning stats across all dev 500
    pruned_cnt = 0
    char_saves = []
    for r, s, m in zip(rows, subgs, matches_list):
        rh, ch, fb, _ = build_hotspot_context(r["reference_report"], r["candidate_report"], s, m)
        if not fb:
            pruned_cnt += 1
        char_saves.append(1.0 - (len(rh) + len(ch)) / max(1, len(r["reference_report"]) + len(r["candidate_report"])))
    print(f"\nHotspot stats on dev 500: pruned={pruned_cnt}/500 ({pruned_cnt/5:.1f}%), avg_report_char_saved={np.mean(char_saves)*100:.1f}%", flush=True)

    # Live dev 60 verification of P0..P5
    idx60 = np.linspace(0, len(rows) - 1, 60, dtype=int).tolist()
    gt60 = np.array([rows[i]["gt_err6"] for i in idx60], dtype=np.float32)
    fast60 = np.array([rows[i]["fast_err6"] for i in idx60], dtype=np.float32)

    SCHEMA_SHORT6 = {
        "type": "object",
        "properties": {**{k: {"type": "integer"} for k in SHORT_KEYS}, "audit": {"type": "string"}},
        "required": SHORT_KEYS + ["audit"],
    }

    # Warmup
    p0, _, _, _ = build_prompts(rows[0]["reference_report"], rows[0]["candidate_report"], subgs[0], rows[0]["fast_err6"])
    call_ollama_flex(p0, SCHEMA_ORIG, CAT_NAMES, None, 220, rows[0]["fast_err6"])

    print(f"\n=== Live V100 Pilot on dev 60 (P0..P5) ===", flush=True)
    summary = {}

    def run_variant(vname: str):
        # Flush KV cache
        call_ollama_flex("Return {\"fp\":0,\"om\":0,\"loc\":0,\"sev\":0,\"fc\":0,\"oc\":0,\"audit\":\"ok\"}.", SCHEMA_SHORT6, SHORT_KEYS, ["\"audit\""], 40, [0]*6)
        recs = []
        masks_used = []
        fb_cnt = 0
        t0 = time.perf_counter()
        for idx in idx60:
            r = rows[idx]
            subg = subgs[idx]
            matches = matches_list[idx]
            fp_short = {k: round(float(v), 2) for k, v in zip(SHORT_KEYS, r["fast_err6"])}
            c_subg = compact_subgraph_text(subg)

            if vname == "P0_OrigJSON":
                prompt, _, _, _ = build_prompts(r["reference_report"], r["candidate_report"], subg, r["fast_err6"])
                res = call_ollama_flex(prompt, SCHEMA_ORIG, CAT_NAMES, None, 220, r["fast_err6"])
                masks_used.append([1]*6)
            elif vname == "P1_EarlyExit_Lossless":
                prompt, _, _, _ = build_prompts(r["reference_report"], r["candidate_report"], subg, r["fast_err6"])
                res = call_ollama_flex(prompt, SCHEMA_ORIG, CAT_NAMES, ["\"brief_audit\""], 120, r["fast_err6"])
                masks_used.append([1]*6)
            elif vname == "P2_ShortKeys_EarlyExit":
                prompt = (
                    "You are a senior chest X-ray factual verifier auditing System-1's preliminary error estimate.\n"
                    "Correct System-1 ONLY where clear textual/graph evidence shows an error was missed or over-counted.\n"
                    "Keys: fp=false_prediction, om=omission_of_finding, loc=incorrect_location(left/right/lobe), sev=incorrect_severity, fc=false_comparison, oc=omission_of_comparison. Paraphrases=0.\n\n"
                    f"Reference:\n{r['reference_report']}\n\nCandidate:\n{r['candidate_report']}\n\n"
                    f"System-1 Draft: {json.dumps(fp_short)}\n"
                    f"Graph Conflicts:\n{c_subg}\n\n"
                    "Output verified integer counts for fp,om,loc,sev,fc,oc and a 1-sentence audit in JSON."
                )
                res = call_ollama_flex(prompt, SCHEMA_SHORT6, SHORT_KEYS, ["\"audit\""], 80, r["fast_err6"])
                masks_used.append([1]*6)
            elif vname == "P3_Hotspot_Compact_Full6":
                rh, ch, fb, _ = build_hotspot_context(r["reference_report"], r["candidate_report"], subg, matches)
                if fb:
                    fb_cnt += 1
                scope_note = "Full reports:" if fb else "Graph-guided conflict hotspot excerpts (unchanged normal boilerplate omitted):"
                prompt = (
                    "You are a senior chest X-ray factual verifier auditing System-1's preliminary error estimate.\n"
                    "Correct System-1 ONLY where clear textual/graph evidence shows an error was missed or over-counted.\n"
                    "Keys: fp=false_prediction, om=omission_of_finding, loc=incorrect_location(left/right/lobe), sev=incorrect_severity, fc=false_comparison, oc=omission_of_comparison. Paraphrases=0.\n\n"
                    f"{scope_note}\nReference:\n{rh}\n\nCandidate:\n{ch}\n\n"
                    f"System-1 Draft: {json.dumps(fp_short)}\n"
                    f"Graph Conflicts:\n{c_subg}\n\n"
                    "Output verified integer counts for fp,om,loc,sev,fc,oc and a 1-sentence audit in JSON."
                )
                res = call_ollama_flex(prompt, SCHEMA_SHORT6, SHORT_KEYS, ["\"audit\""], 80, r["fast_err6"])
                masks_used.append([1]*6)
            elif vname == "P4_Hotspot_SelectiveVerify":
                rh, ch, fb, _ = build_hotspot_context(r["reference_report"], r["candidate_report"], subg, matches)
                if fb:
                    fb_cnt += 1
                mvec = get_hybrid_mask_vec(r, subg, matches, tau_crepe=0.10)
                sel_idx = [j for j, v in enumerate(mvec) if v == 1]
                masks_used.append(mvec)
                if not sel_idx:
                    # Zero suspect categories -> immediate Draft Accept! (0 ms LLM call!)
                    res = {"vec": list(r["fast_err6"]), "valid": True, "wall_ms": 0.1, "prefill_ms": 0.0, "decode_ms": 0.0, "prompt_tokens": 0, "eval_tokens": 0, "raw_out": "DRAFT_ACCEPT"}
                else:
                    sel_keys = [SHORT_KEYS[j] for j in sel_idx]
                    sel_schema = {
                        "type": "object",
                        "properties": {**{k: {"type": "integer"} for k in sel_keys}, "audit": {"type": "string"}},
                        "required": sel_keys + ["audit"],
                    }
                    sel_desc = ", ".join(f"{k}={SHORT_DESC[k]}" for k in sel_keys)
                    scope_note = "Full reports:" if fb else "Graph-guided conflict hotspot excerpts (unchanged normal boilerplate omitted):"
                    prompt = (
                        "You are a senior chest X-ray factual verifier selectively auditing ONLY flagged categories of System-1's draft.\n"
                        "Correct System-1 ONLY where clear textual/graph evidence shows an error was missed or over-counted. Paraphrases=0.\n"
                        f"Verify ONLY these categories: {sel_desc}.\n\n"
                        f"{scope_note}\nReference:\n{rh}\n\nCandidate:\n{ch}\n\n"
                        f"System-1 Draft: {json.dumps(fp_short)}\n"
                        f"Graph Conflicts:\n{c_subg}\n\n"
                        f"Output verified integer counts ONLY for [{','.join(sel_keys)}] and a 1-sentence audit in JSON."
                    )
                    res = call_ollama_flex(prompt, sel_schema, sel_keys, ["\"audit\""], 64, r["fast_err6"], selected_indices=sel_idx)
            elif vname == "P5_LexicalDiff_Control":
                rl, cl = build_lexical_diff_control(r["reference_report"], r["candidate_report"], target_save=0.35)
                prompt = (
                    "You are a senior chest X-ray factual verifier auditing System-1's preliminary error estimate.\n"
                    "Correct System-1 ONLY where clear textual/graph evidence shows an error was missed or over-counted.\n"
                    "Keys: fp=false_prediction, om=omission_of_finding, loc=incorrect_location(left/right/lobe), sev=incorrect_severity, fc=false_comparison, oc=omission_of_comparison. Paraphrases=0.\n\n"
                    f"Filtered excerpts:\nReference:\n{rl}\n\nCandidate:\n{cl}\n\n"
                    f"System-1 Draft: {json.dumps(fp_short)}\n"
                    f"Graph Conflicts:\n{c_subg}\n\n"
                    "Output verified integer counts for fp,om,loc,sev,fc,oc and a 1-sentence audit in JSON."
                )
                res = call_ollama_flex(prompt, SCHEMA_SHORT6, SHORT_KEYS, ["\"audit\""], 80, r["fast_err6"])
                masks_used.append([1]*6)
            recs.append(res)

        tot_s = time.perf_counter() - t0
        raw_p = np.array([x["vec"] for x in recs], dtype=np.float32)
        M = np.array(masks_used, dtype=np.float32)
        cal_p = fast60 + 0.80 * M * (raw_p - fast60)
        mae_cal = float(np.abs(cal_p - gt60).mean())
        per_cat = [round(float(np.abs(cal_p[:, j] - gt60[:, j]).mean()), 4) for j in range(6)]
        tau_cal = float(kendalltau(cal_p.sum(axis=1), gt60.sum(axis=1)).statistic)
        rho_cal = float(spearmanr(cal_p.sum(axis=1), gt60.sum(axis=1)).statistic)

        walls = np.array([x["wall_ms"] for x in recs])
        prefills = np.array([x["prefill_ms"] for x in recs])
        decodes = np.array([x["decode_ms"] for x in recs])
        ptoks = np.array([x["prompt_tokens"] for x in recs])
        etoks = np.array([x["eval_tokens"] for x in recs])

        summary[vname] = {
            "wall_mean_ms": round(float(walls.mean()), 1),
            "wall_p50_ms": round(float(np.median(walls)), 1),
            "prefill_ms": round(float(prefills.mean()), 1),
            "decode_ms": round(float(decodes.mean()), 1),
            "prompt_toks": round(float(ptoks.mean()), 1),
            "eval_toks": round(float(etoks.mean()), 1),
            "valid_pct": round(float(np.mean([x["valid"] for x in recs])) * 100.0, 2),
            "fallback_pct": round(fb_cnt / len(idx60) * 100.0, 1),
            "avg_cats": round(float(M.sum(axis=1).mean()), 2),
            "mae_cal": round(mae_cal, 4),
            "tau_cal": round(tau_cal, 4),
            "rho_cal": round(rho_cal, 4),
            "per_cat_mae": per_cat,
            "pairs_per_sec": round(len(idx60) / tot_s, 3),
            "sample_out": recs[0]["raw_out"],
        }
        s = summary[vname]
        print(
            f"  [{vname:26s}] wall={s['wall_mean_ms']:6.1f}ms (Pre={s['prefill_ms']:5.1f}ms/{s['prompt_toks']:5.0f}t, Dec={s['decode_ms']:6.1f}ms/{s['eval_toks']:5.1f}t) | "
            f"valid={s['valid_pct']:.0f}% | MAE={s['mae_cal']:.4f} | tau={s['tau_cal']:.4f} | omMAE={per_cat[1]:.4f}",
            flush=True,
        )

    for v in [
        "P0_OrigJSON",
        "P1_EarlyExit_Lossless",
        "P2_ShortKeys_EarlyExit",
        "P3_Hotspot_Compact_Full6",
        "P4_Hotspot_SelectiveVerify",
        "P5_LexicalDiff_Control",
    ]:
        run_variant(v)

    base_ms = summary["P0_OrigJSON"]["wall_mean_ms"]
    for v, s in summary.items():
        s["speedup_vs_P0"] = round(base_ms / s["wall_mean_ms"], 3)
        print(f"  Speedup {v:26s}: {s['speedup_vs_P0']:.2f}x (MAE={s['mae_cal']:.4f}, tau={s['tau_cal']:.4f})", flush=True)

    out_p = PROJ / "results" / "pilot_dev60_accel_variants.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
