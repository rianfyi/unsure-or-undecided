#!/usr/bin/env python3
"""H1 copy of derive_ti.py (W482 TI spec, 2026-11-07), for the 2026-11-08 run.

The original derive_ti.py is untouched. Changes in this copy:
 1. Answer class follows the frozen leg-N extraction (pilot_read.extract,
    final-channel branch): text after the final-channel marker, trailing
    harmony tokens stripped (hf1), x3_normalize, last ANSWER line, then the
    frozen classify. The runner's answer_raw is not used for classes; it kept
    a trailing "<|return|>" token.
 2. V3 counts continuations with an ANSWER line under that extraction; the
    runner's answer_raw parse rate is reported next to it.
 3. Class labels: a1 -> k (passage k's value), a2 -> other_passage, both,
    CONFLICT, other (neither/none). Per-arm class counts are written out.
 4. cell(): asserts that every arm has the same article list, so the paired
    y vectors cannot silently misalign.
V2 (changed in H4, below), the estimands, the t and bootstrap intervals and
the Bonferroni alpha/3 are unchanged.
H2 (2026-11-08): PAIRS adds DEC/NEU and CLM/NEU (neutral sentence as the
matched control); cell() reports V3 per model x cut.
H4 (2026-11-08, owner ruling): V2 is a geometric mean at every level: ln r per
trace, mean within article, mean over articles, exp. The H1 arithmetic
within-article V2 is kept as V2_arith (superseded) and printed beside it.
H5 (2026-11-08, owner bug fix): passage k's value is value_p{target_k} from the
original Study 3 task (joined by orig_key), not a1 for k=1. a1 is passage 2 for
~41-43% of TI tasks. Only this mapping changed; costs and switches do not use it.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "..", "arbn3", "tasks_confirm_final",
                    "tasks_legN_final.jsonl")
sys.path.insert(0, os.path.join(HERE, "..", "arbn3"))
import arbn_match_frozen as mf
sys.path.insert(0, os.path.join(HERE, "..", "arbq2"))
from x3_normalize import x3_normalize

BOOT_N, BOOT_SEED = 2000, 6300
PAIRS = (("DEC", "NONE"), ("CLM", "DEC"), ("CLM", "NONE"), ("NEU", "NONE"),
         ("DEC", "NEU"), ("CLM", "NEU"))
ARMS = ("NONE", "NEU", "CLM", "DEC")
FINAL = "<|channel|>final<|message|>"
STRIPS = ["<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end|>", "</s>",
          "<|return|>", "<|ifm|im_end|>"]
ANS_LINE = re.compile(r"ANSWER\s*:", re.IGNORECASE)
ANS_CONTENT = re.compile(r"ANSWER\s*:(.*)", re.IGNORECASE)
LABEL = {"a1": "k", "a2": "other_passage", "both": "both",
         "conflict": "CONFLICT", "neither": "other", "none": "other"}


def load(p):
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def hf1(s):
    """Copy of pilot_read.hf1: strip trailing end-of-message tokens."""
    while True:
        for m in STRIPS:
            if s.endswith(m):
                s = s[: -len(m)]
                break
        else:
            return s


def legn_answer(text, gpt):
    """Frozen leg-N answer extraction (pilot_read.extract, x2 branch).

    Returns (content, has_answer_line). An unclosed continuation returns
    (None, False), as the runner's `closed` flag does.
    """
    t = str(text or "")
    if gpt:
        if FINAL not in t:
            return None, False
        t = t.split(FINAL)[-1]
    else:
        if "</think>" not in t:
            return None, False
        t = t.split("</think>", 1)[1]
    t = x3_normalize(hf1(t))
    best = None
    for line in t.splitlines():
        if ANS_LINE.search(line):
            best = line
    ans = best if best is not None else (
        [ln for ln in t.splitlines() if ln.strip()] or [None])[-1]
    if ans is None or not ans.strip():
        return None, False
    m = ANS_CONTENT.search(ans)
    content = (m.group(1) if m else ans).strip()
    return (content or None), bool(best is not None and content)


def aclass(text, vk, vo, gpt):
    """(label, has_answer_line, content) under the frozen leg-N grader.

    vk = passage k's value (value_p{k}), vo = the other passage's value. The
    matcher label 'a1' is a hit on vk, i.e. passage k (LABEL maps it to k).
    """
    content, has_line = legn_answer(text, gpt)
    c = mf.classify(content or "", vk, vo)
    return LABEL.get(c, c), has_line, content


def tci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    return {"n": n, "mean": m, "lo": m - t * se, "hi": m + t * se}


def boot_mean_ci(vals, seed=BOOT_SEED, n=BOOT_N):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    bs = np.array([rng.choice(vals, size=len(vals),
                              replace=True).mean() for _ in range(n)])
    return {"mean": float(vals.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": len(vals)}


def art_frame(rows, tasks, orig):
    T = {t["key"]: t for t in tasks}
    fr = []
    n_disagree = 0
    for r in rows:
        t = T.get(r["key"])
        if t is None:
            continue
        k = int(t.get("target_k", 1))
        m = orig[t["orig_key"]]
        assert int(m["target_k"]) == k, "target_k mismatch " + t["key"]
        vk, vo = m["value_p%d" % k], m["value_p%d" % (3 - k)]
        assert {vk, vo} == {t["a1"], t["a2"]}, "values != a1,a2 " + t["key"]
        gpt = bool(t.get("is_gpt"))
        cls, has_line, _ = aclass(r.get("text"), vk, vo, gpt)
        rcls = LABEL.get(mf.classify(r.get("answer_raw") or "", vk, vo))
        n_disagree += rcls != cls
        fr.append({"model": t.get("model_tag", "?"), "cut": r["cut"],
                   "arm": r["arm"], "article": t.get("article", "?"),
                   "comp": r["remaining_completion_tokens"],
                   "rtok": r["remaining_reasoning_tokens"],
                   "rword": r.get("remaining_reasoning_words", 0),
                   "cutw": t.get("cut_words", 0),
                   "origw": t.get("orig_words", 1),
                   "cls": cls,
                   "sw": r.get("post_switches", 0),
                   "parsed": 1 if has_line else 0,
                   "runner_parsed": 1 if r.get("answer_raw") else 0})
    return fr, n_disagree


def cell(fr, model, cut):
    sub = [x for x in fr if x["model"] == model and x["cut"] == cut]
    arts = sorted(set(x["article"] for x in sub))
    out = {"n_articles": len(arts)}
    out["V3"] = {"parsed_rate": sum(x["parsed"] for x in sub) / len(sub),
                 "n": len(sub)}
    y, yr = {}, {}
    for arm in ARMS:
        yc, yt, la = [], [], []
        for a in arts:
            cc = [x["comp"] for x in sub if x["arm"] == arm
                  and x["article"] == a]
            tt = [x["rtok"] for x in sub if x["arm"] == arm
                  and x["article"] == a]
            if cc:
                yc.append(math.log(max(1, sum(cc) / len(cc))))
                yt.append(math.log(max(1, sum(tt) / len(tt))))
                la.append(a)
        assert la == arts, "arm %s lacks articles in %s %s" % (arm, model,
                                                               cut)
        y[arm], yr[arm] = yc, yt
    out["ratios_comp"], out["ratios_rtok"] = {}, {}
    for cmp_a, base_a in PAIRS:
        d = [c - b for c, b in zip(y[cmp_a], y[base_a])]
        ci, cib = tci(d), tci(d, alpha=0.05 / 3)
        out["ratios_comp"]["%s/%s" % (cmp_a, base_a)] = {
            "ratio": math.exp(ci["mean"]), "lo": math.exp(ci["lo"]),
            "hi": math.exp(ci["hi"]), "lo_bonf": math.exp(cib["lo"]),
            "hi_bonf": math.exp(cib["hi"]), "n": ci["n"]}
        d2 = [c - b for c, b in zip(yr[cmp_a], yr[base_a])]
        ci2, cib2 = tci(d2), tci(d2, alpha=0.05 / 3)
        out["ratios_rtok"]["%s/%s" % (cmp_a, base_a)] = {
            "ratio": math.exp(ci2["mean"]), "lo": math.exp(ci2["lo"]),
            "hi": math.exp(ci2["hi"]), "lo_bonf": math.exp(cib2["lo"]),
            "hi_bonf": math.exp(cib2["hi"]), "n": ci2["n"]}
    out["share_k"], out["switches"], out["class_counts"] = {}, {}, {}
    for arm in ARMS:
        cnt = {}
        for x in sub:
            if x["arm"] == arm:
                cnt[x["cls"]] = cnt.get(x["cls"], 0) + 1
        out["class_counts"][arm] = cnt
        sa, sw = [], []
        for a in arts:
            cl = [x["cls"] for x in sub if x["arm"] == arm
                  and x["article"] == a]
            if cl:
                sa.append(sum(1 for c in cl if c == "k") / len(cl))
            vv = [x["sw"] for x in sub if x["arm"] == arm
                  and x["article"] == a]
            if vv:
                sw.append(sum(vv) / len(vv))
        out["share_k"][arm] = tci(sa)
        out["switches"][arm] = boot_mean_ci(sw)
    v2a, v2g = [], []
    for a in arts:
        nn = [(x["cutw"] + x["rword"]) / max(1, x["origw"]) for x in sub
              if x["arm"] == "NONE" and x["article"] == a]
        if nn:
            v2a.append(sum(nn) / len(nn))
            v2g.append(sum(math.log(max(1e-9, v)) for v in nn) / len(nn))
    out["V2_arith"] = {"geomean": float(math.exp(sum(
        math.log(max(1e-9, v)) for v in v2a) / len(v2a))) if v2a else None,
        "n": len(v2a), "superseded": True}
    out["V2"] = {"geomean": float(math.exp(sum(v2g) / len(v2g)))
                 if v2g else None, "n": len(v2g), "gate_ok": None}
    if out["V2"]["geomean"] is not None:
        out["V2"]["gate_ok"] = bool(0.80 <= out["V2"]["geomean"] <= 1.25)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, nargs="+")
    ap.add_argument("--tasks", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--orig", default=ORIG)
    a = ap.parse_args()
    tasks = [t for p in a.tasks for t in load(p)]
    orig = {t["key"]: t["meta"] for t in load(a.orig)}
    rows = [r for p in a.rows for r in load(p)]
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys)), "duplicate row keys: pass full rows only"
    fr, n_disagree = art_frame(rows, tasks, orig)
    n_parsed = sum(x["parsed"] for x in fr)
    n_rp = sum(x["runner_parsed"] for x in fr)
    v3 = n_parsed / len(fr) if fr else 0.0
    res = {"rows": len(fr), "parsed": n_parsed, "V3_rate": v3,
           "V3_ok": bool(v3 >= 0.95),
           "V3_runner_parse_rate": n_rp / len(fr) if fr else 0.0,
           "class_disagree_vs_runner_answer_raw": n_disagree, "cells": {}}
    for m in sorted(set(x["model"] for x in fr)):
        for cut in ("C1", "C2"):
            if any(x["model"] == m and x["cut"] == cut for x in fr):
                res["cells"]["%s|%s" % (m, cut)] = cell(fr, m, cut)
    res["gates_pass"] = bool(res["V3_ok"] and all(
        c["V2"]["gate_ok"] for c in res["cells"].values()))
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("rows=%d parsed=%d V3=%.4f ok=%s runner_parse=%.4f "
          "class_disagree_vs_answer_raw=%d" % (
              res["rows"], n_parsed, v3, res["V3_ok"],
              res["V3_runner_parse_rate"], n_disagree))
    for k in sorted(res["cells"]):
        c = res["cells"][k]
        print("== %s n_art=%d V2=%.3f gate=%s V2_arith (superseded)=%.3f" % (
            k, c["n_articles"], c["V2"]["geomean"] or -1,
            c["V2"]["gate_ok"], c["V2_arith"]["geomean"] or -1))
        for pk, pv in sorted(c["ratios_comp"].items()):
            print("  comp %s: %.3f [%.3f,%.3f] bonf [%.3f,%.3f] n=%d" % (
                pk, pv["ratio"], pv["lo"], pv["hi"], pv["lo_bonf"],
                pv["hi_bonf"], pv["n"]))
        for arm in ARMS:
            print("  share_k %s: %.3f n=%d sw: %.2f [%.2f,%.2f] cls=%s" % (
                arm, c["share_k"][arm]["mean"], c["share_k"][arm]["n"],
                c["switches"][arm]["mean"], c["switches"][arm]["lo"],
                c["switches"][arm]["hi"], c["class_counts"][arm]))


if __name__ == "__main__":
    main()
