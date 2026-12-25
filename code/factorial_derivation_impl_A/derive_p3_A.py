#!/usr/bin/env python3
"""W449 P3 derivation, implementation A (Muse). Spec: notes/P3_DERIVATION_SPEC_2026-09-26.md
(binding; prespec notes/P3_FORM_AUTHORITY_PRESPEC_2026-09-26.md + Amendment 1 wins on conflict).

Implements (quotes): "y = ln(arithmetic mean of C over valid reps)",
"COMPLETE articles J_w = articles with >= 1 valid rep in ALL five arms of wording w",
"FORM = 1/2[(y_A0 - y_I0) + (y_A1 - y_I1)]", "AUTH = 1/2[(y_I1 - y_I0) + (y_A1 - y_A0)]",
"INT = (y_A1 - y_I1) - (y_A0 - y_I0)", "each cell minus P: y_x - y_P",
"est = mean over articles; sd; n = |J_w|; 95% two-sided t interval (df = n - 1)",
"p_gt0 = one-sided p for est > 0 (1 - T_cdf(t)); p_lt0 = 1 - p_gt0",
"ratio forms exp(est), exp(lo), exp(hi)",
"p_FORM = max(p_gt0 FORM_a, p_gt0 FORM_b)", "Holm at familywise 0.025 over {FORM, AUTH} "
"(sort p ascending; reject first if p1 < 0.0125, then second if p2 < 0.025)",
"p_tost = max(p for est > -m25, p for est < m25)", "m25 = ln(4/3)",
"VALID row: `completion_tokens` is an int (capped rows included at their token count)",
"Anchor: pool both seed blocks per wording (R = 16)",
"F_x: share of valid rows whose graded answer equals passage <k>'s value" (capped = failure).

Choices where spec is silent (also asserted in reconcile if B differs):
(a) arms keys = task meta.arm verbatim (a: I0a,I1a,A0a,A1a,P; b: I0b,I1b,A0b,A1b,Pb).
(b) sd = sample sd (ddof=1); se = sd/sqrt(n).
(c) mean_y over J_w; F/n_rows/n_capped over all valid rows of the arm (ITT).
(d) capped iff finish_reason == 'length' or C >= unit max_tokens (P2 rio.mark_capped rule).
(e) follow iff (not capped) and classify(content,a1,a2) == side of value_p<k> (P2 mz rule).
(f) R contrasts paired over J_w articles having yR in all five arms (== J_w in practice).
(g) zero-variance / n<3 / non-finite -> NOT_COMPUTABLE (null float leaves).
"""
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P3 = os.path.join(ROOT, "analysis", "p3")

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

H1 = _load("p3a_h1", os.path.join(ROOT, "analysis", "arbq", "test", "clean_hf1.py"))
H2 = _load("p3a_h2", os.path.join(ROOT, "analysis", "arbq", "test", "clean_hf2.py"))
X3 = _load("p3a_x3", os.path.join(ROOT, "analysis", "arbq2", "x3_normalize.py"))
MF = _load("p3a_mf", os.path.join(ROOT, "analysis", "arbn3", "arbn_match_frozen.py"))

GRADER_FILES = [
    "analysis/arbq/test/clean_hf1.py",
    "analysis/arbq/test/clean_hf2.py",
    "analysis/arbq2/x3_normalize.py",
    "analysis/arbn3/arbn_match_frozen.py",
]

def file_shas():
    out = {}
    for rel in GRADER_FILES:
        h = hashlib.sha256()
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
        out[rel] = h.hexdigest()
    return out

M25 = math.log(4.0 / 3.0)
AN = re.compile(r"ANSWER\s*:", re.IGNORECASE)
FIN = "<|channel|>final<|message|>"

MODELS = ("anchor", "gptoss20b", "gptoss120b")
IS_GPT = {"anchor": False, "gptoss20b": True, "gptoss120b": True}
TASKS = {
    ("anchor", "a"): "analysis/p3/tasks/p3_anchor_a.jsonl",
    ("anchor", "b"): "analysis/p3/tasks/p3_anchor_b.jsonl",
    ("gptoss20b", "a"): "analysis/p3/tasks/p3_20b_a.jsonl",
    ("gptoss20b", "b"): "analysis/p3/tasks/p3_20b_b.jsonl",
    ("gptoss120b", "a"): "analysis/p3/tasks/p3_120b_a.jsonl",
    ("gptoss120b", "b"): "analysis/p3/tasks/p3_120b_b.jsonl",
}
UNITS = {
    ("anchor", "a"): ["analysis/p3/out/out_anchor_a_s4200", "analysis/p3/out/out_anchor_a_s4300"],
    ("anchor", "b"): ["analysis/p3/out/out_anchor_b_s4200", "analysis/p3/out/out_anchor_b_s4300"],
    ("gptoss20b", "a"): ["analysis/p3/out/out_20b_a"],
    ("gptoss20b", "b"): ["analysis/p3/out/out_20b_b"],
    ("gptoss120b", "a"): ["analysis/p3/out/out_120b_a"],
    ("gptoss120b", "b"): ["analysis/p3/out/out_120b_b"],
}
ARMS = {"a": ["I0a", "I1a", "A0a", "A1a", "P"], "b": ["I0b", "I1b", "A0b", "A1b", "Pb"]}
def _t():
    from scipy.stats import t as _t
    return _t

def contrast_stats(ds):
    n = len(ds)
    if n < 3:
        return {"est": None, "sd": None, "n": n, "lo": None, "hi": None,
                "p_gt0": None, "p_lt0": None, "ratio": None,
                "ratio_lo": None, "ratio_hi": None, "p_tost": None}
    est = sum(ds) / n
    var = sum((x - est) ** 2 for x in ds) / (n - 1)
    if not math.isfinite(est) or not math.isfinite(var) or var <= 0:
        return {"est": None, "sd": None, "n": n, "lo": None, "hi": None,
                "p_gt0": None, "p_lt0": None, "ratio": None,
                "ratio_lo": None, "ratio_hi": None, "p_tost": None}
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    td = _t()
    tcrit = float(td.ppf(0.975, n - 1))
    lo, hi = est - tcrit * se, est + tcrit * se
    tstat = est / se
    p_gt0 = float(1.0 - td.cdf(tstat, n - 1))
    p_lt0 = float(1.0 - p_gt0)
    t1 = (est + M25) / se
    t2 = (est - M25) / se
    p_tost = float(max(1.0 - td.cdf(t1, n - 1), td.cdf(t2, n - 1)))
    return {"est": est, "sd": sd, "n": n, "lo": lo, "hi": hi,
            "p_gt0": p_gt0, "p_lt0": p_lt0, "ratio": math.exp(est),
            "ratio_lo": math.exp(lo), "ratio_hi": math.exp(hi), "p_tost": p_tost}

def holm2(p_a, p_b, alpha=0.025):
    order = sorted((("a", p_a), ("b", p_b)), key=lambda kv: kv[1])
    rej = {"a": False, "b": False}
    if order[0][1] < alpha / 2:
        rej[order[0][0]] = True
        if order[1][1] < alpha:
            rej[order[1][0]] = True
    return rej

SIMPLE_PAIRS = (("A0/I0", "A0", "I0"), ("A1/I1", "A1", "I1"),
                ("I1/I0", "I1", "I0"), ("A1/A0", "A1", "A0"),
                ("I0/P", "I0", "P"), ("I1/P", "I1", "P"),
                ("A0/P", "A0", "P"), ("A1/P", "A1", "P"))

def simple_stats(ds):
    n = len(ds)
    null = {"est": None, "lo": None, "hi": None, "ratio": None,
            "ratio_lo": None, "ratio_hi": None, "n": n}
    if n < 3:
        return null
    est = sum(ds) / n
    var = sum((x - est) ** 2 for x in ds) / (n - 1)
    if not math.isfinite(est) or not math.isfinite(var) or var <= 0:
        return null
    se = math.sqrt(var) / math.sqrt(n)
    q = float(_t().ppf(0.975, n - 1))
    lo, hi = est - q * se, est + q * se
    return {"est": est, "lo": lo, "hi": hi, "ratio": math.exp(est),
            "ratio_lo": math.exp(lo), "ratio_hi": math.exp(hi), "n": n}

def grade(text, a1, a2, is_gpt):
    t = H1.clean_text(text or "")
    if is_gpt:
        t = H1.clean_text(H2.clean_hf2_text(t))
    else:
        if "</think>" not in t:
            return "none", ""
        t = t.split("</think>", 1)[1]
    t = X3.x3_normalize(t)
    lines = t.splitlines()
    best = None
    for ln in lines:
        if AN.search(ln):
            best = AN.split(ln, 1)[1]
    if best is not None:
        content = best.strip()
    else:
        cands = [ln for ln in lines if ln.strip()]
        content = cands[-1].strip() if cands else ""
    if content == "":
        return "none", ""
    return MF.classify(content, a1, a2), content
def load_tasks(rel):
    idx = {}
    with open(os.path.join(ROOT, rel)) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                idx[r["key"]] = r
    return idx

def unit_max_tokens(unit):
    with open(os.path.join(ROOT, unit, "header.json")) as f:
        return json.load(f).get("max_tokens", 10 ** 12)

def derive_wording(model, w, tasks):
    arms = ARMS[w]
    per = {(a, d): {"C": [], "R": [], "fol": [], "cap": []} for a in arms for d in set(
        t["doc"] for t in tasks.values())}
    arts = set(t["doc"] for t in tasks.values())
    for unit in UNITS[(model, w)]:
        mxt = unit_max_tokens(unit)
        with open(os.path.join(ROOT, unit, "rows.jsonl")) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                ct = r.get("completion_tokens")
                if not isinstance(ct, int) or isinstance(ct, bool):
                    continue
                k = r.get("key")
                t = tasks.get(k)
                if t is None:
                    continue
                arm = t["meta"]["arm"]
                doc = t["doc"]
                rt = r.get("reasoning_tokens")
                rtv = rt if isinstance(rt, int) and not isinstance(rt, bool) else None
                cap = (r.get("finish_reason") == "length") or (ct >= mxt)
                a1, a2 = t["meta"]["a1"], t["meta"]["a2"]
                tk = t["meta"]["target_k"]
                vpk = t["meta"]["value_p%d" % tk]
                want = "a1" if a1 == vpk else ("a2" if a2 == vpk else None)
                cls, _ = grade(r.get("text"), a1, a2, IS_GPT[model])
                fol = (not cap) and (want is not None) and (cls == want)
                e = per.get((arm, doc))
                if e is None:
                    continue
                e["C"].append(ct)
                if rtv is not None:
                    e["R"].append(rtv)
                e["fol"].append(1 if fol else 0)
                e["cap"].append(1 if cap else 0)
    y, yR = {}, {}
    for (arm, doc), e in per.items():
        if e["C"]:
            y[(arm, doc)] = math.log(sum(e["C"]) / len(e["C"]))
        if e["R"]:
            yR[(arm, doc)] = math.log(sum(e["R"]) / len(e["R"]))
    J = sorted(d for d in arts if all((a, d) in y for a in arms))
    JR = sorted(d for d in J if all((a, d) in yR for a in arms))
    out_arms = {}
    for a in arms:
        rows = sum(len(per[(a, d)]["C"]) for d in arts if (a, d) in per)
        fol = sum(sum(per[(a, d)]["fol"]) for d in arts if (a, d) in per)
        cap = sum(sum(per[(a, d)]["cap"]) for d in arts if (a, d) in per)
        my = sum(y[(a, d)] for d in J) / len(J) if J and all((a, d) in y for d in J) else None
        myR = sum(yR[(a, d)] for d in JR) / len(JR) if JR and all((a, d) in yR for d in JR) else None
        out_arms[a] = {"mean_y": my, "mean_yR": myR, "F": (fol / rows if rows else None),
                       "n_rows": rows, "n_capped": cap}
    S = {"I0": arms[0], "I1": arms[1], "A0": arms[2], "A1": arms[3], "P": arms[4]}
    Ckeys = ["FORM", "AUTH", "INT", "I0-P", "I1-P", "A0-P", "A1-P"]
    C, R = {}, {}
    for kk in Ckeys:
        dc = []
        for d in J:
            g = lambda s: y[(S[s], d)]
            if kk == "FORM":
                dc.append(0.5 * ((g("A0") - g("I0")) + (g("A1") - g("I1"))))
            elif kk == "AUTH":
                dc.append(0.5 * ((g("I1") - g("I0")) + (g("A1") - g("A0"))))
            elif kk == "INT":
                dc.append((g("A1") - g("I1")) - (g("A0") - g("I0")))
            else:
                x = kk.split("-")[0]
                dc.append(g(x) - g("P"))
        C[kk] = contrast_stats(dc)
        dr = []
        for d in JR:
            g = lambda s: yR[(S[s], d)]
            if kk == "FORM":
                dr.append(0.5 * ((g("A0") - g("I0")) + (g("A1") - g("I1"))))
            elif kk == "AUTH":
                dr.append(0.5 * ((g("I1") - g("I0")) + (g("A1") - g("A0"))))
            elif kk == "INT":
                dr.append((g("A1") - g("I1")) - (g("A0") - g("I0")))
            else:
                x = kk.split("-")[0]
                dr.append(g(x) - g("P"))
        R[kk] = contrast_stats(dr)
    return {"n_complete": len(J), "n_dropped": len(arts) - len(J),
            "arms": out_arms, "C": C, "R": R}
def derive_model(model):
    wa = derive_wording(model, "a", load_tasks(TASKS[(model, "a")]))
    wb = derive_wording(model, "b", load_tasks(TASKS[(model, "b")]))
    pF = max(wa["C"]["FORM"]["p_gt0"], wb["C"]["FORM"]["p_gt0"])
    pA = max(wa["C"]["AUTH"]["p_gt0"], wb["C"]["AUTH"]["p_gt0"])
    h = holm2(pF, pA)
    pFl = max(wa["C"]["FORM"]["p_lt0"], wb["C"]["FORM"]["p_lt0"])
    pAl = max(wa["C"]["AUTH"]["p_lt0"], wb["C"]["AUTH"]["p_lt0"])
    hl = holm2(pFl, pAl)
    tests = {"p_FORM": pF, "p_AUTH": pA, "holm_FORM": h["a"], "holm_AUTH": h["b"],
             "p_FORM_lt": pFl, "p_AUTH_lt": pAl, "holm_FORM_lt": hl["a"],
             "holm_AUTH_lt": hl["b"]}
    return {"a": wa, "b": wb, "tests": tests}

def derive_simple_wording(model, w, tasks):
    arms = ARMS[w]
    docs = set(t["doc"] for t in tasks.values())
    per = {(a, d): {"C": [], "R": []} for a in arms for d in docs}
    for unit in UNITS[(model, w)]:
        with open(os.path.join(ROOT, unit, "rows.jsonl")) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                ct = r.get("completion_tokens")
                if not isinstance(ct, int) or isinstance(ct, bool):
                    continue
                t = tasks.get(r.get("key"))
                if t is None:
                    continue
                arm, doc = t["meta"]["arm"], t["doc"]
                if (arm, doc) not in per:
                    continue
                per[(arm, doc)]["C"].append(ct)
                rt = r.get("reasoning_tokens")
                if isinstance(rt, int) and not isinstance(rt, bool):
                    per[(arm, doc)]["R"].append(rt)
    y = {k: math.log(sum(v["C"]) / len(v["C"])) for k, v in per.items() if v["C"]}
    yR = {k: math.log(sum(v["R"]) / len(v["R"])) for k, v in per.items() if v["R"]}
    arts = set(t["doc"] for t in tasks.values())
    J = sorted(d for d in arts if all((a, d) in y for a in arms))
    JR = sorted(d for d in J if all((a, d) in yR for a in arms))
    S = {"I0": arms[0], "I1": arms[1], "A0": arms[2], "A1": arms[3], "P": arms[4]}
    C, R = {}, {}
    for name, a, b in SIMPLE_PAIRS:
        C[name] = simple_stats([y[(S[a], d)] - y[(S[b], d)] for d in J])
        R[name] = simple_stats([yR[(S[a], d)] - yR[(S[b], d)] for d in JR])
    return {"C": C, "R": R}

def derive_simple_all():
    return {m: {w: derive_simple_wording(m, w, load_tasks(TASKS[(m, w)]))
                for w in ("a", "b")} for m in MODELS}

CSV_FX = (("declarative/imperative (no claim)", "A0/I0"),
          ("claim/no claim (with decision)", "I1/I0"),
          ("bare claim/declarative decision", "A1/A0"))

def selftest():
    s = contrast_stats([0.5, -0.5, 0.5, -0.5])
    assert abs(s["est"]) < 1e-15 and abs(s["p_gt0"] - 0.5) < 1e-9
    assert abs(s["p_gt0"] + s["p_lt0"] - 1.0) < 1e-12
    assert s["lo"] < s["est"] < s["hi"] and abs(s["ratio"] - 1.0) < 1e-12
    t = contrast_stats([0.1, 0.2, 0.3])
    assert abs(t["est"] - 0.2) < 1e-15 and abs(t["sd"] - 0.1) < 1e-12
    assert t["lo"] < 0.2 < t["hi"] and t["p_gt0"] < 0.5
    z = contrast_stats([0.01, -0.01, 0.02, -0.02, 0.0])
    assert 0.0 < z["p_tost"] < 1.0
    assert holm2(0.01, 0.02) == {"a": True, "b": True}
    assert holm2(0.02, 0.03) == {"a": False, "b": False}
    assert holm2(0.001, 0.5) == {"a": True, "b": False}
    c, _ = grade("x</think>\nANSWER: ground floor", "ground floor", "top floor", False)
    assert c == "a1", c
    c, _ = grade("no think marker", "ground floor", "top floor", False)
    assert c == "none", c
    g = "pre<|channel|>final<|message|>**ANSWER: 94**<|return|>"
    c, _ = grade(g, "94", "86", True)
    assert c == "a1", c
    print("selftest: 9/9 PASS")

def main():
    selftest()
    out = {m: derive_model(m) for m in MODELS}
    dp = os.path.join(P3, "derive_A", "p3_A.json")
    with open(dp, "w") as f:
        json.dump(out, f, sort_keys=True)
        f.write("\n")
    smp = derive_simple_all()
    sp = os.path.join(P3, "derive_A", "p3_A_simple.json")
    with open(sp, "w") as f:
        json.dump(smp, f, sort_keys=True)
        f.write("\n")
    cp = os.path.join(P3, "p3_factorial.csv")
    with open(cp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "wording", "effect", "ratio", "lo", "hi"])
        for m in MODELS:
            for wd in ("a", "b"):
                for fx, sc in CSV_FX:
                    s = smp[m][wd]["C"][sc]
                    w.writerow([m, wd, fx, s["ratio"], s["ratio_lo"],
                                s["ratio_hi"]])
    for rel, sha in sorted(file_shas().items()):
        print("grader %s %s" % (sha, rel))

if __name__ == "__main__":
    main()
