"""S556 OPEN DERIVE, implementation B (independent).

From spec notes/S556_OPEN_DERIVE_BRIEF_2026-11-12.md alone.
t quantile: scipy.stats.t.ppf (scipy installed); fallback own impl otherwise.
"""
import csv
import glob
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(ROOT, "analysis/arbn3/deriv_A"))
import tx
tx.assert_imports(ROOT)
H = tx.load_helpers()
sys.path.insert(0, os.path.join(ROOT, "analysis/arbq2"))
import x3_normalize as x3mod

try:
    from scipy.stats import t as _tdist
    T_METHOD = "scipy.stats.t.ppf"
    def tcrit(df):
        return float(_tdist.ppf(0.975, df))
except Exception:
    T_METHOD = "own-t-ppf (Acklam z + Cornish-Fisher)"

    def tcrit(df):
        an = [3.387132872796366608, 133.14166789178437745,
              1971.5909503065514427, 13731.693765509461125,
              45921.953931549871457, 67265.770927008700853,
              33430.575583588128105, 2509.0809287301226727]
        bn = [42.313330701600911252, 687.1870074920579089,
              5394.1960214247511077, 21213.794301586595867,
              39307.89580009271061, 28729.085735721942674,
              5226.495278852854561]
        q = 0.475
        r = q * q
        na = an[0]
        for c in an[1:]:
            na = na * r + c
        db = bn[0]
        for c in bn[1:]:
            db = db * r + c
        z = q * na / (db * r + 1.0)
        v = float(df)
        z2 = z * z
        return z + (z2 * z + z) / (4 * v) + \
            (5 * z2 * z2 * z + 16 * z2 * z + 3 * z) / (96 * v * v)

IS_GPT = {"anchor": False, "20b": True, "120b": True}
MODELS = ["anchor", "20b", "120b"]
RATIO_PAIRS = [("V0", "AG"), ("D", "AG"), ("A0", "AG"), ("P", "D"),
               ("A1", "A0"), ("ET", "V0")]
CONTRAST_PAIRS = [("V0", "AG"), ("D", "AG"), ("ET", "V0")]
ARMS = ["AG", "V0", "D", "P", "A0", "A1", "ET"]
CAP_TOK = 126976


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_open_rows(model):
    d = os.path.join(ROOT, "analysis/reb_s8/open/out_%s" % model)
    files = sorted(glob.glob(os.path.join(d, "rows*.jsonl")))
    rows = []
    for p in files:
        rows.extend(load_jsonl(p))
    return rows


def load_fixed_rows(model):
    p = os.path.join(ROOT, "analysis/reb_r1/out/out_%s_ST/rows.jsonl" % model)
    return load_jsonl(p)


def task_meta_map(path):
    m = {}
    for r in load_jsonl(path):
        m[r["key"]] = r.get("meta") or {}
    return m


def mget(row, tmap, field):
    m = row.get("meta") or {}
    if m.get(field) is not None:
        return m.get(field)
    t = tmap.get(row.get("key"), {})
    return t.get(field)


def costs(row):
    try:
        ct = int(row.get("completion_tokens"))
    except Exception:
        ct = None
    try:
        rt = int(row.get("reasoning_tokens"))
    except Exception:
        rt = None
    C = max(1, ct) if ct is not None else None
    if row.get("think_closed") is False or "reasoning_tokens" not in row:
        R = C
    else:
        R = max(1, rt) if rt is not None else None
    return C, R


def is_valid(row, C):
    return C is not None and row.get("think_closed") is True


def is_capped(row, C):
    if row.get("finish_reason") == "length":
        return True
    if C is not None and C >= CAP_TOK:
        return True
    return False


def grade_row(text, a1, a2, is_gpt):
    cls, _content, _nof = tx.legn_class(text or "", a1, a2, is_gpt, H)
    if cls == "conflict":
        return "CONFLICT"
    if cls == "a1":
        return "a1"
    if cls == "a2":
        return "a2"
    return "other"
def arm_of(row, tmap):
    a = mget(row, tmap, "arm")
    if a is None:
        a = row.get("arm")
    return a


def doc_of(row, tmap):
    d = row.get("doc")
    if d is not None:
        return d
    t = tmap.get(row.get("key"), {})
    return t.get("doc", t.get("cluster"))


def article_arm_values(rows, tmap, which):
    bydoc = {}
    for r in rows:
        C, R = costs(r)
        if not is_valid(r, C):
            continue
        v = C if which == "C" else R
        if v is None:
            continue
        doc = doc_of(r, tmap)
        arm = arm_of(r, tmap)
        bydoc.setdefault(doc, {}).setdefault(arm, []).append(v)
    out = {}
    for doc, arms in bydoc.items():
        for arm, vs in arms.items():
            if len(vs) >= 6:
                out.setdefault(arm, {})[doc] = math.log(
                    math.fsum(vs) / len(vs))
    return out


def tratio(yA, yB):
    docs = sorted(set(yA) & set(yB))
    n = len(docs)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    d = [yA[x] - yB[x] for x in docs]
    m = math.fsum(d) / n
    if n < 2:
        return (math.exp(m), float("nan"), float("nan"), n)
    var = math.fsum((v - m) ** 2 for v in d) / (n - 1)
    se = math.sqrt(var) / math.sqrt(n)
    t = tcrit(n - 1)
    return (math.exp(m), math.exp(m - t * se), math.exp(m + t * se), n)


def removal_est(yV0, yD, yAG):
    docs = sorted(set(yV0) & set(yD) & set(yAG))
    n = len(docs)
    if n == 0:
        return (float("nan"), docs)
    md = math.fsum(yD[x] - yAG[x] for x in docs) / n
    mv = math.fsum(yV0[x] - yAG[x] for x in docs) / n
    return (1.0 - md / mv, docs)


def bootstrap(vals_fn, n, seed=5199, reps=2000):
    rng = random.Random(seed)
    outs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        outs.append(vals_fn(idx))
    outs.sort()
    return outs[50], outs[1949]


def et_conflict(rows, tmap, is_gpt):
    perdoc = {}
    for r in rows:
        if arm_of(r, tmap) != "ET":
            continue
        C, _R = costs(r)
        if not is_valid(r, C) or is_capped(r, C):
            continue
        a1 = mget(r, tmap, "a1")
        a2 = mget(r, tmap, "a2")
        perdoc.setdefault(doc_of(r, tmap), []).append(
            grade_row(r.get("text"), a1, a2, is_gpt))
    elig = sorted(doc for doc, v in perdoc.items() if len(v) >= 6)
    n = len(elig)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    pool = [c for doc in elig for c in perdoc[doc]]
    est = sum(1 for c in pool if c == "CONFLICT") / len(pool)

    def fn(idx):
        p = [c for i in idx for c in perdoc[elig[i]]]
        return sum(1 for c in p if c == "CONFLICT") / len(p)
    lo, hi = bootstrap(fn, n)
    return (est, lo, hi, n)


def compliance(rows, tmap, is_gpt, arm):
    perdoc = {}
    for r in rows:
        if arm_of(r, tmap) != arm:
            continue
        C, _R = costs(r)
        if not is_valid(r, C) or is_capped(r, C):
            continue
        a1 = mget(r, tmap, "a1")
        a2 = mget(r, tmap, "a2")
        k = mget(r, tmap, "r1_frozen_k")
        try:
            k = int(k)
        except Exception:
            k = None
        pk = mget(r, tmap, "value_p1" if k == 1 else "value_p2")
        cls = grade_row(r.get("text"), a1, a2, is_gpt)
        aval = a1 if cls == "a1" else (a2 if cls == "a2" else None)
        ok = aval is not None and pk is not None and aval == pk
        perdoc.setdefault(doc_of(r, tmap), []).append(ok)
    docs = sorted(doc for doc, v in perdoc.items() if len(v) >= 6)
    shares = [sum(perdoc[d]) / len(perdoc[d]) for d in docs]
    n = len(docs)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    est = math.fsum(shares) / n

    def fn(idx):
        return math.fsum(shares[i] for i in idx) / n
    lo, hi = bootstrap(fn, n)
    return (min(1.0, max(0.0, est)), min(1.0, max(0.0, lo)),
            min(1.0, max(0.0, hi)), n)
def contrast_est(oyA, oyB, fyA, fyB):
    docs = sorted(set(oyA) & set(oyB) & set(fyA) & set(fyB))
    n = len(docs)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    e = [(oyA[x] - oyB[x]) - (fyA[x] - fyB[x]) for x in docs]
    m = math.fsum(e) / n
    if n < 2:
        return (math.exp(m), float("nan"), float("nan"), n)
    var = math.fsum((v - m) ** 2 for v in e) / (n - 1)
    se = math.sqrt(var) / math.sqrt(n)
    t = tcrit(n - 1)
    return (math.exp(m), math.exp(m - t * se), math.exp(m + t * se), n)


def t1_final(text, is_gpt):
    t = text or ""
    if is_gpt:
        mark = "<|channel|>final<|message|>"
        if mark not in t:
            return ""
        f = t.split(mark)[-1]
        for cut in ("<|return|>", "<|end|>"):
            if cut in f:
                f = f.split(cut)[0]
        return f
    if "</think>" not in t:
        return ""
    return t.split("</think>")[-1]


def t1_states(rows, tmap, is_gpt):
    out = {}
    for arm in ARMS:
        sub = [r for r in rows if arm_of(r, tmap) == arm]
        n = len(sub)
        c = {"a1": 0, "a2": 0, "both": 0, "neither": 0}
        for r in sub:
            f = x3mod.x3_normalize(t1_final(
                r.get("turn1_text"), is_gpt)).lower()
            a1 = mget(r, tmap, "a1") or ""
            a2 = mget(r, tmap, "a2") or ""
            h1 = a1.lower() in f if a1 else False
            h2 = a2.lower() in f if a2 else False
            if h1 and h2:
                c["both"] += 1
            elif h1:
                c["a1"] += 1
            elif h2:
                c["a2"] += 1
            else:
                c["neither"] += 1
        out[arm] = (n, {k: (v / n if n else 0.0)
                        for k, v in c.items()})
    return out


def t1_desc(rows, tmap):
    out = {}
    for arm in ARMS:
        sub = [r for r in rows if arm_of(r, tmap) == arm]
        cts = [int(r["turn1_completion_tokens"]) for r in sub
               if r.get("turn1_completion_tokens") is not None]
        out[arm] = {
            "n": len(sub),
            "mean": math.fsum(cts) / len(cts) if cts else float("nan"),
            "median": statistics.median(cts) if cts else float("nan"),
            "nofinal": sum(1 for r in sub if r.get("turn1_no_final")),
            "cap": sum(1 for r in sub
                       if r.get("turn1_finish_reason") == "length"),
        }
    return out
def integrity_open(rows, tmap, task_keys):
    rkeys = [r.get("key") for r in rows]
    per_arm = {}
    for arm in ARMS:
        sub = [r for r in rows if arm_of(r, tmap) == arm]
        tc, cap, tnf = 0, 0, 0
        for r in sub:
            C, _R = costs(r)
            if r.get("think_closed") is False:
                tc += 1
            if is_capped(r, C):
                cap += 1
            if r.get("turn1_no_final"):
                tnf += 1
        per_arm[arm] = {"n": len(sub), "think_closed_false": tc,
                        "capped": cap, "turn1_no_final": tnf}
    seed_bad = sum(1 for r in rows
                   if r.get("seed2") is None or r.get("seed1") is None
                   or r["seed2"] - r["seed1"] != 4000003)
    return {"n_rows": len(rows),
            "n_unique_key_rep": len(set(
                (r.get("key"), r.get("rep")) for r in rows)),
            "keys_equal_tasks": set(rkeys) == set(task_keys),
            "n_keys_rows": len(set(rkeys)),
            "n_keys_tasks": len(set(task_keys)),
            "seed_delta_bad": seed_bad,
            "per_arm": per_arm}


def integrity_fixed(rows, tmap, task_keys):
    rkeys = [r.get("key") for r in rows]
    per_arm = {}
    for arm in ARMS:
        sub = [r for r in rows if arm_of(r, tmap) == arm]
        tc, cap = 0, 0
        for r in sub:
            C, _R = costs(r)
            if r.get("think_closed") is False:
                tc += 1
            if is_capped(r, C):
                cap += 1
        per_arm[arm] = {"n": len(sub), "think_closed_false": tc,
                        "capped": cap}
    return {"n_rows": len(rows),
            "n_unique_key_rep": len(set(
                (r.get("key"), r.get("rep")) for r in rows)),
            "keys_equal_tasks": set(rkeys) == set(task_keys),
            "n_keys_rows": len(set(rkeys)),
            "n_keys_tasks": len(set(task_keys)),
            "per_arm": per_arm}
def removal_ci(yV0, yD, yAG):
    re_, docs = removal_est(yV0, yD, yAG)
    n = len(docs)
    if n == 0:
        return (re_, float("nan"), float("nan"), 0)

    def fn(idx):
        dd = [docs[i] for i in idx]
        md = math.fsum(yD[x] - yAG[x] for x in dd) / len(dd)
        mv = math.fsum(yV0[x] - yAG[x] for x in dd) / len(dd)
        return 1.0 - md / mv
    lo, hi = bootstrap(fn, n)
    return (re_, lo, hi, n)


def main():
    otasks = load_jsonl(os.path.join(
        ROOT, "analysis/reb_s8/open/tasks/s552_t1.jsonl"))
    otmap = {r["key"]: (r.get("meta") or {}) for r in otasks}
    okeys = [r["key"] for r in otasks]
    est = []
    integ = {"t_method": T_METHOD}
    for model in MODELS:
        gpt = IS_GPT[model]
        rows = load_open_rows(model)
        frows = load_fixed_rows(model)
        fmap = task_meta_map(os.path.join(
            ROOT, "analysis/reb_r1/tasks/r1_%s_ST.jsonl" % model))
        integ["open_" + model] = integrity_open(rows, otmap, okeys)
        integ["fixed_" + model] = integrity_fixed(
            frows, fmap, list(fmap.keys()))
        oyC = article_arm_values(rows, otmap, "C")
        oyR = article_arm_values(rows, otmap, "R")
        fyC = article_arm_values(frows, fmap, "C")
        for (A, B) in RATIO_PAIRS:
            e, lo, hi, n = tratio(oyC.get(A, {}), oyC.get(B, {}))
            est.append((model, "%s_%s" % (A, B), "C", e, lo, hi, n))
        for (A, B) in RATIO_PAIRS:
            e, lo, hi, n = tratio(oyR.get(A, {}), oyR.get(B, {}))
            est.append((model, "%s_%s" % (A, B), "R", e, lo, hi, n))
        e, lo, hi, n = removal_ci(
            oyC.get("V0", {}), oyC.get("D", {}), oyC.get("AG", {}))
        est.append((model, "REMOVAL", "C", e, lo, hi, n))
        e, lo, hi, n = et_conflict(rows, otmap, gpt)
        est.append((model, "ET_CONFLICT", "ans", e, lo, hi, n))
        for arm, code in (("D", "F_D"), ("A0", "F_A0"),
                          ("A1", "F_A1")):
            e, lo, hi, n = compliance(rows, otmap, gpt, arm)
            est.append((model, code, "ans", e, lo, hi, n))
        for (A, B) in CONTRAST_PAIRS:
            e, lo, hi, n = contrast_est(
                oyC.get(A, {}), oyC.get(B, {}),
                fyC.get(A, {}), fyC.get(B, {}))
            est.append((model, "CONTRAST_%s_%s" % (A, B),
                        "C", e, lo, hi, n))
        for (A, B) in RATIO_PAIRS:
            e, lo, hi, n = tratio(fyC.get(A, {}), fyC.get(B, {}))
            est.append((model, "FIXED_%s_%s" % (A, B),
                        "C", e, lo, hi, n))
        e, lo, hi, n = removal_ci(
            fyC.get("V0", {}), fyC.get("D", {}), fyC.get("AG", {}))
        est.append((model, "FIXED_REMOVAL", "C", e, lo, hi, n))
        e, lo, hi, n = et_conflict(frows, fmap, gpt)
        est.append((model, "FIXED_ET_CONFLICT", "ans", e, lo, hi, n))
        desc = t1_desc(rows, otmap)
        states = t1_states(rows, otmap, gpt)
        for arm in ARMS:
            d = desc[arm]
            est.append((model, "T1_MEAN_%s" % arm, "t1",
                        d["mean"], None, None, d["n"]))
            est.append((model, "T1_MEDIAN_%s" % arm, "t1",
                        d["median"], None, None, d["n"]))
            est.append((model, "T1_NOFINAL_%s" % arm, "t1",
                        float(d["nofinal"]), None, None, d["n"]))
            est.append((model, "T1_CAP_%s" % arm, "t1",
                        float(d["cap"]), None, None, d["n"]))
            n, s = states[arm]
            for k, code in (("a1", "A1"), ("a2", "A2"),
                            ("both", "BOTH"), ("neither", "NEITHER")):
                est.append((model, "T1_STATES_%s_%s" % (code, arm),
                            "t1", s[k], None, None, n))
    exp = {"anchor": (16.39, 1.04, 0.17, 85), "20b": (3.37, 1.42, 0.77,
                                                     89),
           "120b": (2.68, 1.29, 0.69, 92)}
    lut = {(m, e): (v, lo, hi, n) for (m, e, _mc, v, lo, hi, n) in est}
    print("t_method: %s" % T_METHOD)
    ok_all = True
    for model in MODELS:
        vals = [lut[(model, "FIXED_%s" % c)][0] for c in
                ("V0_AG", "D_AG", "ET_V0")]
        got = tuple(round(v, 2) for v in vals)
        conf = lut[(model, "FIXED_ET_CONFLICT")][0]
        pct = int(round(conf * 100))
        ok = got == exp[model][:3] and pct == exp[model][3]
        ok_all = ok_all and ok
        print("REGRESS %s fixed=%s conflict=%d%% want=%s %s" % (
            model, got, pct, exp[model], "OK" if ok else "MISMATCH"))
    for model in MODELS:
        io = integ["open_" + model]
        print("INTEG open %s n=%d uniq=%d keyseq=%s seedbad=%d" % (
            model, io["n_rows"], io["n_unique_key_rep"],
            io["keys_equal_tasks"], io["seed_delta_bad"]))
        for arm in ARMS:
            p = io["per_arm"][arm]
            print("  %s n=%d closedF=%d cap=%d t1nof=%d" % (
                arm, p["n"], p["think_closed_false"], p["capped"],
                p["turn1_no_final"]))
    def fmt(v):
        if v is None:
            return ""
        try:
            if isinstance(v, float) and math.isnan(v):
                return ""
        except Exception:
            pass
        return repr(float(v))
    out_csv = os.path.join(HERE, "estimates_B.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "estimand", "metric", "est", "lo",
                    "hi", "n"])
        for (m, e, mc, v, lo, hi, n) in est:
            w.writerow([m, e, mc, fmt(v), fmt(lo), fmt(hi), n])
    out_json = os.path.join(HERE, "integrity_B.json")
    with open(out_json, "w") as f:
        json.dump(integ, f, indent=2, sort_keys=True)
    print("wrote %s (%d rows) and %s regress_ok=%s" % (
        out_csv, len(est), out_json, ok_all))


if __name__ == "__main__":
    main()
