#!/usr/bin/env python3
"""S556 OPEN DERIVE implementation A.

Reuses analysis/reb_r1/derive_r1.py by importing its functions
(load_tasks, load_rows, grade_all, arm_y, t_interval, boot_art,
want_value, cls_value, derive_one). Adds only the pieces derive_r1
lacks: REMOVAL, CONTRAST_*, FIXED_* bookkeeping, turn-1 descriptives,
integrity. Spec: notes/S556_OPEN_DERIVE_BRIEF_2026-11-12.md.
"""
import csv
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "analysis", "reb_r1"))
import derive_r1 as D

sys.path.insert(0, os.path.join(REPO, "analysis", "arbn3", "deriv_A"))
import tx as TX

sys.path.insert(0, os.path.join(REPO, "analysis", "arbq2"))
import x3_normalize as X3M

ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")
RATIO_PAIRS = [("V0_AG", "V0", "AG"), ("D_AG", "D", "AG"),
               ("A0_AG", "A0", "AG"), ("P_D", "P", "D"),
               ("A1_A0", "A1", "A0"), ("ET_V0", "ET", "V0")]
CONTRAST_PAIRS = [("V0_AG", "V0", "AG"), ("D_AG", "D", "AG"),
                  ("ET_V0", "ET", "V0")]
MODELS = ("anchor", "20b", "120b")
FIN_GPT = "<|channel|>final<|message|>"


def build_Y(tasks, rows, is_gpt, H):
    per = D.grade_all(tasks, rows, is_gpt, H)
    arts = sorted(set(a for (a, _) in per))
    Y = {}
    for a in arts:
        for arm in ARMS:
            rs = per.get((a, arm), [])
            Y[(a, arm)] = {"C": D.arm_y(rs, "C"),
                           "R": D.arm_y(rs, "R")}
    return per, arts, Y


def removal_C(Y, arts):
    trips = []
    for a in arts:
        yv = Y.get((a, "V0"), {}).get("C")
        yd = Y.get((a, "D"), {}).get("C")
        ya = Y.get((a, "AG"), {}).get("C")
        if yv is not None and yd is not None and ya is not None:
            trips.append((yv, yd, ya))
    n = len(trips)
    if n == 0:
        nn = float("nan")
        return nn, nn, nn, 0
    mv = sum(v - g for (v, _, g) in trips) / n
    md = sum(d - g for (_, d, g) in trips) / n
    pt = 1.0 - md / mv if mv != 0 else float("nan")
    rng = random.Random(5199)
    stars = []
    for _ in range(2000):
        s = [trips[rng.randrange(n)] for _ in range(n)]
        a = sum(v - g for (v, _, g) in s) / n
        b = sum(d - g for (_, d, g) in s) / n
        stars.append(1.0 - b / a if a != 0 else float("nan"))
    stars = [x for x in stars if math.isfinite(x)]
    stars.sort()
    lo = stars[50] if len(stars) > 50 else float("nan")
    hi = stars[1949] if len(stars) > 1949 else float("nan")
    return pt, lo, hi, n


def contrast_C(Yo, Yf, arts, A, B):
    es = []
    for a in arts:
        yoa = Yo.get((a, A), {}).get("C")
        yob = Yo.get((a, B), {}).get("C")
        yfa = Yf.get((a, A), {}).get("C")
        yfb = Yf.get((a, B), {}).get("C")
        if yoa is not None and yob is not None:
            if yfa is not None and yfb is not None:
                es.append((yoa - yob) - (yfa - yfb))
    m, lo, hi, n = D.t_interval(es)
    f = (lambda x: math.exp(x) if x is not None
         and math.isfinite(x) else None)
    return f(m), f(lo), f(hi), n


def t1_final(text, is_gpt):
    if not isinstance(text, str):
        return ""
    if is_gpt:
        i = text.rfind(FIN_GPT)
        if i < 0:
            return ""
        f = text[i + len(FIN_GPT):]
        idx = [f.find(m) for m in ("<|return|>", "<|end|>")
               if f.find(m) >= 0]
        if idx:
            f = f[:min(idx)]
        return f
    i = text.rfind("</think>")
    if i < 0:
        return ""
    return text[i + len("</think>"):]


def t1_class(final, a1, a2):
    low = X3M.x3_normalize(final).lower()
    h1 = bool(a1) and str(a1).lower() in low
    h2 = bool(a2) and str(a2).lower() in low
    if h1 and h2:
        return "BOTH"
    if h1:
        return "A1"
    if h2:
        return "A2"
    return "NEITHER"


def load_open_rows(model):
    p = os.path.join(HERE, "open_rows_%s.jsonl" % model)
    rows = D.load_rows(p)
    if model == "anchor" and len(rows) != 2632:
        # Halves fallback: reps 0-3 plus 4-7 concatenated.
        alt = [os.path.join(HERE, "open_rows_anchor_h1.jsonl"),
               os.path.join(HERE, "open_rows_anchor_h2.jsonl")]
        if all(os.path.exists(q) for q in alt):
            m = {}
            for q in alt:
                m.update(D.load_rows(q))
            return m
    return rows


def raw_count(p):
    n = 0
    with open(p) as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


EXP_R = {"anchor": (16.39, 1.04, 0.17), "20b": (3.37, 1.42, 0.77),
         "120b": (2.68, 1.29, 0.69)}
EXP_ET = {"anchor": 85, "20b": 89, "120b": 92}


def main():
    TX.assert_imports(REPO)
    H = TX.load_helpers()
    tasks = D.load_tasks(os.path.join(HERE, "open_tasks.jsonl"))
    out_rows = []
    integrity = {}
    reg = {}
    for model in MODELS:
        is_gpt = model in ("20b", "120b")
        o_rows = load_open_rows(model)
        f_tasks = D.load_tasks(os.path.join(HERE, "fixed_tasks_%s.jsonl"
                                            % model))
        f_rows = D.load_rows(os.path.join(HERE, "fixed_rows_%s.jsonl"
                                          % model))
        o = D.derive_one(tasks, o_rows, is_gpt, H, "ST")
        f = D.derive_one(f_tasks, f_rows, is_gpt, H, "ST")
        _, o_arts, Yo = build_Y(tasks, o_rows, is_gpt, H)
        _, f_arts, Yf = build_Y(f_tasks, f_rows, is_gpt, H)
        arts = sorted(set(o_arts) & set(f_arts))
        # Open ratios C,R.
        for code, A, B in RATIO_PAIRS:
            dk = ("premium_%s" % code if code == "V0_AG" else code)
            for metric in ("C", "R"):
                e = o["ratios"]["%s_%s" % (dk, metric)]
                out_rows.append((model, code, metric, e["ratio"],
                                 e["lo"], e["hi"], e["n"]))
        # REMOVAL open + fixed.
        for tag, YY, AA in (("", Yo, o_arts), ("FIXED_", Yf, f_arts)):
            pt, lo, hi, n = removal_C(YY, AA)
            m = "C" if "REMOVAL" else "C"
            out_rows.append((model, "%sREMOVAL" % tag, m, pt, lo,
                             hi, n))
        # Shares open.
        for code in ("ET_CONFLICT", "F_D", "F_A0", "F_A1"):
            e = o["shares"][code]
            n = e.get("n", e.get("n_articles"))
            out_rows.append((model, code, "ans", e["est"],
                             e.get("lo"), e.get("hi"), n))
        # CONTRAST open vs fixed, metric C.
        for code, A, B in CONTRAST_PAIRS:
            est, lo, hi, n = contrast_C(Yo, Yf, arts, A, B)
            out_rows.append((model, "CONTRAST_%s" % code, "C",
                             est, lo, hi, n))
        # FIXED ratios C + FIXED ET_CONFLICT.
        for code, A, B in RATIO_PAIRS:
            dk = ("premium_%s" % code if code == "V0_AG" else code)
            e = f["ratios"]["%s_C" % dk]
            out_rows.append((model, "FIXED_%s" % code, "C",
                             e["ratio"], e["lo"], e["hi"],
                             e["n"]))
        e = f["shares"]["ET_CONFLICT"]
        out_rows.append((model, "FIXED_ET_CONFLICT", "ans",
                         e["est"], e.get("lo"), e.get("hi"),
                         e.get("n_articles")))
        # Regression check to printed precision.
        got = tuple(round(f["ratios"][k]["ratio"], 2) for k in
                    ("premium_V0_AG_C", "D_AG_C", "ET_V0_C"))
        want = EXP_R[model]
        mism = [RATIO_PAIRS[i][0] for i in range(3)
                if got[i] != want[i]]
        etg = round(100.0 * f["shares"]["ET_CONFLICT"]["est"])
        etm = [] if etg == EXP_ET[model] else ["ET_CONFLICT"]
        print("%s FIXED ratios got=%s want=%s mismatch=%s" %
              (model, got, want, mism))
        print("%s FIXED ET_CONFLICT got=%s want=%s mismatch=%s" %
              (model, etg, EXP_ET[model], etm))
        reg[model] = {"got": list(got), "want": list(want),
                      "mismatch": mism, "et_got": etg,
                      "et_want": EXP_ET[model],
                      "et_mismatch": etm}
        # Turn-1 descriptives + integrity, open rows only.
        by_arm = {}
        for (k, rep), r in o_rows.items():
            m = r.get("meta", {})
            by_arm.setdefault(m.get("arm", r.get("arm")), []).append(r)
        integ = {"n_rows": raw_count(os.path.join(HERE,
                     "open_rows_%s.jsonl" % model)),
                 "n_loaded": len(o_rows),
                 "unique_ok": raw_count(os.path.join(HERE,
                     "open_rows_%s.jsonl" % model)) == len(o_rows),
                 "keys_equal": sorted(set(k for (k, _) in o_rows))
                     == sorted(tasks.keys()),
                 "seed_bad": 0, "arms": {}}
        for arm in ARMS:
            rs = by_arm.get(arm, [])
            tc = [r.get("turn1_completion_tokens") for r in rs
                  if isinstance(r.get("turn1_completion_tokens"),
                                int)]
            mean = sum(tc) / len(tc) if tc else None
            med = statistics.median(tc) if tc else None
            nf = sum(1 for r in rs if r.get("turn1_no_final")
                     is True)
            cap1 = sum(1 for r in rs
                       if r.get("turn1_finish_reason") == "length")
            n = len(rs)
            out_rows.append((model, "T1_MEAN_%s" % arm, "t1",
                             mean, None, None, n))
            out_rows.append((model, "T1_MEDIAN_%s" % arm, "t1",
                             med, None, None, n))
            out_rows.append((model, "T1_NOFINAL_%s" % arm, "t1",
                             float(nf), None, None, n))
            out_rows.append((model, "T1_CAP_%s" % arm, "t1",
                             float(cap1), None, None, n))
            cnt = {"A1": 0, "A2": 0, "BOTH": 0, "NEITHER": 0}
            for r in rs:
                m = r.get("meta", {})
                a1 = m.get("a1", "")
                a2 = m.get("a2", "")
                c = t1_class(t1_final(r.get("turn1_text"),
                                      is_gpt), a1, a2)
                cnt[c] += 1
            for k in ("A1", "A2", "BOTH", "NEITHER"):
                sh = (cnt[k] / n) if n else None
                out_rows.append((model, "T1_STATES_%s_%s" % (k, arm),
                                 "t1", sh, None, None, n))
            tcf = sum(1 for r in rs if r.get("think_closed")
                      is False)
            C2 = []
            for r in rs:
                try:
                    C2.append(max(1, int(r.get("completion_tokens"))))
                except Exception:
                    C2.append(None)
            cap = sum(1 for r, c in zip(rs, C2)
                      if r.get("finish_reason") == "length"
                      or (c is not None and c >= 126976))
            integ["arms"][arm] = {"n": n, "think_false": tcf,
                                  "capped": cap,
                                  "t1_nofinal": nf,
                                  "t1_cap": cap1}
            integ["seed_bad"] += sum(1 for r in rs
                if r.get("seed1") is None or r.get("seed2") is None
                or int(r["seed2"]) - int(r["seed1"]) != 4000003)
        integrity[model] = integ
    with open(os.path.join(HERE, "estimates_A.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "estimand", "metric", "est", "lo",
                    "hi", "n"])
        for r in out_rows:
            w.writerow(["" if v is None else v for v in r])
    with open(os.path.join(HERE, "integrity_A.json"), "w") as fh:
        json.dump({"integrity": integrity, "regression": reg},
                  fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("wrote estimates_A.csv (%d) + integrity_A.json" %
          len(out_rows))


if __name__ == "__main__":
    main()

