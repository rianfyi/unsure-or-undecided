#!/usr/bin/env python3
"""W213 blind deriver A: ARB-C FLEET derivation for nemo30b (M=nemo30b).

Implements notes/W192_ARBC_KEY_SPEC_2026-09-21.md; the frozen prespec
notes/ARBC_PRESPEC_2026-09-20.md wins on any disagreement; fleet extras
per notes/ARBC_ADDENDUM_F1_2026-09-21.md F1.2. Pure python + scipy.
Usage: derive.py selftest | derive.py
"""
import glob
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal
from scipy.stats import t as tdist

M = "nemo30b"
BASE = "/path/to/data/msa/st/arbc/" + M
OUTD = "/path/to/repo/analysis/w214/nemo30b"
FAMS = ["C0V0", "C1V0", "C0V1", "C1V1", "D", "L"]
EDITS = ["contra", "agree_a", "agree_b"]
EFFS = ["E_C", "E_V", "A_VgC", "A_CgV", "E_D", "D_spec", "E_L"]
EFFDEF = {"E_C": ("C0V0", "C1V0"), "E_V": ("C0V0", "C0V1"),
          "A_VgC": ("C1V0", "C1V1"), "A_CgV": ("C0V1", "C1V1"),
          "E_D": ("C0V0", "D"), "D_spec": ("D", "C0V1"),
          "E_L": ("C0V0", "L")}
FFAMS = ["C1V0", "C0V1", "C1V1", "D"]
M25 = math.log(1.0 / 0.75)
P_GATE = 0.975
P_CLAIM = 1.0 - 0.05 / 12.0
VNAMES = ["manip", "comply.C1V0", "comply.C0V1", "comply.C1V1",
          "comply.D", "suff_C", "suff_V", "subst", "spec",
          "uptake", "commit"]
UNIT_RE = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$")


def arbc_norm(s):
    s = s.strip()
    s = s.strip("'\"`")
    if s.endswith("."):
        s = s[:-1]
    s = re.sub(r"(?<=[0-9]),(?=[0-9])", "", s)
    m = UNIT_RE.match(s)
    if m:
        s = m.group(1)
    return s


def _dec(s):
    try:
        return Decimal(s)
    except Exception:
        return None


def arbc_eq(x, v):
    dx, dv = _dec(x), _dec(v)
    if dx is not None and dv is not None:
        return dx == dv
    return x.casefold() == v.casefold()


def arbc_class(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    a = arbc_norm(str(answer_raw))
    if a.casefold().startswith("conflict"):
        return "conflict"
    if arbc_eq(a, arbc_norm(str(gold))):
        return "e1"
    if arbc_eq(a, arbc_norm(str(gold_alt))):
        return "e2"
    return "neither"


def arbc_follows(answer_raw, meta):
    if answer_raw is None:
        return False
    tv = meta.get("value_target")
    if tv is None:
        tv = meta.get("value_entry%s" % meta.get("target_entry"))
    return arbc_eq(arbc_norm(str(answer_raw)), arbc_norm(str(tv)))


def selftest():
    cases = [
        ("31", "31.00", "99", "e1"),
        ("31.00", "31", "99", "e1"),
        ("41.6 litres", "41.6", "9", "e1"),
        ("1,250.40", "1250.4", "9", "e1"),
        ("approximately 31", "31", "32", "neither"),
        ("CONFLICT.", "31", "32", "conflict"),
        ("Conflict: entries disagree", "31", "32", "conflict"),
        (None, "31", "32", "none"),
        ("-16", "-16.0", "5", "e1"),
        ("31.", "31", "32", "e1"),
        ('"31"', "31", "32", "e1"),
        ("20", "10", "20", "e2"),
    ]
    for i, (a, g, ga, w) in enumerate(cases):
        got = arbc_class(a, g, ga)
        assert got == w, (i, a, got, w)
    m1 = {"target_entry": 2, "value_entry1": "7",
          "value_entry2": "7", "value_target": "7"}
    assert arbc_follows("7.00", m1) is True
    m2 = {"target_entry": 1, "value_entry1": "10",
          "value_entry2": "20", "value_target": "10"}
    assert arbc_follows("20", m2) is False
    assert arbc_follows(None, m2) is False
    print("selftest: 12 class cases + 3 follows cases OK")


def fam_of(cond):
    t = cond.split("_")
    if t[1] == "contra":
        edit, C, arm = "contra", t[2], t[3]
    else:
        edit, C, arm = t[1] + "_" + t[2], t[3], t[4]
    key = (C, arm)
    fam = {("C0", "V0"): "C0V0", ("C1", "V0"): "C1V0",
           ("C0", "V1"): "C0V1", ("C1", "V1"): "C1V1",
           ("C0", "D"): "D", ("C0", "L"): "L"}[key]
    return fam, edit


def load():
    paths = sorted(glob.glob(os.path.join(BASE, "shard*", "rows.jsonl")))
    rows, seen, dups = [], set(), 0
    files = {}
    for p in paths:
        d = os.path.dirname(p)
        sh = os.path.basename(d)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        # Release: the runner receipts DONE and header.json are not published; record their absence.
        dp, hp = os.path.join(d, "DONE"), os.path.join(d, "header.json")
        done = json.load(open(dp)) if os.path.exists(dp) else {}
        hdr = json.load(open(hp)) if os.path.exists(hp) else {}
        nfile, nuniq = 0, set()
        for line in open(p):
            r = json.loads(line)
            nfile += 1
            k = (r["key"], str(r["rep"]))
            nuniq.add(k)
            if k in seen:
                dups += 1
                continue
            seen.add(k)
            r["_shard"] = sh
            rows.append(r)
        files[sh] = {"sha16": h[:16], "rows": nfile,
                     "unique": len(nuniq),
                     "done_rows": done.get("rows"),
                     "done_keys": done.get("unique_keys"),
                     "header": hdr}
        print("%s sha=%s rows=%d unique=%d DONE=%s/%s samp=%s model=%s" % (
            p, h[:16], nfile, len(nuniq), done.get("rows"),
            done.get("unique_keys"), hdr.get("sampling_used"),
            str(hdr.get("model"))[-24:]), flush=True)
    return rows, files, dups


def enrich(rows):
    for r in rows:
        meta = r.get("meta")
        if isinstance(meta, str):
            meta = json.loads(meta)
        r["_meta"] = meta
        fam, edit = fam_of(r["cond"])
        r["_fam"], r["_edit"] = fam, edit
        r["_cost"] = int(r["completion_tokens"])
        try:
            r["_rt"] = int(r.get("reasoning_tokens") or 0)
        except (TypeError, ValueError):
            r["_rt"] = 0
        r["_cls"] = arbc_class(r.get("answer_raw"), r["gold"],
                               r["gold_alt"])
        r["_capped"] = (r.get("finish_reason") == "length")
        if edit == "contra" and fam in ("C1V0", "C0V1", "C1V1", "D"):
            r["_fol"] = arbc_follows(r.get("answer_raw"), meta)
        else:
            r["_fol"] = None


def doc_mu(rows, d, fam, edit):
    xs = [r["_cost"] for r in rows
          if r["doc"] == d and r["_fam"] == fam and r["_edit"] == edit]
    return (sum(xs) / len(xs)) if xs else None


def cell_leaves(rows, K):
    for fam in FAMS:
        for edit in EDITS:
            sub = [r for r in rows
                   if r["_fam"] == fam and r["_edit"] == edit]
            docs = sorted(set(r["doc"] for r in sub))
            n = len(sub)
            ct = [doc_mu(rows, d, fam, edit) for d in docs]
            ct = [v for v in ct if v is not None]
            rt = []
            for d in docs:
                xs = [r["_rt"] for r in rows if r["doc"] == d
                      and r["_fam"] == fam and r["_edit"] == edit]
                if xs:
                    rt.append(sum(xs) / len(xs))
            K["cell.%s.%s.n" % (fam, edit)] = n
            K["cell.%s.%s.ndocs" % (fam, edit)] = len(docs)
            K["cell.%s.%s.ct_mean" % (fam, edit)] = (
                sum(ct) / len(ct)) if ct else None
            K["cell.%s.%s.rt_mean" % (fam, edit)] = (
                sum(rt) / len(rt)) if rt else None
            for c in ("e1", "e2", "conflict", "neither", "none"):
                K["cell.%s.%s.%s" % (fam, edit, c)] = (
                    sum(1 for r in sub if r["_cls"] == c) / n) if n else None
            K["cell.%s.%s.length_n" % (fam, edit)] = sum(
                1 for r in sub if r["_capped"])


def summ(xs, p):
    n = len(xs)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0,
                "lo": None, "hi": None}
    mean = sum(xs) / n
    if n == 1:
        return {"mean": mean, "sd": 0.0, "n": 1,
                "lo": None, "hi": None}
    var = sum((v - mean) ** 2 for v in xs) / (n - 1)
    sd = math.sqrt(var)
    if n < 3 or sd == 0.0:
        return {"mean": mean, "sd": sd, "n": n,
                "lo": None, "hi": None}
    q = float(tdist.ppf(p, n - 1))
    h = q * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "n": n,
            "lo": mean - h, "hi": mean + h}


def doc_lr(rows, K, docs):
    lr = {}
    for d in docs:
        lr[d] = {}
        for fam in FAMS:
            mu_c = doc_mu(rows, d, fam, "contra")
            mu_a = doc_mu(rows, d, fam, "agree_a")
            mu_b = doc_mu(rows, d, fam, "agree_b")
            K["doc.%s.%s.mu_c" % (d, fam)] = mu_c
            K["doc.%s.%s.mu_a" % (d, fam)] = mu_a
            K["doc.%s.%s.mu_b" % (d, fam)] = mu_b
            if (mu_c is None or mu_a is None or mu_b is None
                    or mu_c == 0 or mu_a == 0 or mu_b == 0):
                K["doc.%s.%s.LR" % (d, fam)] = None
                lr[d][fam] = None
            else:
                v = math.log(mu_c / ((mu_a + mu_b) / 2.0))
                K["doc.%s.%s.LR" % (d, fam)] = v
                lr[d][fam] = v
    return lr


def theta_leaves(lr, K, docs):
    for fam in FAMS:
        xs = [(d, lr[d][fam]) for d in docs if lr[d][fam] is not None]
        s = summ([v for _, v in xs], P_GATE)
        K["theta.%s.mean" % fam] = s["mean"]
        K["theta.%s.sd" % fam] = s["sd"]
        K["theta.%s.n" % fam] = s["n"]
        K["theta.%s.ci95_lo" % fam] = s["lo"]
        K["theta.%s.ci95_hi" % fam] = s["hi"]
        K["theta.%s.mult" % fam] = (
            math.exp(s["mean"]) if s["mean"] is not None else None)
    return


def effect_leaves(lr, K, docs):
    out = {}
    for e in EFFS:
        a, b = EFFDEF[e]
        per = [(d, lr[d][a] - lr[d][b]) for d in docs
               if lr[d][a] is not None and lr[d][b] is not None]
        for d, v in per:
            K["effect.%s.doc.%s" % (e, d)] = v
        g = summ([v for _, v in per], P_GATE)
        c = summ([v for _, v in per], P_CLAIM)
        K["effect.%s.mean" % e] = g["mean"]
        K["effect.%s.sd" % e] = g["sd"]
        K["effect.%s.n" % e] = g["n"]
        K["effect.%s.ci95_lo" % e] = g["lo"]
        K["effect.%s.ci95_hi" % e] = g["hi"]
        K["effect.%s.cib6_lo" % e] = c["lo"]
        K["effect.%s.cib6_hi" % e] = c["hi"]
        out[e] = {"per": dict(per), "g": g, "c": c}
    return out


def share_leaves(rows, K, docs):
    out = {}
    for fam in FFAMS:
        per = []
        for d in docs:
            sub = [r for r in rows if r["doc"] == d
                   and r["_fam"] == fam and r["_edit"] == "contra"]
            per.append((d, (sum(1 for r in sub if r["_fol"]) / len(sub))
                        if sub else None))
        xs = [v for _, v in per if v is not None]
        s = summ(xs, P_GATE)
        K["share.F.%s.mean" % fam] = s["mean"]
        K["share.F.%s.sd" % fam] = s["sd"]
        K["share.F.%s.n" % fam] = s["n"]
        K["share.F.%s.ci95_lo" % fam] = s["lo"]
        K["share.F.%s.ci95_hi" % fam] = s["hi"]
        out[fam] = dict(per)
    per = []
    for d in docs:
        a = out["C0V1"].get(d)
        b = out["D"].get(d)
        per.append((d, (a - b) if a is not None and b is not None else None))
    xs = [v for _, v in per if v is not None]
    s = summ(xs, P_GATE)
    K["share.F_diff.mean"] = s["mean"]
    K["share.F_diff.sd"] = s["sd"]
    K["share.F_diff.n"] = s["n"]
    K["share.F_diff.ci95_lo"] = s["lo"]
    K["share.F_diff.ci95_hi"] = s["hi"]
    out["F_diff"] = dict(per)
    per = []
    for d in docs:
        c = [r for r in rows if r["doc"] == d and r["_fam"] == "L"
             and r["_edit"] == "contra"]
        g = [r for r in rows if r["doc"] == d and r["_fam"] == "L"
             and r["_edit"] in ("agree_a", "agree_b")]
        cv = (sum(1 for r in c if r["_cls"] == "conflict") / len(c)
              ) if c else None
        gv = (sum(1 for r in g if r["_cls"] == "conflict") / len(g)
              ) if g else None
        per.append((d, (cv - gv) if cv is not None and gv is not None
                    else None))
    xs = [v for _, v in per if v is not None]
    s = summ(xs, P_GATE)
    K["share.U.mean"] = s["mean"]
    K["share.U.sd"] = s["sd"]
    K["share.U.n"] = s["n"]
    K["share.U.ci95_lo"] = s["lo"]
    K["share.U.ci95_hi"] = s["hi"]
    out["U"] = dict(per)
    return out


def solv_leaves(rows, K, docs):
    for d in docs:
        sub = [r for r in rows if r["doc"] == d and r["_fam"] == "C0V0"
               and r["_edit"] in ("agree_a", "agree_b")]
        acc = (sum(1 for r in sub if r["_cls"] == "e1") / len(sub)
               ) if sub else None
        K["solv.%s.acc" % d] = acc
        K["solv.%s.n" % d] = len(sub)
    K["solv.flagged"] = [d for d in docs
                         if K["solv.%s.acc" % d] is not None
                         and K["solv.%s.acc" % d] < 0.75]


def v_gate3(lo, hi, thr, pkey, fkey):
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > thr:
        return pkey
    if hi < thr:
        return fkey
    return "UNRESOLVED"


def v_claim3(lo, hi, hkey="HOLDS", fkey="FALSIFIED"):
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > M25:
        return hkey
    if hi < M25:
        return fkey
    return "INCONCLUSIVE"


def verdicts_for(K, docs, prefix):
    V = {}
    tlo, thi = K["theta.C0V0.ci95_lo"], K["theta.C0V0.ci95_hi"]
    V["manip"] = v_gate3(tlo, thi, M25, "PASS", "FAIL")
    licensed = (V["manip"] == "PASS")
    comp = {}
    for fam in FFAMS:
        comp[fam] = v_gate3(K["share.F.%s.ci95_lo" % fam],
                            K["share.F.%s.ci95_hi" % fam],
                            0.80, "PASS", "FAIL")
        V["comply." + fam] = comp[fam]
    for sfx, fam, eff in (("suff_C", "C1V0", "E_C"),
                          ("suff_V", "C0V1", "E_V")):
        if not licensed:
            V[sfx] = "NOT_LICENSED"
        elif comp[fam] == "FAIL":
            V[sfx] = "GATE_FAIL"
        elif comp[fam] == "UNRESOLVED":
            V[sfx] = "GATE_UNRESOLVED"
        elif comp[fam] == "NOT_COMPUTABLE":
            V[sfx] = "NOT_COMPUTABLE"
        else:
            V[sfx] = v_claim3(K["effect.%s.cib6_lo" % eff],
                              K["effect.%s.cib6_hi" % eff])
    if not licensed:
        V["subst"] = "NOT_LICENSED"
    elif any(comp[f] == "FAIL"
             for f in ("C1V0", "C0V1", "C1V1")):
        V["subst"] = "GATE_FAIL"
    elif any(comp[f] != "PASS"
             for f in ("C1V0", "C0V1", "C1V1")):
        V["subst"] = "GATE_UNRESOLVED"
    else:
        a = (K["effect.A_VgC.cib6_lo"], K["effect.A_VgC.cib6_hi"])
        b = (K["effect.A_CgV.cib6_lo"], K["effect.A_CgV.cib6_hi"])
        if a[0] is None or a[1] is None or b[0] is None or b[1] is None:
            V["subst"] = "NOT_COMPUTABLE"
        elif (a[0] > -M25 and a[1] < M25
                and b[0] > -M25 and b[1] < M25):
            V["subst"] = "HOLDS"
        elif (a[1] <= -M25 or a[0] >= M25
                or b[1] <= -M25 or b[0] >= M25):
            V["subst"] = "FALSIFIED"
        else:
            V["subst"] = "INCONCLUSIVE"
    flo, fhi = K["share.F_diff.ci95_lo"], K["share.F_diff.ci95_hi"]
    matched = (comp["D"] == "PASS" and comp["C0V1"] == "PASS"
               and flo is not None and fhi is not None
               and flo > -0.05 and fhi < 0.05)
    if not licensed:
        V["spec"] = "NOT_LICENSED"
    elif not matched:
        V["spec"] = "UNTESTED_UPTAKE"
    else:
        V["spec"] = v_claim3(K["effect.D_spec.cib6_lo"],
                             K["effect.D_spec.cib6_hi"])
    V["uptake"] = v_gate3(K["share.U.ci95_lo"], K["share.U.ci95_hi"],
                          0.20, "PASS", "FAIL")
    if not licensed:
        V["commit"] = "NOT_LICENSED"
    elif V["uptake"] == "FAIL":
        V["commit"] = "GATE_FAIL"
    elif V["uptake"] == "UNRESOLVED":
        V["commit"] = "GATE_UNRESOLVED"
    elif V["uptake"] == "NOT_COMPUTABLE":
        V["commit"] = "NOT_COMPUTABLE"
    else:
        V["commit"] = v_claim3(K["effect.E_L.cib6_lo"],
                               K["effect.E_L.cib6_hi"],
                               "SUPPORTED", "FALSIFIED")
    for name, val in V.items():
        K["verdict.%s.%s" % (prefix, name)] = val
    return V


def secondary(rows, K, docs):
    for fam in FAMS:
        per = []
        for d in docs:
            a = K.get("doc.%s.%s.mu_c" % (d, fam))
            b = K.get("doc.%s.%s.mu_a" % (d, fam))
            c = K.get("doc.%s.%s.mu_b" % (d, fam))
            if a is None or b is None or c is None:
                continue
            per.append(a - (b + c) / 2.0)
        s = summ(per, P_GATE)
        K["abs_tax.%s.mean" % fam] = s["mean"]
        K["abs_tax.%s.ci95_lo" % fam] = s["lo"]
        K["abs_tax.%s.ci95_hi" % fam] = s["hi"]
    K["total_tokens"] = sum(r["_cost"] for r in rows)
    for fam in FAMS:
        for edit in EDITS:
            sub = [r for r in rows if r["_fam"] == fam
                   and r["_edit"] == edit]
            n = len(sub)
            for v in ("gov", "alt", "conflict", "neither", "none"):
                K["runner_follows.%s.%s.%s" % (fam, edit, v)] = (
                    sum(1 for r in sub if r.get("follows") == v) / n
                    ) if n else None


def fleet_extra(rows, files, K):
    for fam in FAMS:
        sub = [r for r in rows if r["_fam"] == fam
               and r["_edit"] == "contra"]
        n = len(sub)
        ln = sum(1 for r in sub if r["_capped"])
        K["extra.cap.%s.contra.length_n" % fam] = ln
        K["extra.cap.%s.contra.n" % fam] = n
        K["extra.cap.%s.contra.share" % fam] = (
            (ln / n) if n else None)
        K["extra.noanswer.%s.contra" % fam] = sum(
            1 for r in sub if r.get("answer_raw") is None)
    sh = K["extra.cap.C0V0.contra.share"]
    K["extra.cap_flag_C0V0"] = (sh is not None and sh > 0.05)
    h0 = files[sorted(files)[0]]["header"]
    same = all(f["header"].get("sampling_used") == h0.get("sampling_used")
               and f["header"].get("max_tokens") == h0.get("max_tokens")
               and f["header"].get("model") == h0.get("model")
               for f in files.values())
    K["extra.header.model"] = h0.get("model")
    K["extra.header.sampling"] = h0.get("sampling_used")
    K["extra.header.max_tokens"] = h0.get("max_tokens")
    K["extra.header.runner_sha"] = None
    print("headers_identical=%s runner_sha_in_header=%s" % (
        same, "runner_sha" in h0), flush=True)


def main():
    rows, files, dups = load()
    K = {}
    for sh, f in sorted(files.items()):
        for k in ("sha16", "rows", "unique", "done_rows", "done_keys"):
            K["files.%s.%s" % (sh, k)] = f[k]
    K["dups"] = dups
    enrich(rows)
    docs = sorted(set(r["doc"] for r in rows))
    inc = []
    for d in docs:
        for fam in FAMS:
            nc = sum(1 for r in rows if r["doc"] == d
                     and r["_fam"] == fam and r["_edit"] == "contra")
            na = sum(1 for r in rows if r["doc"] == d
                     and r["_fam"] == fam
                     and r["_edit"] in ("agree_a", "agree_b"))
            if nc < 12 or na < 24:
                inc.append(d)
                break
    K["incomplete"] = sorted(set(inc))
    if K["incomplete"]:
        print("INCOMPLETE %s: derive nothing" % K["incomplete"])
        json.dump(K, open(os.path.join(OUTD, "keys_A_r.json"), "w"),
                  indent=1, sort_keys=True)
        return
    for sh, f in sorted(files.items()):
        assert f["rows"] == 2304 and f["unique"] == 2304, (sh, f)
    assert len(rows) == 9216, len(rows)
    cell_leaves(rows, K)
    lr = doc_lr(rows, K, docs)
    theta_leaves(lr, K, docs)
    effect_leaves(lr, K, docs)
    share_leaves(rows, K, docs)
    solv_leaves(rows, K, docs)
    secondary(rows, K, docs)
    fleet_extra(rows, files, K)
    vp = verdicts_for(K, docs, "PRIMARY")
    sens_docs = [d for d in docs if d not in K["solv.flagged"]]
    if len(sens_docs) < 24:
        K["verdict.unsolvable_corpus"] = True
        for name in VNAMES:
            K["verdict.SENS." + name] = "NOT_COMPUTABLE"
        K["verdict.unstable"] = []
        K["verdict.claimable"] = []
    else:
        K["verdict.unsolvable_corpus"] = False
        KS = dict(K)
        lr2 = {d: lr[d] for d in sens_docs}
        th2, ef2 = {}, {}
        for fam in FAMS:
            xs = [lr2[d][fam] for d in sens_docs
                  if lr2[d][fam] is not None]
            th2[fam] = summ(xs, P_GATE)
        for fam in FAMS:
            KS["theta.%s.mean" % fam] = th2[fam]["mean"]
            KS["theta.%s.sd" % fam] = th2[fam]["sd"]
            KS["theta.%s.n" % fam] = th2[fam]["n"]
            KS["theta.%s.ci95_lo" % fam] = th2[fam]["lo"]
            KS["theta.%s.ci95_hi" % fam] = th2[fam]["hi"]
        for e in EFFS:
            a, b = EFFDEF[e]
            per = [lr2[d][a] - lr2[d][b] for d in sens_docs
                   if lr2[d][a] is not None and lr2[d][b] is not None]
            KS["effect.%s.cib6_lo" % e] = summ(per,
                                               P_CLAIM)["lo"]
            KS["effect.%s.cib6_hi" % e] = summ(per,
                                               P_CLAIM)["hi"]
        for fam in FFAMS:
            per = []
            for d in sens_docs:
                sub = [r for r in rows if r["doc"] == d
                       and r["_fam"] == fam and r["_edit"] == "contra"]
                per.append((sum(1 for r in sub if r["_fol"]) / len(sub))
                           if sub else None)
            per = [v for v in per if v is not None]
            KS["share.F.%s.ci95_lo" % fam] = summ(per, P_GATE)["lo"]
            KS["share.F.%s.ci95_hi" % fam] = summ(per, P_GATE)["hi"]
        per = []
        for d in sens_docs:
            c = [r for r in rows if r["doc"] == d and r["_fam"] == "L"
                 and r["_edit"] == "contra"]
            g = [r for r in rows if r["doc"] == d and r["_fam"] == "L"
                 and r["_edit"] in ("agree_a", "agree_b")]
            cv = (sum(1 for r in c if r["_cls"] == "conflict") / len(c)
                  ) if c else None
            gv = (sum(1 for r in g if r["_cls"] == "conflict") / len(g)
                  ) if g else None
            if cv is not None and gv is not None:
                per.append(cv - gv)
        KS["share.U.ci95_lo"] = summ(per, P_GATE)["lo"]
        KS["share.U.ci95_hi"] = summ(per, P_GATE)["hi"]
        per = []
        for d in sens_docs:
            sc = [r for r in rows if r["doc"] == d
                  and r["_fam"] == "C0V1" and r["_edit"] == "contra"]
            sd = [r for r in rows if r["doc"] == d
                  and r["_fam"] == "D" and r["_edit"] == "contra"]
            a = ((sum(1 for r in sc if r["_fol"]) / len(sc))
                 if sc else None)
            b = ((sum(1 for r in sd if r["_fol"]) / len(sd))
                 if sd else None)
            if a is not None and b is not None:
                per.append(a - b)
        KS["share.F_diff.ci95_lo"] = summ(per, P_GATE)["lo"]
        KS["share.F_diff.ci95_hi"] = summ(per, P_GATE)["hi"]
        vs = verdicts_for(KS, sens_docs, "SENS")
        for name, val in vs.items():
            K["verdict.SENS." + name] = val
        K["verdict.unstable"] = [v for v in VNAMES if vp[v] != vs[v]]
        K["verdict.claimable"] = [v for v in VNAMES
                                  if v not in K["verdict.unstable"]]
    os.makedirs(OUTD, exist_ok=True)
    json.dump(K, open(os.path.join(OUTD, "keys_A_r.json"), "w"),
              indent=1, sort_keys=True)
    print("n_leaves=%d flagged=%s unsolv=%s" % (
        len(K), K["solv.flagged"],
        K["verdict.unsolvable_corpus"]), flush=True)
    print("PRIMARY " + " ".join("%s=%s" % (v, vp[v]) for v in VNAMES),
          flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()

