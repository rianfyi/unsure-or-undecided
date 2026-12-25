#!/usr/bin/env python3
"""W192 blind deriver A, ARB-C anchor M=qwen. Own code from key spec + frozen prespec."""
import json, math, re, hashlib, glob, collections, os
from decimal import Decimal, InvalidOperation
from scipy.stats import t as tdist

BASE = "/path/to/data/msa/st/arbc/qwen"
NAT = "/path/to/data/msa/natdocs_arbc"
SHARDS = ["shard1", "shard2", "shard3", "shard4"]
FAMS = ["C0V0", "C1V0", "C0V1", "C1V1", "D", "L"]
EDITS = ["contra", "agree_a", "agree_b"]
F_FAMS = ["C1V0", "C0V1", "C1V1", "D"]
M25 = math.log(1.0 / 0.75)
Q_GATE = 0.975
Q_CLAIM = 1.0 - 0.05 / 12.0

def fam_of(c, arm):
    return {("C0", "V0"): "C0V0", ("C1", "V0"): "C1V0", ("C0", "V1"): "C0V1",
            ("C1", "V1"): "C1V1", ("C0", "D"): "D", ("C0", "L"): "L"}[(c, arm)]

_UNIT = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$")
_COMMA = re.compile(r"(?<=\d),(?=\d)")

def arbc_norm(s):
    s = s.strip().strip("\"'`").strip()
    if s.endswith("."):
        s = s[:-1]
    s = _COMMA.sub("", s)
    m = _UNIT.match(s)
    if m:
        s = m.group(1)
    return s

def _dec(s):
    try:
        return Decimal(s)
    except (InvalidOperation, ValueError, AttributeError, TypeError):
        return None

def eq(a, b):
    da, db = _dec(a), _dec(b)
    if da is not None and db is not None:
        return da == db
    return str(a).casefold() == str(b).casefold()

def classify(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    a = arbc_norm(str(answer_raw))
    if a.casefold().startswith("conflict"):
        return "conflict"
    if eq(a, gold):
        return "e1"
    if eq(a, gold_alt):
        return "e2"
    return "neither"

def follows_target(answer_raw, meta):
    k = meta.get("target_entry")
    if k is None:
        return None
    if answer_raw is None:
        return False
    ev = meta.get("value_entry%s" % k)
    tval = ev if ev is not None else meta.get("value_target")
    if tval is None:
        return None
    return bool(eq(arbc_norm(str(answer_raw)), tval))

def selftest():
    cases = [
        ("31", "31.00", "32", "e1"),
        ("31.00", "31", "32", "e1"),
        ("41.6 litres", "41.6", "41.7", "e1"),
        ("1,250.40", "1250.40", "1250.41", "e1"),
        ("approximately 31", "31", "32", "neither"),
        ("CONFLICT.", "31", "32", "conflict"),
        ("  conflict: entries disagree", "31", "32", "conflict"),
        ("-16", "-16", "-15", "e1"),
        ("7", "7", "7", "e1"),
        (None, "31", "32", "none"),
        ("'42.'", "42", "43", "e1"),
        ("20", "10", "20", "e2"),
    ]
    for i, (a, g, ga, exp) in enumerate(cases):
        got = classify(a, g, ga)
        assert got == exp, (i, a, got, exp)
    assert follows_target("7", {"target_entry": 2, "value_entry2": "7"}) is True
    assert follows_target("20", {"target_entry": 1, "value_entry1": "10"}) is False
    assert follows_target("10", {"target_entry": 1, "value_entry1": "10"}) is True
    assert follows_target("x", {"target_entry": None}) is None
    print("selftest 12/12 PASS")

def load():
    rows, seen, dups, files = [], set(), 0, {}
    for sh in SHARDS:
        p = "%s/%s/rows.jsonl" % (BASE, sh)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        # Release: the runner receipts header.json and DONE are not published; record their absence.
        hp, dp = "%s/%s/header.json" % (BASE, sh), "%s/%s/DONE" % (BASE, sh)
        hdr = json.load(open(hp)) if os.path.exists(hp) else {}
        done = json.load(open(dp)) if os.path.exists(dp) else {"rows": None}
        n, u = 0, set()
        for line in open(p):
            r = json.loads(line)
            n += 1
            k = (r["key"], r["rep"])
            u.add(k)
            if k in seen:
                dups += 1
                continue
            seen.add(k)
            rows.append(r)
        files[sh] = {"sha16": h[:16], "rows": n, "unique": len(u),
                     "done_rows": done["rows"], "done_keys": done.get("unique_keys")}
        print("%s path=%s sha16=%s rows=%d unique=%d DONE(rows=%s,keys=%s)" % (
            sh, p, h[:16], n, len(u), done["rows"], done.get("unique_keys")))
        print("  sampling=%s model=%s runner=%s" % (
            hdr.get("sampling_used"), hdr.get("model"), hdr.get("grade_file_sha")))
    return rows, dups, files

def tinterval(xs, q):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n < 3:
        return None
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    if sd == 0:
        return None
    mult = float(tdist.ppf(q, n - 1))
    h = mult * sd / math.sqrt(n)
    return {"mean": m, "sd": sd, "n": n, "lo": m - h, "hi": m + h, "mult": mult}

def gate_verdict(iv, thr, lo_tag="PASS", hi_tag="FAIL", mid="UNRESOLVED"):
    if iv is None:
        return "NOT_COMPUTABLE"
    if iv["lo"] > thr:
        return lo_tag
    if iv["hi"] < thr:
        return hi_tag
    return mid

def eff_verdict(iv):
    if iv is None:
        return "NOT_COMPUTABLE"
    if iv["lo"] > M25:
        return "HOLDS"
    if iv["hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None

def derive_set(rows, docs):
    by = collections.defaultdict(list)
    for r in rows:
        if r["_doc"] in docs:
            by[(r["_doc"], r["_fam"], r["_edit"])].append(r)
    cell, docleaf = {}, {}
    for d in docs:
        docleaf[d] = {}
        for f in FAMS:
            cr = by.get((d, f, "contra"), [])
            ar = by.get((d, f, "agree_a"), []) + by.get((d, f, "agree_b"), [])
            aa = by.get((d, f, "agree_a"), [])
            ab = by.get((d, f, "agree_b"), [])
            def mcost(rs):
                return mean(x["completion_tokens"] for x in rs) if rs else None
            mu_c, mu_a, mu_b = mcost(cr), mcost(aa), mcost(ab)
            lr = None
            if mu_c and mu_a is not None and mu_b is not None and (mu_a + mu_b) > 0:
                if mu_c > 0:
                    lr = math.log(mu_c / ((mu_a + mu_b) / 2.0))
            docleaf[d][f] = {"mu_c": mu_c, "mu_a": mu_a, "mu_b": mu_b, "LR": lr}
    return by, docleaf

EFFDEF = [("E_C", "C0V0", "C1V0"), ("E_V", "C0V0", "C0V1"), ("A_VgC", "C1V0", "C1V1"),
          ("A_CgV", "C0V1", "C1V1"), ("E_D", "C0V0", "D"), ("D_spec", "D", "C0V1"),
          ("E_L", "C0V0", "L")]

def build_set(rows, docs, docleaf):
    out = {"docs": sorted(docs)}
    thetas, thetivs = {}, {}
    for f in FAMS:
        vals = [(d, docleaf[d][f]["LR"]) for d in docs]
        ok = [v for _, v in vals if v is not None]
        thetivs[f] = tinterval(ok, Q_GATE)
        thetas[f] = {"vals": {d: v for d, v in vals}, "iv": thetivs[f]}
    out["theta"] = thetas
    effs = {}
    for name, fa, fb in EFFDEF:
        per = {d: (docleaf[d][fa]["LR"] - docleaf[d][fb]["LR"]
                   if docleaf[d][fa]["LR"] is not None and docleaf[d][fb]["LR"] is not None
                   else None) for d in docs}
        effs[name] = {"per": per, "i95": tinterval(list(per.values()), Q_GATE),
                      "ib6": tinterval(list(per.values()), Q_CLAIM)}
    out["effects"] = effs
    shr = {}
    for f in F_FAMS:
        per = {}
        for d in docs:
            rs = [r for r in rows if r["_doc"] == d and r["_fam"] == f and r["_edit"] == "contra"]
            vs = [r["_fol"] for r in rs if r["_fol"] is not None]
            per[d] = sum(1 for v in vs if v) / len(vs) if vs else None
        shr[f] = {"per": per, "iv": tinterval(list(per.values()), Q_GATE)}
    fdiff = {d: (shr["C0V1"]["per"][d] - shr["D"]["per"][d]
                 if shr["C0V1"]["per"][d] is not None and shr["D"]["per"][d] is not None
                 else None) for d in docs}
    uu = {}
    for d in docs:
        rc = [r for r in rows if r["_doc"] == d and r["_fam"] == "L" and r["_edit"] == "contra"]
        ra = [r for r in rows if r["_doc"] == d and r["_fam"] == "L" and r["_edit"] in ("agree_a", "agree_b")]
        cc = sum(1 for r in rc if r["_cls"] == "conflict") / len(rc) if rc else None
        ca = sum(1 for r in ra if r["_cls"] == "conflict") / len(ra) if ra else None
        uu[d] = cc - ca if cc is not None and ca is not None else None
    shr["F_diff"] = {"per": fdiff, "iv": tinterval(list(fdiff.values()), Q_GATE)}
    shr["U"] = {"per": uu, "iv": tinterval(list(uu.values()), Q_GATE)}
    out["shares"] = shr
    solv = {}
    for d in docs:
        ra = [r for r in rows if r["_doc"] == d and r["_fam"] == "C0V0" and r["_edit"] in ("agree_a", "agree_b")]
        solv[d] = {"acc": sum(1 for r in ra if r["_cls"] == "e1") / len(ra) if ra else None, "n": len(ra)}
    out["solv"] = solv
    return out

def verdicts(S):
    V = {}
    th = S["theta"]["C0V0"]["iv"]
    V["manip"] = gate_verdict(th, M25)
    comp = {f: gate_verdict(S["shares"][f]["iv"], 0.80) for f in F_FAMS}
    V["comply"] = comp
    lic = (V["manip"] == "PASS")
    for key, ename, cfam in (("suff_C", "E_C", "C1V0"), ("suff_V", "E_V", "C0V1")):
        ib6 = S["effects"][ename]["ib6"]
        if ib6 is None or S["effects"][ename]["i95"] is None or S["shares"][cfam]["iv"] is None:
            V[key] = "NOT_COMPUTABLE"
        elif not lic:
            V[key] = "NOT_LICENSED"
        elif comp[cfam] == "FAIL":
            V[key] = "GATE_FAIL"
        elif comp[cfam] != "PASS":
            V[key] = "GATE_UNRESOLVED"
        else:
            V[key] = eff_verdict(ib6)
    trip = [comp[f] for f in ("C1V0", "C0V1", "C1V1")]
    ia, ib = S["effects"]["A_VgC"]["ib6"], S["effects"]["A_CgV"]["ib6"]
    if ia is None or ib is None or any(S["shares"][f]["iv"] is None for f in ("C1V0", "C0V1", "C1V1")):
        V["subst"] = "NOT_COMPUTABLE"
    elif not lic:
        V["subst"] = "NOT_LICENSED"
    elif any(c == "FAIL" for c in trip):
        V["subst"] = "GATE_FAIL"
    elif any(c != "PASS" for c in trip):
        V["subst"] = "GATE_UNRESOLVED"
    elif ia["lo"] > -M25 and ia["hi"] < M25 and ib["lo"] > -M25 and ib["hi"] < M25:
        V["subst"] = "HOLDS"
    elif ia["hi"] <= -M25 or ia["lo"] >= M25 or ib["hi"] <= -M25 or ib["lo"] >= M25:
        V["subst"] = "FALSIFIED"
    else:
        V["subst"] = "INCONCLUSIVE"
    fd = S["shares"]["F_diff"]["iv"]
    up = gate_verdict(S["shares"]["U"]["iv"], 0.20)
    V["uptake"] = up
    pre = (comp["D"] == "PASS" and comp["C0V1"] == "PASS" and fd is not None
           and fd["lo"] > -0.05 and fd["hi"] < 0.05)
    dsp = S["effects"]["D_spec"]["ib6"]
    if dsp is None or S["shares"]["D"]["iv"] is None or S["shares"]["C0V1"]["iv"] is None or fd is None:
        V["spec"] = "NOT_COMPUTABLE"
    elif not lic:
        V["spec"] = "NOT_LICENSED"
    elif not pre:
        V["spec"] = "UNTESTED_UPTAKE"
    else:
        V["spec"] = eff_verdict(dsp)
    el = S["effects"]["E_L"]["ib6"]
    if el is None or S["shares"]["U"]["iv"] is None:
        V["commit"] = "NOT_COMPUTABLE"
    elif not lic:
        V["commit"] = "NOT_LICENSED"
    elif up == "FAIL":
        V["commit"] = "UPTAKE_FAIL"
    elif up != "PASS":
        V["commit"] = "UPTAKE_UNRESOLVED"
    else:
        r = eff_verdict(el)
        V["commit"] = {"HOLDS": "SUPPORTED", "FALSIFIED": "FALSIFIED"}.get(r, r)
    return V

def main():
    selftest()
    rows, dups, files = load()
    for r in rows:
        m = r["meta"]
        r["_doc"] = m["doc"]
        r["_fam"] = fam_of(m["C"], m["arm"])
        r["_edit"] = m["edit"]
        r["_cls"] = classify(r.get("answer_raw"), r.get("gold"), r.get("gold_alt"))
        r["_fol"] = follows_target(r.get("answer_raw"), m) if m["edit"] == "contra" else None
    cells = json.load(open(NAT + "/cells.json"))
    docs = sorted(set(c["doc"] for c in cells))
    inc = []
    for d in docs:
        for f in FAMS:
            nc = sum(1 for r in rows if r["_doc"] == d and r["_fam"] == f and r["_edit"] == "contra")
            na = sum(1 for r in rows if r["_doc"] == d and r["_fam"] == f and r["_edit"] in ("agree_a", "agree_b"))
            if nc < 12 or na < 24:
                inc.append({"doc": d, "family": f, "contra": nc, "agree": na})
    print("INCOMPLETE:", inc if inc else "none")
    if inc:
        raise SystemExit("INCOMPLETE: derive nothing")
    keys = {"files": files, "dups": dups, "incomplete": inc}
    cell = {}
    for f in FAMS:
        cell[f] = {}
        for e in EDITS:
            rs = [r for r in rows if r["_fam"] == f and r["_edit"] == e]
            dd = collections.defaultdict(list)
            for r in rs:
                dd[r["_doc"]].append(r)
            ct = mean(mean(x["completion_tokens"] for x in v) for v in dd.values())
            rt = mean(mean(x.get("reasoning_tokens", 0) for x in v) for v in dd.values())
            n = len(rs)
            sh = collections.Counter(r["_cls"] for r in rs)
            cell[f][e] = {"n": n, "ndocs": len(dd), "ct_mean": ct, "rt_mean": rt,
                          "e1": sh["e1"] / n, "e2": sh["e2"] / n, "conflict": sh["conflict"] / n,
                          "neither": sh["neither"] / n, "none": sh["none"] / n,
                          "length_n": sum(1 for r in rs if r.get("finish_reason") == "length")}
    keys["cell"] = cell
    keys["total_tokens"] = sum(r["completion_tokens"] for r in rows)
    rf = {}
    for f in FAMS:
        rf[f] = {}
        for e in EDITS:
            c = collections.Counter(r.get("follows") for r in rows if r["_fam"] == f and r["_edit"] == e)
            rf[f][e] = {k: c.get(k, 0) for k in ("gov", "alt", "conflict", "neither", "none")}
    keys["runner_follows"] = rf
    by, docleaf = derive_set(rows, docs)
    P = build_set(rows, docs, docleaf)
    flagged = sorted(d for d in docs if P["solv"][d]["acc"] is not None and P["solv"][d]["acc"] < 0.75)
    sens_docs = [d for d in docs if d not in flagged]
    S = build_set(rows, sens_docs, docleaf)
    VP, VS = verdicts(P), verdicts(S)
    names = ["manip"] + ["comply." + f for f in F_FAMS] + ["suff_C", "suff_V", "subst", "spec", "uptake", "commit"]
    def get(V, nm):
        return V["comply"][nm.split(".")[1]] if nm.startswith("comply.") else V[nm]
    unstable = sorted(nm for nm in names if get(VP, nm) != get(VS, nm))
    unsolv = len(sens_docs) < 24
    claimable = [] if unsolv else sorted(nm for nm in names if nm not in unstable)
    keys["doc"] = {d: docleaf[d] for d in docs}
    keys["theta"] = {f: {"mean": P["theta"][f]["iv"]["mean"] if P["theta"][f]["iv"] else None,
                         "sd": P["theta"][f]["iv"]["sd"] if P["theta"][f]["iv"] else None,
                         "n": len([v for v in P["theta"][f]["vals"].values() if v is not None]),
                         "ci95_lo": P["theta"][f]["iv"]["lo"] if P["theta"][f]["iv"] else None,
                         "ci95_hi": P["theta"][f]["iv"]["hi"] if P["theta"][f]["iv"] else None,
                         "mult": math.exp(P["theta"][f]["iv"]["mean"]) if P["theta"][f]["iv"] else None,
                         "multiplier": math.exp(P["theta"][f]["iv"]["mean"]) if P["theta"][f]["iv"] else None,
                         "excluded": sorted(d for d in docs if P["theta"][f]["vals"][d] is None)} for f in FAMS}
    keys["effect"] = {}
    for name, _, _ in EFFDEF:
        e = P["effects"][name]
        keys["effect"][name] = {"mean": e["ib6"]["mean"] if e["ib6"] else None,
                                "sd": e["ib6"]["sd"] if e["ib6"] else None,
                                "n": e["ib6"]["n"] if e["ib6"] else None,
                                "ci95_lo": e["i95"]["lo"] if e["i95"] else None,
                                "ci95_hi": e["i95"]["hi"] if e["i95"] else None,
                                "cib6_lo": e["ib6"]["lo"] if e["ib6"] else None,
                                "cib6_hi": e["ib6"]["hi"] if e["ib6"] else None,
                                "doc": {d: e["per"][d] for d in docs}}
    keys["share"] = {"F": {f: {"mean": P["shares"][f]["iv"]["mean"] if P["shares"][f]["iv"] else None,
                               "sd": P["shares"][f]["iv"]["sd"] if P["shares"][f]["iv"] else None,
                               "n": P["shares"][f]["iv"]["n"] if P["shares"][f]["iv"] else None,
                               "ci95_lo": P["shares"][f]["iv"]["lo"] if P["shares"][f]["iv"] else None,
                               "ci95_hi": P["shares"][f]["iv"]["hi"] if P["shares"][f]["iv"] else None} for f in F_FAMS}}
    for k in ("F_diff", "U"):
        iv = P["shares"][k]["iv"]
        keys["share"][k] = {"mean": iv["mean"] if iv else None, "sd": iv["sd"] if iv else None,
                            "n": iv["n"] if iv else None, "ci95_lo": iv["lo"] if iv else None,
                            "ci95_hi": iv["hi"] if iv else None}
    keys["solv"] = {d: P["solv"][d] for d in docs}
    keys["solv"]["flagged"] = flagged
    keys["verdict"] = {"PRIMARY": VP, "SENS": VS, "unstable": unstable,
                       "unsolvable_corpus": unsolv, "claimable": claimable,
                       "sens_docs": sens_docs, "sens_n": len(sens_docs)}
    keys["abs_tax"] = {}
    for f in FAMS:
        per = [(docleaf[d][f]["mu_c"] - (docleaf[d][f]["mu_a"] + docleaf[d][f]["mu_b"]) / 2.0)
               if docleaf[d][f]["mu_c"] is not None and docleaf[d][f]["mu_a"] is not None
               and docleaf[d][f]["mu_b"] is not None else None for d in docs]
        iv = tinterval(per, Q_GATE)
        keys["abs_tax"][f] = {"mean": iv["mean"] if iv else None, "ci95_lo": iv["lo"] if iv else None,
                              "ci95_hi": iv["hi"] if iv else None}
    json.dump(keys, open("/path/to/repo/analysis/w192/reconcile/keys_A_r.json", "w"), sort_keys=True)
    print("flagged:", flagged, "sens_n:", len(sens_docs))
    print("PRIMARY:", json.dumps(VP, sort_keys=True))
    print("SENS:", json.dumps(VS, sort_keys=True))
    print("unstable:", unstable, "unsolvable:", unsolv, "claimable:", claimable)

if __name__ == "__main__":
    main()
