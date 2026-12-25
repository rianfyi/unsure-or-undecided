#!/usr/bin/env python3
"""ARB-C blind deriver A for k2h7b (W213). Spec: W192 key spec + frozen prespec + F1.
Pure python + scipy. Row unit = unique (key, rep), first in file order."""
import json, math, re, hashlib, sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
try:
    from scipy.stats import t as tdist
except ImportError:
    tdist = None

BASE = Path("/path/to/data/msa/st/arbc/k2h7b")
NAT = Path("/path/to/data/msa/natdocs_arbc")
FAMS = ["C0V0", "C1V0", "C0V1", "C1V1", "D", "L"]
EDITS = ["contra", "agree_a", "agree_b"]
M25 = math.log(1.0 / 0.75)
UNIT_RE = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$")
COMMA_RE = re.compile(r"(?<=\d),(?=\d)")

def arbc_norm(s):
    s = s.strip()
    s = s.strip("\"'`")
    if s.endswith("."):
        s = s[:-1]
    s = COMMA_RE.sub("", s)
    m = UNIT_RE.match(s)
    if m:
        s = m.group(1)
    return s

def eq(x, v):
    try:
        dx = Decimal(str(x))
        dv = Decimal(str(v))
        return dx == dv
    except (InvalidOperation, ValueError, AttributeError):
        try:
            return str(x).casefold() == str(v).casefold()
        except Exception:
            return False

def classify(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    norm = arbc_norm(str(answer_raw))
    if norm.casefold().startswith("conflict"):
        return "conflict"
    if eq(norm, gold):
        return "e1"
    if eq(norm, gold_alt):
        return "e2"
    return "neither"

def follows_target(answer_raw, value_target):
    if answer_raw is None:
        return False
    if value_target is None:
        return False
    return eq(arbc_norm(str(answer_raw)), value_target)
def selftest():
    cases = [
        ("31", "31", "999", "e1"),
        ("31.00", "31", "999", "e1"),
        ("41.6 litres", "41.6", "999", "e1"),
        ("1,250.40", "1250.40", "999", "e1"),
        ("approximately 31", "31", "32", "neither"),
        ("CONFLICT.", "31", "32", "conflict"),
        ("-16", "-16", "5", "e1"),
        ("Deferred\"", "Deferred", "x", "e1"),
        ("`31`", "31", "x", "e1"),
        ("31.00 kg", "31", "x", "e1"),
        ("conflict: both hold", "a", "b", "conflict"),
        (None, "a", "b", "none"),
    ]
    for i, (a, g, ga, want) in enumerate(cases):
        got = classify(a, g, ga)
        assert got == want, (i, a, got, want)
    assert follows_target(None, "5") is False
    assert follows_target("31.00", "31") is True
    assert follows_target("32", "31") is False
    assert eq("31", "31.00") and not eq("31", "32")
    # equal-valued entries: class e1 but follows uses target directly
    assert classify("7", "7", "7") == "e1"
    assert follows_target("7", "7") is True
    return True

def fam_of(C, arm):
    if C == "C0" and arm == "V0":
        return "C0V0"
    if C == "C1" and arm == "V0":
        return "C1V0"
    if C == "C0" and arm == "V1":
        return "C0V1"
    if C == "C1" and arm == "V1":
        return "C1V1"
    if C == "C0" and arm == "D":
        return "D"
    if C == "C0" and arm == "L":
        return "L"
    return None
def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def sd1(xs):
    n = len(xs)
    if n < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))

def tcrit(p, df):
    return float(tdist.ppf(p, df))

def ci(vals, p):
    n = len(vals)
    if n < 3:
        return None
    s = sd1(vals)
    if not (s > 0) or math.isnan(s):
        return None
    m = mean(vals)
    tc = tcrit(p, n - 1)
    h = tc * s / math.sqrt(n)
    return (m, s, n, m - h, m + h)

def load_rows():
    files = {}
    seen = {}
    dups = 0
    order = []
    for i in [1, 2, 3, 4]:
        d = BASE / f"shard{i}"
        rp = d / "rows.jsonl"
        raw = rp.read_bytes()
        sha16 = hashlib.sha256(raw).hexdigest()[:16]
        # Release: the runner receipts header.json and DONE are not published; record their absence.
        hdr = json.loads((d / "header.json").read_text()) if (d / "header.json").exists() else {}
        done = json.loads((d / "DONE").read_text()) if (d / "DONE").exists() else {}
        nrows = 0
        uniq = set()
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            nrows += 1
            r = json.loads(line)
            k = (r.get("key"), str(r.get("rep")))
            uniq.add(k)
            if k in seen:
                dups += 1
                continue
            seen[k] = r
            order.append(r)
        files[f"shard{i}"] = {"sha16": sha16, "rows": nrows,
            "unique": len(uniq), "done_rows": done.get("rows"),
            "done_keys": done.get("unique_keys"), "header": hdr,
            "done": done}
    return files, order, dups
def derive(docs):
    files, rows, dups = load_rows()
    # precondition: DONE rows/unique per shard
    for s in ["shard1", "shard2", "shard3", "shard4"]:
        f = files[s]
        assert (f["done_rows"] is None and f["done_keys"] is None) or (f["done_rows"] == 2304 and f["done_keys"] == 1152), s
        assert f["rows"] == 2304 and f["unique"] == 2304, s
    assert len(rows) == 9216, len(rows)
    for r in rows:
        m = r.get("meta") or {}
        fam = fam_of(m.get("C"), m.get("arm"))
        r["_fam"] = fam
        r["_edit"] = m.get("edit")
        r["_doc"] = m.get("doc")
        r["_cls"] = classify(r.get("answer_raw"), r.get("gold"),
            r.get("gold_alt"))
        vt = m.get("value_target")
        r["_fol"] = follows_target(r.get("answer_raw"), vt) \
            if (r["_edit"] == "contra" and fam not in ("C0V0", "L")) \
            else None
        r["_cap"] = (r.get("finish_reason") == "length")
        r["_ct"] = int(r.get("completion_tokens"))
        try:
            r["_rt"] = int(r.get("reasoning_tokens"))
        except Exception:
            r["_rt"] = 0
    # INCOMPLETE rule: <12/16 contra or <24/32 agree per doc/family
    incomplete = []
    for d in docs:
        for f in FAMS:
            nc = sum(1 for r in rows if r["_doc"] == d and r["_fam"] == f
                and r["_edit"] == "contra")
            na = sum(1 for r in rows if r["_doc"] == d and r["_fam"] == f
                and r["_edit"] in ("agree_a", "agree_b"))
            if nc < 12 or na < 24:
                incomplete.append(f"{d}:{f}:contra={nc}:agree={na}")
    out = {"files": {}, "dups": dups, "incomplete": incomplete}
    for s in ["shard1", "shard2", "shard3", "shard4"]:
        f = files[s]
        out["files"][s] = {"sha16": f["sha16"], "rows": f["rows"],
            "unique": f["unique"], "done_rows": f["done_rows"],
            "done_keys": f["done_keys"]}
    if incomplete:
        return out, None
    return out, rows
def cells_doc_theta(rows, docs, out):
    out["cell"] = {}
    for f in FAMS:
        out["cell"][f] = {}
        for e in EDITS:
            rr = [r for r in rows if r["_fam"] == f and r["_edit"] == e]
            n = len(rr)
            dd = sorted(set(r["_doc"] for r in rr))
            ct_d = [mean([x["_ct"] for x in rr if x["_doc"] == d])
                for d in docs if any(x["_doc"] == d for x in rr)]
            rt_d = [mean([x["_rt"] for x in rr if x["_doc"] == d])
                for d in docs if any(x["_doc"] == d for x in rr)]
            def sh(c):
                return sum(1 for x in rr if x["_cls"] == c) / n if n else 0
            out["cell"][f][e] = {"n": n, "ndocs": len(dd),
                "ct_mean": mean(ct_d) if ct_d else 0,
                "rt_mean": mean(rt_d) if rt_d else 0,
                "e1": sh("e1"), "e2": sh("e2"),
                "conflict": sh("conflict"), "neither": sh("neither"),
                "none": sh("none"),
                "length_n": sum(1 for x in rr if x["_cap"])}
    out["doc"] = {}
    out["excluded"] = {}
    for f in FAMS:
        out["excluded"][f] = []
    for d in docs:
        out["doc"][d] = {}
        for f in FAMS:
            rc = [r["_ct"] for r in rows if r["_doc"] == d
                and r["_fam"] == f and r["_edit"] == "contra"]
            ra = [r["_ct"] for r in rows if r["_doc"] == d
                and r["_fam"] == f and r["_edit"] == "agree_a"]
            rb = [r["_ct"] for r in rows if r["_doc"] == d
                and r["_fam"] == f and r["_edit"] == "agree_b"]
            muc = mean(rc) if rc else float("nan")
            mua = mean(ra) if ra else float("nan")
            mub = mean(rb) if rb else float("nan")
            lr = None
            if muc and mua and mub and muc > 0 and mua > 0 and mub > 0:
                lr = math.log(muc / ((mua + mub) / 2.0))
            else:
                out["excluded"][f].append(d)
            out["doc"][d][f] = {"mu_c": muc, "mu_a": mua,
                "mu_b": mub, "LR": lr}
    out["theta"] = {}
    for f in FAMS:
        vs = [out["doc"][d][f]["LR"] for d in docs
            if out["doc"][d][f]["LR"] is not None]
        c = ci(vs, 0.975)
        if c is None:
            out["theta"][f] = {"mean": mean(vs) if vs else None,
                "sd": sd1(vs) if len(vs) > 1 else None, "n": len(vs),
                "ci95_lo": None, "ci95_hi": None,
                "mult": math.exp(mean(vs)) if vs else None}
        else:
            m, s, n, lo, hi = c
            out["theta"][f] = {"mean": m, "sd": s, "n": n,
                "ci95_lo": lo, "ci95_hi": hi, "mult": math.exp(m)}
    return out
EDEFS = {"E_C": ("C0V0", "C1V0"), "E_V": ("C0V0", "C0V1"),
    "A_VgC": ("C1V0", "C1V1"), "A_CgV": ("C0V1", "C1V1"),
    "E_D": ("C0V0", "D"), "D_spec": ("D", "C0V1"),
    "E_L": ("C0V0", "L")}

def effects_shares_solv(rows, docs, out, subset):
    out["effect"] = {}
    for name, (a, b) in EDEFS.items():
        per = {}
        for d in subset:
            la = out["doc"][d][a]["LR"]
            lb = out["doc"][d][b]["LR"]
            per[d] = (la - lb) if (la is not None and lb is not None) \
                else None
        vs = [v for v in per.values() if v is not None]
        c95 = ci(vs, 0.975)
        cb6 = ci(vs, 1 - 0.05 / 12)
        e = {"doc": per, "n": len(vs)}
        if vs:
            e["mean"] = mean(vs)
            e["sd"] = sd1(vs) if len(vs) > 1 else None
        else:
            e["mean"] = None
            e["sd"] = None
        e["ci95_lo"] = c95[3] if c95 else None
        e["ci95_hi"] = c95[4] if c95 else None
        e["cib6_lo"] = cb6[3] if cb6 else None
        e["cib6_hi"] = cb6[4] if cb6 else None
        out["effect"][name] = e
    out["share"] = {"F": {}}
    for f in ["C1V0", "C0V1", "C1V1", "D"]:
        per = []
        for d in subset:
            rr = [r for r in rows if r["_doc"] == d and r["_fam"] == f
                and r["_edit"] == "contra"]
            per.append(sum(1 for r in rr if r["_fol"]) / len(rr)
                if rr else None)
        vs = [v for v in per if v is not None]
        c = ci(vs, 0.975)
        out["share"]["F"][f] = {"mean": mean(vs) if vs else None,
            "sd": sd1(vs) if len(vs) > 1 else None, "n": len(vs),
            "ci95_lo": c[3] if c else None,
            "ci95_hi": c[4] if c else None}
    per = []
    for d in subset:
        rc = [r for r in rows if r["_doc"] == d and r["_fam"] == "C0V1"
            and r["_edit"] == "contra"]
        rd = [r for r in rows if r["_doc"] == d and r["_fam"] == "D"
            and r["_edit"] == "contra"]
        if rc and rd:
            per.append(sum(1 for r in rc if r["_fol"]) / len(rc)
                - sum(1 for r in rd if r["_fol"]) / len(rd))
    c = ci(per, 0.975)
    out["share"]["F_diff"] = {"mean": mean(per) if per else None,
        "sd": sd1(per) if len(per) > 1 else None, "n": len(per),
        "ci95_lo": c[3] if c else None, "ci95_hi": c[4] if c else None}
    per = []
    for d in subset:
        rc = [r for r in rows if r["_doc"] == d and r["_fam"] == "L"
            and r["_edit"] == "contra"]
        ra = [r for r in rows if r["_doc"] == d and r["_fam"] == "L"
            and r["_edit"] in ("agree_a", "agree_b")]
        if rc and ra:
            per.append(sum(1 for r in rc if r["_cls"] == "conflict")
                / len(rc) - sum(1 for r in ra
                if r["_cls"] == "conflict") / len(ra))
    c = ci(per, 0.975)
    out["share"]["U"] = {"mean": mean(per) if per else None,
        "sd": sd1(per) if len(per) > 1 else None, "n": len(per),
        "ci95_lo": c[3] if c else None, "ci95_hi": c[4] if c else None}
    out["solv"] = {}
    for d in docs:
        rr = [r for r in rows if r["_doc"] == d and r["_fam"] == "C0V0"
            and r["_edit"] in ("agree_a", "agree_b")]
        acc = sum(1 for r in rr if r["_cls"] == "e1") / len(rr) if rr \
            else None
        out["solv"][d] = {"acc": acc, "n": len(rr)}
    out["solv"]["flagged"] = [d for d in docs
        if out["solv"][d]["acc"] is not None
        and out["solv"][d]["acc"] < 0.75]
    return out
def verdicts_for(rows, docLR, subset):
    th = [docLR[d]["C0V0"]["LR"] for d in subset
        if docLR[d]["C0V0"]["LR"] is not None]
    cth = ci(th, 0.975)
    if cth is None:
        manip = "NOT_COMPUTABLE"
    elif cth[3] > M25:
        manip = "PASS"
    elif cth[4] < M25:
        manip = "FAIL"
    else:
        manip = "UNRESOLVED"
    comp = {}
    for f in ["C1V0", "C0V1", "C1V1", "D"]:
        per = []
        for d in subset:
            rr = [r for r in rows if r["_doc"] == d and r["_fam"] == f
                and r["_edit"] == "contra"]
            per.append(sum(1 for r in rr if r["_fol"]) / len(rr)
                if rr else None)
        vs = [v for v in per if v is not None]
        c = ci(vs, 0.975)
        if c is None:
            comp[f] = "NOT_COMPUTABLE"
        elif c[3] > 0.80:
            comp[f] = "PASS"
        elif c[4] < 0.80:
            comp[f] = "FAIL"
        else:
            comp[f] = "UNRESOLVED"
    eff = {}
    for name, (a, b) in EDEFS.items():
        vs = [docLR[d][a]["LR"] - docLR[d][b]["LR"] for d in subset
            if docLR[d][a]["LR"] is not None
            and docLR[d][b]["LR"] is not None]
        cb = ci(vs, 1 - 0.05 / 12)
        eff[name] = cb
    def suff(name, fam):
        if manip != "PASS":
            return "NOT_LICENSED"
        if comp[fam] == "FAIL":
            return "GATE_FAIL"
        if comp[fam] in ("UNRESOLVED", "NOT_COMPUTABLE"):
            return "GATE_UNRESOLVED" if comp[fam] == "UNRESOLVED" \
                else "NOT_COMPUTABLE"
        cb = eff[name]
        if cb is None:
            return "NOT_COMPUTABLE"
        lo, hi = cb[3], cb[4]
        if lo > M25:
            return "HOLDS"
        if hi < M25:
            return "FALSIFIED"
        return "INCONCLUSIVE"
    v = {"manip": manip, "comply": comp}
    v["suff_C"] = suff("E_C", "C1V0")
    v["suff_V"] = suff("E_V", "C0V1")
    if manip != "PASS":
        v["subst"] = "NOT_LICENSED"
    elif comp["C1V0"] == "FAIL" or comp["C0V1"] == "FAIL" \
            or comp["C1V1"] == "FAIL":
        v["subst"] = "GATE_FAIL"
    elif comp["C1V0"] != "PASS" or comp["C0V1"] != "PASS" \
            or comp["C1V1"] != "PASS":
        v["subst"] = "GATE_UNRESOLVED"
    elif eff["A_VgC"] is None or eff["A_CgV"] is None:
        v["subst"] = "NOT_COMPUTABLE"
    else:
        lo1, hi1 = eff["A_VgC"][3], eff["A_VgC"][4]
        lo2, hi2 = eff["A_CgV"][3], eff["A_CgV"][4]
        if (-M25 < lo1 and hi1 < M25) and (-M25 < lo2 and hi2 < M25):
            v["subst"] = "HOLDS"
        elif (hi1 <= -M25 or lo1 >= M25) or (hi2 <= -M25 or lo2 >= M25):
            v["subst"] = "FALSIFIED"
        else:
            v["subst"] = "INCONCLUSIVE"
    per = []
    for d in subset:
        rc = [r for r in rows if r["_doc"] == d and r["_fam"] == "C0V1"
            and r["_edit"] == "contra"]
        rd = [r for r in rows if r["_doc"] == d and r["_fam"] == "D"
            and r["_edit"] == "contra"]
        if rc and rd:
            per.append(sum(1 for r in rc if r["_fol"]) / len(rc)
                - sum(1 for r in rd if r["_fol"]) / len(rd))
    cfd = ci(per, 0.975)
    up = []
    for d in subset:
        rc = [r for r in rows if r["_doc"] == d and r["_fam"] == "L"
            and r["_edit"] == "contra"]
        ra = [r for r in rows if r["_doc"] == d and r["_fam"] == "L"
            and r["_edit"] in ("agree_a", "agree_b")]
        if rc and ra:
            up.append(sum(1 for r in rc if r["_cls"] == "conflict")
                / len(rc) - sum(1 for r in ra
                if r["_cls"] == "conflict") / len(ra))
    cu = ci(up, 0.975)
    if cu is None:
        uptake = "NOT_COMPUTABLE"
    elif cu[3] > 0.20:
        uptake = "PASS"
    elif cu[4] < 0.20:
        uptake = "FAIL"
    else:
        uptake = "UNRESOLVED"
    v["uptake"] = uptake
    if manip != "PASS":
        v["spec"] = "NOT_LICENSED"
    elif comp["D"] != "PASS" or comp["C0V1"] != "PASS":
        v["spec"] = "UNTESTED_UPTAKE"
    elif cfd is None:
        v["spec"] = "NOT_COMPUTABLE"
    elif not (cfd[3] > -0.05 and cfd[4] < 0.05):
        v["spec"] = "UNTESTED_UPTAKE"
    elif eff["D_spec"] is None:
        v["spec"] = "NOT_COMPUTABLE"
    else:
        lo, hi = eff["D_spec"][3], eff["D_spec"][4]
        if lo > M25:
            v["spec"] = "HOLDS"
        elif hi < M25:
            v["spec"] = "FALSIFIED"
        else:
            v["spec"] = "INCONCLUSIVE"
    if manip != "PASS":
        v["commit"] = "NOT_LICENSED"
    elif uptake == "FAIL":
        v["commit"] = "GATE_FAIL"
    elif uptake in ("UNRESOLVED", "NOT_COMPUTABLE"):
        v["commit"] = "GATE_UNRESOLVED" if uptake == "UNRESOLVED" \
            else "NOT_COMPUTABLE"
    elif eff["E_L"] is None:
        v["commit"] = "NOT_COMPUTABLE"
    else:
        lo, hi = eff["E_L"][3], eff["E_L"][4]
        if lo > M25:
            v["commit"] = "SUPPORTED"
        elif hi < M25:
            v["commit"] = "FALSIFIED"
        else:
            v["commit"] = "INCONCLUSIVE"
    return v
def secondary_extra(rows, docs, out, files):
    out["abs_tax"] = {}
    for f in FAMS:
        per = [out["doc"][d][f]["mu_c"]
            - (out["doc"][d][f]["mu_a"] + out["doc"][d][f]["mu_b"]) / 2
            for d in docs]
        c = ci(per, 0.975)
        out["abs_tax"][f] = {"mean": mean(per),
            "ci95_lo": c[3] if c else None,
            "ci95_hi": c[4] if c else None}
    out["total_tokens"] = sum(r["_ct"] for r in rows)
    out["runner_follows"] = {}
    for f in FAMS:
        out["runner_follows"][f] = {}
        for e in EDITS:
            rr = [r for r in rows if r["_fam"] == f and r["_edit"] == e]
            n = len(rr)
            d = {}
            for k in ["gov", "alt", "conflict", "neither", "none"]:
                d[k] = sum(1 for r in rr if r.get("follows") == k) / n \
                    if n else 0
            out["runner_follows"][f][e] = d
    out["extra"] = {"cap": {}, "noanswer": {}}
    for f in FAMS:
        rr = [r for r in rows if r["_fam"] == f and r["_edit"] == "contra"]
        ln = sum(1 for r in rr if r["_cap"])
        n = len(rr)
        out["extra"]["cap"][f] = {"contra": {"length_n": ln, "n": n,
            "share": ln / n if n else 0}}
        out["extra"]["noanswer"][f] = {"contra": sum(
            1 for r in rr if r.get("answer_raw") is None)}
    sh0 = out["extra"]["cap"]["C0V0"]["contra"]["share"]
    out["extra"]["cap_flag_C0V0"] = bool(sh0 > 0.05)
    h0 = files["shard1"]["header"]
    out["extra"]["header"] = {"model": h0.get("model"),
        "sampling": h0.get("sampling_used"),
        "max_tokens": h0.get("max_tokens"), "runner_sha": None}
    return out

def main():
    assert selftest()
    cells = json.loads((NAT / "cells.json").read_text())
    docs = sorted({c["doc"] for c in cells})
    out, rows = derive(docs)
    if rows is None:
        Path("/path/to/repo/analysis/w214/k2h7b/keys_A.json").write_text(
            json.dumps(out, indent=1))
        print("INCOMPLETE " + json.dumps(out["incomplete"]))
        return
    f0, _, _ = load_rows()
    files = f0
    out = cells_doc_theta(rows, docs, out)
    out = effects_shares_solv(rows, docs, out, docs)
    out = secondary_extra(rows, docs, out, files)
    vp = verdicts_for(rows, out["doc"], docs)
    flagged = out["solv"]["flagged"]
    sens = [d for d in docs if d not in flagged]
    if len(sens) < 24:
        vs = {k: "not_computable" for k in
            ["manip", "suff_C", "suff_V", "subst", "spec", "uptake",
                "commit"]}
        vs["comply"] = {f: "not_computable" for f in
            ["C1V0", "C0V1", "C1V1", "D"]}
        unsolv = True
    else:
        vs = verdicts_for(rows, out["doc"], sens)
        unsolv = False
    names = ["manip", "comply.C1V0", "comply.C0V1", "comply.C1V1",
        "comply.D", "suff_C", "suff_V", "subst", "spec", "uptake",
        "commit"]
    def get(vd, nm):
        if "." in nm:
            a, b = nm.split(".")
            return vd[a][b]
        return vd[nm]
    unstable = [nm for nm in names if get(vp, nm) != get(vs, nm)]
    out["verdict"] = {"PRIMARY": vp, "SENS": vs, "unstable": unstable,
        "unsolvable_corpus": unsolv,
        "claimable": [] if unsolv else [nm for nm in names
            if nm not in unstable]}
    Path("/path/to/repo/analysis/w214/k2h7b/keys_A.json").write_text(json.dumps(out,
        indent=1, default=str))
    print("OK docs=%d flagged=%s unsolv=%s" % (len(docs), flagged,
        unsolv))
    print("PRIMARY " + json.dumps(vp, default=str))
    print("SENS " + json.dumps(vs, default=str))

if __name__ == "__main__":
    main()
