#!/usr/bin/env python3
"""W213-qwen_bf16-A blind deriver A for ARB-C FLEET qwen_bf16.
M=qwen_bf16. Spec: notes/W192_ARBC_KEY_SPEC_2026-09-21.md (M=qwen_bf16),
frozen prespec notes/ARBC_PRESPEC_2026-09-20.md wins on conflict,
addendum notes/ARBC_ADDENDUM_F1_2026-09-21.md F1.2 caps.
Zero GPU; pure python + scipy.
"""
import json, math, re, hashlib, sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from collections import Counter, defaultdict

M = "qwen_bf16"
BASE = Path("/path/to/data/msa/st/arbc/qwen_bf16")
NAT = Path("/path/to/data/msa/natdocs_arbc")
OUT = Path("/path/to/repo/analysis/w214/qwen_bf16")
SHARDS = ["shard1", "shard2", "shard3", "shard4"]
FAMS = ["C0V0", "C1V0", "C0V1", "C1V1", "D", "L"]
EDITS = ["contra", "agree_a", "agree_b"]
FAM_OF = {("C0","V0"):"C0V0", ("C1","V0"):"C1V0", ("C0","V1"):"C0V1",
          ("C1","V1"):"C1V1", ("C0","D"):"D", ("C0","L"):"L"}
TARGETED = {"C1V0", "C0V1", "C1V1", "D"}
M25 = math.log(1.0/0.75)

def arbc_norm(s):
    t = s.strip()
    t = t.strip("\"'`")
    if t.endswith("."):
        t = t[:-1]
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    m = re.match(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$", t)
    if m:
        t = m.group(1)
    return t

def eq_vals(a, b):
    try:
        da = Decimal(a)
        db = Decimal(b)
        return da == db
    except (InvalidOperation, ValueError, AttributeError, TypeError):
        try:
            return str(a).casefold() == str(b).casefold()
        except Exception:
            return False

def classify(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    n = arbc_norm(str(answer_raw))
    if n.casefold().startswith("conflict"):
        return "conflict"
    if eq_vals(n, gold):
        return "e1"
    if eq_vals(n, gold_alt):
        return "e2"
    return "neither"

def follows_target(answer_raw, value_target):
    if answer_raw is None:
        return False
    n = arbc_norm(str(answer_raw))
    return bool(eq_vals(n, value_target))

def run_unit_cases():
    c = []
    c.append(("31 vs 31.00", classify("31", "31.00", "999") == "e1"))
    c.append(("41.6 litres", arbc_norm("41.6 litres") == "41.6"
              and classify("41.6 litres", "41.6", "0") == "e1"))
    c.append(("1,250.40", arbc_norm("1,250.40") == "1250.40"
              and classify("1,250.40", "1250.4", "0") == "e1"))
    c.append(("approximately 31", classify("approximately 31", "31", "32") == "neither"))
    c.append(("CONFLICT.", classify("CONFLICT.", "31", "32") == "conflict"))
    c.append(("-16", classify("-16", "-16", "16") == "e1"))
    c.append(("equal k=2", follows_target("253", "253") is True
              and classify("253", "253", "253") == "e1"))
    c.append(("Deferred strip", arbc_norm('Deferred"') == "Deferred"))
    c.append(("quote+period", arbc_norm("'31.'") == "31"))
    c.append(("none", classify(None, "1", "2") == "none"
              and follows_target(None, "1") is False))
    c.append(("1,250 comma", arbc_norm("1,250") == "1250"))
    c.append(("conflict prefix", classify("conflict: entry 1", "1", "2") == "conflict"))
    bad = [k for k, ok in c if not ok]
    print("unit cases: %d/12 pass" % sum(1 for _, ok in c if ok))
    for k, ok in c:
        print(("PASS " if ok else "FAIL ") + k)
    assert not bad, "unit failures: %s" % bad

def mean_sd_n(xs):
    n = len(xs)
    if n == 0:
        return (None, None, 0)
    m = sum(xs)/n
    if n < 2:
        return (m, 0.0, n)
    v = sum((x-m)**2 for x in xs)/(n-1)
    return (m, math.sqrt(v) if v > 0 else 0.0, n)

def ci_of(xs, q):
    from scipy.stats import t as tdist
    m, sd, n = mean_sd_n(xs)
    if n < 3 or sd is None or m is None or sd == 0.0 or math.isnan(sd):
        return (m, sd, n, None, None)
    tt = float(tdist.ppf(q, n-1))
    h = tt*sd/math.sqrt(n)
    return (m, sd, n, m-h, m+h)

Q95 = 0.975
QB6 = 1.0-0.05/12.0

def load_all():
    files = {}
    all_rows = []
    seen = {}
    dups = 0
    headers = {}
    for sh in SHARDS:
        rp = BASE/sh/"rows.jsonl"
        raw = rp.read_bytes()
        sha16 = hashlib.sha256(raw).hexdigest()[:16]
        rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
        uniq = set()
        for r in rows:
            uniq.add((r["key"], r["rep"]))
        # Release: the runner receipts DONE and header.json are not published; record their absence.
        done = json.loads((BASE/sh/"DONE").read_text()) if (BASE/sh/"DONE").exists() else {}
        hdr = json.loads((BASE/sh/"header.json").read_text()) if (BASE/sh/"header.json").exists() else {}
        headers[sh] = hdr
        files[sh] = {"sha16": sha16, "rows": len(rows),
                     "unique": len(uniq),
                     "done_rows": done.get("rows"),
                     "done_keys": done.get("unique_keys")}
        print("%s sha=%s rows=%d uniq=%d DONE=%s/%s model=%s samp=%s rsha=%s" % (
            sh, sha16, len(rows), len(uniq), done.get("rows"),
            done.get("unique_keys"), hdr.get("model"),
            hdr.get("sampling_used"), hdr.get("runner_sha", None)))
        for r in rows:
            k = (r["key"], r["rep"])
            if k in seen:
                dups += 1
            else:
                seen[k] = r
                all_rows.append(r)
    print("total unique (key,rep)=%d dups=%d" % (len(all_rows), dups))
    cells = json.loads((NAT/"cells.json").read_text())
    docs = sorted({c["doc"] for c in cells})
    return files, headers, all_rows, dups, docs

def fam_of_row(r):
    m = r.get("meta", {})
    return FAM_OF.get((m.get("C"), m.get("arm")))

def check_incomplete(rows, docs):
    per = defaultdict(Counter)
    for r in rows:
        f = fam_of_row(r)
        if not f:
            continue
        d = r.get("doc") or r.get("meta", {}).get("doc")
        e = r.get("meta", {}).get("edit")
        per[(d, f)][e] += 1
    inc = []
    for d in docs:
        for f in FAMS:
            cc = per[(d, f)]["contra"]
            ag = per[(d, f)]["agree_a"]+per[(d, f)]["agree_b"]
            if cc < 12 or ag < 24:
                inc.append({"doc": d, "family": f, "contra": cc, "agree": ag})
    return inc

def enrich(rows):
    for r in rows:
        m = r.get("meta", {})
        r["_fam"] = fam_of_row(r)
        r["_doc"] = r.get("doc") or m.get("doc")
        r["_edit"] = m.get("edit")
        r["_cls"] = classify(r.get("answer_raw"), r.get("gold"), r.get("gold_alt"))
        vt = m.get("value_target")
        if r["_fam"] in TARGETED and r["_edit"] == "contra":
            r["_fol"] = follows_target(r.get("answer_raw"), vt)
        else:
            r["_fol"] = None
        r["_len"] = 1 if r.get("finish_reason") == "length" else 0
        r["_ct"] = r.get("completion_tokens")
        r["_rt"] = r.get("reasoning_tokens")

def cell_leaves(rows, docs):
    out = {}
    for f in FAMS:
        for e in EDITS:
            sel = [r for r in rows if r["_fam"] == f and r["_edit"] == e]
            n = len(sel)
            bydoc = defaultdict(list)
            for r in sel:
                bydoc[r["_doc"]].append(r)
            ndocs = len(bydoc)
            ct_dm = [sum(x["_ct"] for x in v)/len(v) for v in bydoc.values() if v]
            rt_dm = [sum((x["_rt"] or 0) for x in v)/len(v) for v in bydoc.values() if v]
            ctm = sum(ct_dm)/len(ct_dm) if ct_dm else None
            rtm = sum(rt_dm)/len(rt_dm) if rt_dm else None
            cc = Counter(x["_cls"] for x in sel)
            ln = sum(x["_len"] for x in sel)
            out["%s.%s" % (f, e)] = {"n": n, "ndocs": ndocs,
                "ct_mean": ctm, "rt_mean": rtm,
                "e1": (cc.get("e1", 0)/n if n else None),
                "e2": (cc.get("e2", 0)/n if n else None),
                "conflict": (cc.get("conflict", 0)/n if n else None),
                "neither": (cc.get("neither", 0)/n if n else None),
                "none": (cc.get("none", 0)/n if n else None),
                "length_n": ln}
    return out

def doc_lr(rows, docs):
    doc = defaultdict(dict)
    excl = defaultdict(list)
    for d in docs:
        for f in FAMS:
            c = [x["_ct"] for x in rows if x["_doc"] == d and x["_fam"] == f and x["_edit"] == "contra"]
            a = [x["_ct"] for x in rows if x["_doc"] == d and x["_fam"] == f and x["_edit"] == "agree_a"]
            b = [x["_ct"] for x in rows if x["_doc"] == d and x["_fam"] == f and x["_edit"] == "agree_b"]
            muc = sum(c)/len(c) if c else None
            mua = sum(a)/len(a) if a else None
            mub = sum(b)/len(b) if b else None
            lr = None
            if muc is not None and mua is not None and mub is not None:
                if muc == 0 or mua == 0 or mub == 0 or (mua+mub) == 0:
                    excl[f].append(d)
                else:
                    lr = math.log(muc/((mua+mub)/2.0))
            else:
                excl[f].append(d)
            doc[d][f] = {"mu_c": muc, "mu_a": mua, "mu_b": mub, "LR": lr}
    return doc, excl

def theta_of(doc, docs):
    th = {}
    for f in FAMS:
        vals = [doc[d][f]["LR"] for d in docs if doc[d][f]["LR"] is not None]
        m, sd, n, lo, hi = ci_of(vals, Q95)
        th[f] = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo,
                 "ci95_hi": hi, "mult": (math.exp(m) if m is not None else None)}
    return th

EFFDEFS = {"E_C": ("C0V0", "C1V0"), "E_V": ("C0V0", "C0V1"),
           "A_VgC": ("C1V0", "C1V1"), "A_CgV": ("C0V1", "C1V1"),
           "E_D": ("C0V0", "D"), "D_spec": ("D", "C0V1"),
           "E_L": ("C0V0", "L")}

def effects_of(doc, docs):
    out = {}
    for name, (f1, f2) in EFFDEFS.items():
        per = {}
        for d in docs:
            a = doc[d][f1]["LR"]
            b = doc[d][f2]["LR"]
            per[d] = (a-b) if (a is not None and b is not None) else None
        vals = [v for v in per.values() if v is not None]
        m, sd, n, lo95, hi95 = ci_of(vals, Q95)
        _, _, _, lob6, hib6 = ci_of(vals, QB6)
        out[name] = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo95,
                     "ci95_hi": hi95, "cib6_lo": lob6, "cib6_hi": hib6,
                     "doc": per}
    return out

def shares_of(rows, docs):
    fdoc = defaultdict(dict)
    for d in docs:
        for f in TARGETED:
            sel = [r for r in rows if r["_doc"] == d and r["_fam"] == f and r["_edit"] == "contra"]
            if sel:
                fdoc[d][f] = sum(1 for r in sel if r["_fol"] is True)/len(sel)
            else:
                fdoc[d][f] = None
    F = {}
    for f in TARGETED:
        vals = [fdoc[d][f] for d in docs if fdoc[d][f] is not None]
        m, sd, n, lo, hi = ci_of(vals, Q95)
        F[f] = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo, "ci95_hi": hi}
    fd_vals = []
    for d in docs:
        a = fdoc[d].get("C0V1")
        b = fdoc[d].get("D")
        if a is not None and b is not None:
            fd_vals.append(a-b)
    m, sd, n, lo, hi = ci_of(fd_vals, Q95)
    Fd = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo, "ci95_hi": hi}
    u_vals = []
    for d in docs:
        lc = [r for r in rows if r["_doc"] == d and r["_fam"] == "L" and r["_edit"] == "contra"]
        la = [r for r in rows if r["_doc"] == d and r["_fam"] == "L" and r["_edit"] in ("agree_a", "agree_b")]
        if lc and la:
            sc = sum(1 for r in lc if r["_cls"] == "conflict")/len(lc)
            sa = sum(1 for r in la if r["_cls"] == "conflict")/len(la)
            u_vals.append(sc-sa)
    m, sd, n, lo, hi = ci_of(u_vals, Q95)
    U = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo, "ci95_hi": hi}
    return F, Fd, U, fdoc, u_vals

def solv_of(rows, docs):
    s = {}
    flag = []
    for d in docs:
        sel = [r for r in rows if r["_doc"] == d and r["_fam"] == "C0V0"
               and r["_edit"] in ("agree_a", "agree_b")]
        n = len(sel)
        acc = (sum(1 for r in sel if r["_cls"] == "e1")/n) if n else None
        s[d] = {"acc": acc, "n": n}
        if acc is not None and acc < 0.75:
            flag.append(d)
    return s, sorted(flag)

def v_manip(th):
    t = th.get("C0V0", {})
    lo, hi = t.get("ci95_lo"), t.get("ci95_hi")
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > M25:
        return "PASS"
    if hi < M25:
        return "FAIL"
    return "UNRESOLVED"

def v_gate(ci):
    lo, hi = ci.get("ci95_lo"), ci.get("ci95_hi")
    return (lo, hi)

def v_comply(F, fam, thr=0.80):
    c = F.get(fam, {})
    lo, hi = c.get("ci95_lo"), c.get("ci95_hi")
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > thr:
        return "PASS"
    if hi < thr:
        return "FAIL"
    return "UNRESOLVED"

def v_uptake(U):
    lo, hi = U.get("ci95_lo"), U.get("ci95_hi")
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > 0.20:
        return "PASS"
    if hi < 0.20:
        return "FAIL"
    return "UNRESOLVED"

def v_suff(eff, comply_v, manip_v):
    lo, hi = eff.get("cib6_lo"), eff.get("cib6_hi")
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if comply_v == "NOT_COMPUTABLE":
        return "NOT_COMPUTABLE"
    if manip_v != "PASS":
        return "NOT_LICENSED"
    if comply_v == "FAIL":
        return "GATE_FAIL"
    if comply_v == "UNRESOLVED":
        return "GATE_UNRESOLVED"
    if lo > M25:
        return "HOLDS"
    if hi < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def v_subst(effs, comps, manip_v):
    need = [effs.get(k, {}) for k in ("A_VgC", "A_CgV")]
    if any(x.get("cib6_lo") is None or x.get("cib6_hi") is None for x in need):
        return "NOT_COMPUTABLE"
    if any(v == "NOT_COMPUTABLE" for v in comps.values()):
        return "NOT_COMPUTABLE"
    if manip_v != "PASS":
        return "NOT_LICENSED"
    vals = [comps.get(f) for f in ("C1V0", "C0V1", "C1V1")]
    if any(v == "FAIL" for v in vals):
        return "GATE_FAIL"
    if any(v != "PASS" for v in vals):
        return "GATE_UNRESOLVED"
    a = effs["A_VgC"]
    b = effs["A_CgV"]
    holds = (a["cib6_lo"] > -M25 and a["cib6_hi"] < M25
             and b["cib6_lo"] > -M25 and b["cib6_hi"] < M25)
    if holds:
        return "HOLDS"
    fals = (a["cib6_hi"] <= -M25 or a["cib6_lo"] >= M25
            or b["cib6_hi"] <= -M25 or b["cib6_lo"] >= M25)
    if fals:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def v_spec(effs, comps, Fd, manip_v):
    d = effs.get("D_spec", {})
    if d.get("cib6_lo") is None or d.get("cib6_hi") is None:
        return "NOT_COMPUTABLE"
    if Fd.get("ci95_lo") is None or Fd.get("ci95_hi") is None:
        return "NOT_COMPUTABLE"
    if comps.get("D") == "NOT_COMPUTABLE" or comps.get("C0V1") == "NOT_COMPUTABLE":
        return "NOT_COMPUTABLE"
    if manip_v != "PASS":
        return "NOT_LICENSED"
    pre = (comps.get("D") == "PASS" and comps.get("C0V1") == "PASS"
           and Fd["ci95_lo"] > -0.05 and Fd["ci95_hi"] < 0.05)
    if not pre:
        return "UNTESTED_UPTAKE"
    if d["cib6_lo"] > M25:
        return "HOLDS"
    if d["cib6_hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def v_commit(effs, up_v, manip_v):
    e = effs.get("E_L", {})
    if e.get("cib6_lo") is None or e.get("cib6_hi") is None:
        return "NOT_COMPUTABLE"
    if up_v == "NOT_COMPUTABLE":
        return "NOT_COMPUTABLE"
    if manip_v != "PASS":
        return "NOT_LICENSED"
    if up_v == "FAIL":
        return "GATE_FAIL"
    if up_v != "PASS":
        return "GATE_UNRESOLVED"
    if e["cib6_lo"] > M25:
        return "SUPPORTED"
    if e["cib6_hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

VNAMES = ["manip", "comply.C1V0", "comply.C0V1", "comply.C1V1",
          "comply.D", "suff_C", "suff_V", "subst", "spec",
          "uptake", "commit"]

def verdict_set(th, F, Fd, U, effs):
    manip = v_manip(th)
    comps = {f: v_comply(F, f) for f in ("C1V0", "C0V1", "C1V1", "D")}
    up = v_uptake(U)
    out = {"manip": manip, "uptake": up}
    for f in ("C1V0", "C0V1", "C1V1", "D"):
        out["comply."+f] = comps[f]
    out["suff_C"] = v_suff(effs["E_C"], comps["C1V0"], manip)
    out["suff_V"] = v_suff(effs["E_V"], comps["C0V1"], manip)
    out["subst"] = v_subst(effs, comps, manip)
    out["spec"] = v_spec(effs, comps, Fd, manip)
    out["commit"] = v_commit(effs, up, manip)
    return out

def subset_stats(rows, docs):
    doc, excl = doc_lr(rows, docs)
    th = theta_of(doc, docs)
    effs = effects_of(doc, docs)
    F, Fd, U, fdoc, _ = shares_of(rows, docs)
    vs = verdict_set(th, F, Fd, U, effs)
    ab = {}
    for f in FAMS:
        vals = []
        for d in docs:
            a = doc[d][f]
            if a["mu_c"] is not None and a["mu_a"] is not None and a["mu_b"] is not None:
                vals.append(a["mu_c"]-(a["mu_a"]+a["mu_b"])/2.0)
        m, sd, n, lo, hi = ci_of(vals, Q95)
        ab[f] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi}
    return doc, excl, th, effs, F, Fd, U, vs, ab

def main():
    run_unit_cases()
    files, headers, rows, dups, docs = load_all()
    assert len(docs) == 32, "docs=%d" % len(docs)
    for sh in SHARDS:
        f = files[sh]
        assert f["rows"] == 2304 and f["unique"] == 2304, "shard %s %s" % (sh, f)
        assert (f["done_rows"] is None and f["done_keys"] is None) or (f["done_rows"] == 2304 and f["done_keys"] == 1152), "DONE %s" % sh
    assert len(rows) == 9216, "total unique %d" % len(rows)
    enrich(rows)
    inc = check_incomplete(rows, docs)
    if inc:
        print("INCOMPLETE %s" % inc)
    assert not inc, "INCOMPLETE rule fired"
    cells = cell_leaves(rows, docs)
    doc, excl, th, effs, F, Fd, U, vP, ab = subset_stats(rows, docs)
    solv, flagged = solv_of(rows, docs)
    sens_docs = [d for d in docs if d not in set(flagged)]
    unsolv = len(sens_docs) < 24
    if unsolv:
        vS = {k: "NOT_COMPUTABLE" for k in VNAMES}
        thS, effsS, FS, FdS, US, abS = th, effs, F, Fd, U, ab
        docS = doc
    else:
        sres = subset_stats(rows, sens_docs)
        docS = sres[0]
        thS = sres[2]
        effsS = sres[3]
        FS = sres[4]
        FdS = sres[5]
        US = sres[6]
        vSfull = sres[7]
        abS = sres[8]
        vS = {k: vSfull[k] for k in VNAMES}
    unstable = [k for k in VNAMES if vP.get(k) != vS.get(k)]
    claimable = [] if unsolv else [k for k in VNAMES if k not in unstable]
    tot = sum(r["_ct"] for r in rows)
    rf = {}
    for f in FAMS:
        for e in EDITS:
            sel = [r for r in rows if r["_fam"] == f and r["_edit"] == e]
            n = len(sel)
            cc = Counter(r.get("follows") for r in sel)
            rf["%s.%s" % (f, e)] = {k: (cc.get(k, 0)/n if n else None)
                                    for k in ("gov", "alt", "conflict", "neither", "none")}
    cap = {}
    noa = {}
    for f in FAMS:
        sel = [r for r in rows if r["_fam"] == f and r["_edit"] == "contra"]
        n = len(sel)
        ln = sum(r["_len"] for r in sel)
        cap[f] = {"length_n": ln, "n": n, "share": (ln/n if n else None)}
        noa[f] = sum(1 for r in sel if r.get("answer_raw") is None)
    h0 = headers["shard1"]
    extra = {"cap": {f: {"contra": cap[f]} for f in FAMS},
             "cap_flag_C0V0": bool(cap["C0V0"]["share"] is not None and cap["C0V0"]["share"] > 0.05),
             "noanswer": {f: {"contra": noa[f]} for f in FAMS},
             "header": {"model": h0.get("model"), "sampling": h0.get("sampling_used"),
                        "max_tokens": h0.get("max_tokens"), "runner_sha": h0.get("runner_sha")}}
    if extra["header"]["runner_sha"] is None:
        extra["header"]["runner_sha"] = None
    ncell = {f: {e: cells["%s.%s" % (f, e)] for e in EDITS} for f in FAMS}
    nrf = {f: {e: rf["%s.%s" % (f, e)] for e in EDITS} for f in FAMS}
    def nest_v(v):
        o = {"manip": v["manip"], "uptake": v["uptake"],
             "comply": {f: v["comply."+f] for f in ("C1V0", "C0V1", "C1V1", "D")},
             "suff_C": v["suff_C"], "suff_V": v["suff_V"],
             "subst": v["subst"], "spec": v["spec"], "commit": v["commit"]}
        return o
    neff = {k: {"mean": effs[k]["mean"], "sd": effs[k]["sd"], "n": effs[k]["n"],
                "ci95_lo": effs[k]["ci95_lo"], "ci95_hi": effs[k]["ci95_hi"],
                "cib6_lo": effs[k]["cib6_lo"], "cib6_hi": effs[k]["cib6_hi"],
                "doc": effs[k]["doc"]} for k in effs}
    neffS = {k: {"mean": effsS[k]["mean"], "sd": effsS[k]["sd"], "n": effsS[k]["n"],
                 "ci95_lo": effsS[k]["ci95_lo"], "ci95_hi": effsS[k]["ci95_hi"],
                 "cib6_lo": effsS[k]["cib6_lo"], "cib6_hi": effsS[k]["cib6_hi"],
                 "doc": effsS[k]["doc"]} for k in effsS}
    keys = {"files": files, "dups": dups, "incomplete": inc,
            "cell": ncell, "doc": {d: doc[d] for d in docs},
            "theta": th, "effect": neff,
            "share": {"F": F, "F_diff": Fd, "U": U},
            "solv": {**solv, "flagged": flagged},
            "verdict": {"PRIMARY": nest_v(vP), "SENS": nest_v(vS),
                        "unstable": unstable,
                        "unsolvable_corpus": bool(unsolv), "claimable": claimable},
            "abs_tax": ab, "total_tokens": tot, "runner_follows": nrf,
            "extra": extra,
            "theta_SENS": thS, "share_SENS": {"F": FS, "F_diff": FdS, "U": US},
            "effect_SENS": neffS,
            "excluded_LR_zero": {k: sorted(v) for k, v in excl.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"keys_A.json").write_text(json.dumps(keys, indent=1))
    print("wrote keys_A.json n=%d flagged=%s unsolv=%s" % (len(docs), flagged, unsolv))
    print("PRIMARY", vP)
    print("SENS", vS, "unstable", unstable)

if __name__ == "__main__":
    main()
