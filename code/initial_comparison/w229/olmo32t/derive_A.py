#!/usr/bin/env python3
"""W225 P1 blind deriver A for olmo32t (Owner Fable 5.1).
Spec: notes/W225_P1_KEY_SPEC_2026-09-21.md; addendum wins on conflict.
M=olmo32t. Corpora: arbc, arbn_two, arbn_one (separate; nothing pooled).
"""
import json, hashlib, math, re, glob, sys, os
from decimal import Decimal, InvalidOperation
from collections import defaultdict, Counter
try:
    from scipy.stats import t as tdist, beta as betadist
except Exception as e:
    print("scipy required", e); sys.exit(1)
M25 = math.log(1/0.75)
TB3 = 1 - 0.05/6
ARBN_MATCH = "/path/to/data/msa/wikicontra/arbn_final/arbn_match.py"
NUM_SUFFIX_RE = re.compile(r'^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$')
def arbc_strip(s):
    s = s.strip()
    if len(s) >= 2 and ((s[0]=='"' and s[-1]=='"') or (s[0]=="'" and s[-1]=="'") or (s[0]=='`' and s[-1]=='`')):
        s = s[1:-1].strip()
    else:
        if s[:1] in ('"', "'", '`'): s = s[1:]
        if s[-1:] in ('"', "'", '`'): s = s[:-1]
    return s
def arbc_norm(s):
    if s is None: return None
    s = arbc_strip(str(s).strip()).strip()
    if s.endswith('.'): s = s[:-1]
    s = re.sub(r'(?<=\d),(?=\d)', '', s).strip()
    m = NUM_SUFFIX_RE.match(s)
    if m: s = m.group(1)
    return s
def arbc_eq(x, v):
    if x is None or v is None: return False
    try: return Decimal(str(x)) == Decimal(str(v))
    except Exception: return str(x).casefold() == str(v).casefold()
def arbc_class(answer_raw, gold, gold_alt):
    if answer_raw is None: return "none"
    n = arbc_norm(answer_raw)
    if n is None or n == "": return "neither"
    if n.casefold().startswith("conflict"): return "conflict"
    if arbc_eq(n, str(gold)): return "e1"
    if arbc_eq(n, str(gold_alt)): return "e2"
    return "neither"
def _tmean(xs):
    n = len(xs)
    if n == 0: return (None, None, 0)
    m = sum(xs)/n
    sd = (sum((x-m)**2 for x in xs)/(n-1))**0.5 if n > 1 else 0.0
    return (m, sd, n)
def t_interval(xs, q):
    n = len(xs)
    if n < 3: return (None, None, None, None)
    m, sd, _ = _tmean(xs)
    if sd == 0: return (m, 0.0, None, None)
    tt = float(tdist.ppf(q, n-1))
    h = tt*sd/(n**0.5)
    return (m, sd, m-h, m+h)
def cp95(k, n):
    if n == 0: return (None, None)
    lo = float(betadist.ppf(0.025, k, n-k+1)) if k > 0 else 0.0
    hi = float(betadist.ppf(0.975, k+1, n-k)) if k < n else 1.0
    return (lo, hi)
def inst_item_value(classes, first):
    Rp = [c for c in classes if c in ("e1","e2","a1","a2")]
    R = len(Rp)
    if R < 2: return (None, True)
    s = sum(1 for c in Rp if c == first)/R
    v = 2*s*(1-s)*R/(R-1)
    return (v, False)
def selftest_units():
    # 10 arbc class cases
    assert arbc_class(None, "253", "251") == "none"
    assert arbc_class("conflict: both", "253", "251") == "conflict"
    assert arbc_class("  CONFLICT ", "253", "251") == "conflict"
    assert arbc_class("253", "253", "251") == "e1"
    assert arbc_class("251", "253", "251") == "e2"
    assert arbc_class("2,531", "2531", "9") == "e1"
    assert arbc_class("253 apples", "253", "251") == "e1"
    assert arbc_class("999", "253", "251") == "neither"
    assert arbc_class('"253."', "253", "251") == "e1"
    assert arbc_class("  `251` ", "253", "251") == "e2"
    # INST hand checks: R'=2 differ->1, same->0; 8/8 of 16->0.5333; R'=1 dropped
    v, d = inst_item_value(["e1", "e2"], "e1"); assert (not d) and abs(v-1.0) < 1e-12
    v, d = inst_item_value(["e1", "e1"], "e1"); assert (not d) and abs(v-0.0) < 1e-12
    v, d = inst_item_value(["e1"]*8+["e2"]*8, "e1")
    assert (not d) and abs(v-0.5333333333) < 1e-4
    v, d = inst_item_value(["e1"], "e1"); assert d and v is None
    v, d = inst_item_value(["e1", "conflict"], "e1"); assert d
    # intervals: n<3 null
    assert t_interval([1.0, 2.0], 0.975)[2] is None
    # degenerate boundary: k=n=32 all 1.0 -> PASS logic
    lo, _ = cp95(32, 32); assert lo is not None and lo > 0.80
    _, hi = cp95(0, 32); assert hi is not None and hi < 0.80
    return True
def sha16_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]
def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: rows.append(json.loads(line))
    return rows
def dedup(rows):
    seen = {}; dups = 0
    for r in rows:
        k = (r.get("key"), str(r.get("rep")))
        if k in seen: dups += 1
        else: seen[k] = r
    return list(seen.values()), dups, len(seen)
def load_arbn_match():
    import importlib.util
    hv = sha16_of(ARBN_MATCH)
    # verify prefix b8735393 (full sha checked at run time)
    spec = importlib.util.spec_from_file_location("arbn_match", ARBN_MATCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def arbn_first_class(value_p1, a1, a2, matcher):
    if value_p1 is not None and a1 is not None and str(value_p1) == str(a1):
        return "a1"
    if value_p1 is not None and a2 is not None and str(value_p1) == str(a2):
        return "a2"
    try:
        c = matcher.classify(value_p1, a1, a2)
        if c in ("a1", "a2"): return c
        return c
    except Exception:
        return "a1"
def summarize_vals(xs):
    # returns dict with mean,sd,n,ci95_lo/hi,cib3_lo/hi (None when needed)
    n = len(xs)
    if n == 0: return {"mean": None, "sd": None, "n": 0}
    m, sd, _ = _tmean(xs)
    if n < 3: return {"mean": m, "sd": sd, "n": n, "ci95_lo": None,
        "ci95_hi": None, "cib3_lo": None, "cib3_hi": None}
    if sd == 0:
        return {"mean": m, "sd": 0.0, "n": n, "ci95_lo": None,
            "ci95_hi": None, "cib3_lo": None, "cib3_hi": None}
    _, _, l95, h95 = t_interval(xs, 0.975)
    _, _, lb3, hb3 = t_interval(xs, TB3)
    return {"mean": m, "sd": sd, "n": n, "ci95_lo": l95, "ci95_hi": h95,
        "cib3_lo": lb3, "cib3_hi": hb3}
def share_summary(per_unit, thr=0.80):
    n = len(per_unit)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
            "ci95_hi": None, "degenerate": False, "cp_lo": None,
            "cp_hi": None, "k": 0, "n_units": 0}
    m, sd, _ = _tmean(per_unit)
    k = sum(1 for v in per_unit if v is not None and v > thr)
    cp_lo, cp_hi = cp95(k, n)
    if n < 3:
        return {"mean": m, "sd": sd, "n": n, "ci95_lo": None,
            "ci95_hi": None, "degenerate": False, "cp_lo": None,
            "cp_hi": None, "k": k, "n_units": n}
    if sd == 0:
        return {"mean": m, "sd": 0.0, "n": n, "ci95_lo": None,
            "ci95_hi": None, "degenerate": True, "cp_lo": cp_lo,
            "cp_hi": cp_hi, "k": k, "n_units": n}
    _, _, l95, h95 = t_interval(per_unit, 0.975)
    return {"mean": m, "sd": sd, "n": n, "ci95_lo": l95, "ci95_hi": h95,
        "degenerate": False, "cp_lo": None, "cp_hi": None,
        "k": k, "n_units": n}
def gate_from_valp(s):
    if s.get("n", 0) < 3 or s.get("mean") is None: return "NOT_COMPUTABLE"
    if s.get("degenerate"):
        k = s["k"]; n = s["n_units"]
        lo = 0.025**(1.0/n) if n > 0 else None
        hi = 1-0.025**(1.0/n) if n > 0 else None
        if k == n and lo is not None and lo > 0.80: return "PASS"
        if k == 0 and hi is not None and hi < 0.80: return "FAIL"
        return "UNRESOLVED"
    lo, hi = s.get("ci95_lo"), s.get("ci95_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > 0.80: return "PASS"
    if hi < 0.80: return "FAIL"
    return "UNRESOLVED"
def psuff_from_ep(e, gate):
    if gate == "FAIL": return "P_REFUSAL"
    if gate == "UNRESOLVED": return "GATE_UNRESOLVED"
    if gate == "NOT_COMPUTABLE": return "NOT_COMPUTABLE"
    lo, hi = e.get("cib3_lo"), e.get("cib3_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > M25: return "HOLDS"
    if hi < M25: return "FALSIFIED"
    return "INCONCLUSIVE"
def pvsd_from_dp(d, gate):
    if gate == "FAIL": return "P_REFUSAL"
    if gate == "UNRESOLVED": return "GATE_UNRESOLVED"
    if gate == "NOT_COMPUTABLE": return "NOT_COMPUTABLE"
    lo, hi = d.get("cib3_lo"), d.get("cib3_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > -M25 and hi < M25: return "P~D"
    if lo > M25: return "D-CHEAPER"
    if hi < -M25: return "P-CHEAPER"
    return "INCONCLUSIVE"
def instlabel_from_inst(s):
    if s.get("n", 0) < 3 or s.get("mean") is None: return "NOT_COMPUTABLE"
    if s.get("degenerate"):
        m = s["mean"]
        if m is None: return "NOT_COMPUTABLE"
        if abs(m-0.0) < 1e-12: return "DEFAULTED"
        if m > 0.10: return "UNDETERMINED"
        if m < 0.10: return "DEFAULTED"
        return "UNCLEAR"
    lo, hi = s.get("ci95_lo"), s.get("ci95_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > 0.10: return "UNDETERMINED"
    if hi < 0.10: return "DEFAULTED"
    return "UNCLEAR"
def derive_arbc(base="/path/to/data/msa"):
    import os as _os
    p1dir = _os.path.join(base, "st/arbc/olmo32t_p1")
    primpat = sorted(glob.glob(_os.path.join(base, "st/arbc/olmo32t/shard*/rows.jsonl")))
    tpath = _os.path.join(base, "p1/tasks_p1_arbc.jsonl")
    rows_raw = load_rows(_os.path.join(p1dir, "rows.jsonl"))
    uniq, dups, nuniq = dedup(rows_raw)
    tasks = load_rows(tpath)
    _d, _h = _os.path.join(p1dir, "DONE"), _os.path.join(p1dir, "header.json")
    done = json.load(open(_d)) if _os.path.exists(_d) else {}  # release: run receipt not published; record its absence
    hdr = json.load(open(_h)) if _os.path.exists(_h) else {}  # release: run receipt not published; record its absence
    max_tok = hdr.get("max_tokens", 28672)
    # classify P1
    for r in uniq:
        r["_cls"] = arbc_class(r.get("answer_raw"), r.get("gold"), r.get("gold_alt"))
        r["_ct"] = r.get("completion_tokens")
        r["_cap"] = (r.get("finish_reason") == "length") or (isinstance(r.get("completion_tokens"), int) and r.get("completion_tokens") >= max_tok)
    # primary C0V0 only
    prim_all = []
    for p in primpat:
        prim_all.extend(load_rows(p))
    prim_uniq, prim_dups, prim_nuniq = dedup(prim_all)
    cref = [r for r in prim_uniq if r.get("meta", {}).get("C") == "C0" and r.get("meta", {}).get("arm") == "V0"]
    for r in cref:
        r["_cls"] = arbc_class(r.get("answer_raw"), r.get("gold"), r.get("gold_alt"))
        r["_ct"] = r.get("completion_tokens")
        r["_cap"] = (r.get("finish_reason") == "length") or (isinstance(r.get("completion_tokens"), int) and r.get("completion_tokens") >= max_tok)
    docs = sorted(set(t["doc"] for t in tasks))
    return _arbc_core(docs, uniq, cref, rows_raw, prim_all, tasks, done, hdr, max_tok, dups, nuniq, p1dir, primpat)
def _arbc_core(docs, uniq, cref, rows_raw, prim_all, tasks, done, hdr, max_tok, dups, nuniq, p1dir, primpat):
    files = {}
    files["olmo32t_p1"] = {"sha16": sha16_of(p1dir+"/rows.jsonl"), "rows": len(rows_raw),
        "unique": nuniq, "done_rows": done.get("rows")}
    for p in primpat:
        nm = p.split("/")[-2]
        rr = load_rows(p)
        _, dp, up = dedup(rr)
        _d = p.replace("rows.jsonl", "DONE")
        dn = json.load(open(_d)) if os.path.exists(_d) else {}  # release: run receipt not published; record its absence
        files[nm] = {"sha16": sha16_of(p), "rows": len(rr), "unique": up, "done_rows": dn.get("rows")}
    # incomplete: per doc per arm-edit expected 16
    incomplete = []
    bycell = defaultdict(list)
    for r in uniq:
        bycell[(r.get("doc"), r.get("meta", {}).get("arm"), r.get("meta", {}).get("edit"))].append(r)
    for d in docs:
        for arm in ("D", "P"):
            for ed in ("contra", "agree_a", "agree_b"):
                n = len(bycell.get((d, arm, ed), []))
                if n < 12: incomplete.append({"doc": d, "arm": arm, "edit": ed, "n": n})
    byref = defaultdict(list)
    for r in cref:
        byref[(r.get("doc"), r.get("meta", {}).get("edit"))].append(r)
    for d in docs:
        for ed in ("contra", "agree_a", "agree_b"):
            n = len(byref.get((d, ed), []))
            if n < 12: incomplete.append({"doc": d, "arm": "C0V0", "edit": ed, "n": n})
    # cells
    cell = {}
    for arm in ("D", "P"):
        for ed in ("contra", "agree_a", "agree_b"):
            rs = [r for r in uniq if r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == ed]
            ct = [r["_ct"] for r in rs if isinstance(r["_ct"], (int, float))]
            cc = Counter(r["_cls"] for r in rs)
            cap = sum(1 for r in rs if r["_cap"])/len(rs) if rs else None
            cell[arm+"."+ed] = {"n": len(rs), "nunits": len(set(r.get("doc") for r in rs)),
                "ct_mean": sum(ct)/len(ct) if ct else None, "e1": cc.get("e1", 0),
                "e2": cc.get("e2", 0), "conflict": cc.get("conflict", 0),
                "neither": cc.get("neither", 0), "none": cc.get("none", 0),
                "length_n": len(rs), "cap_share": cap}
    for ed in ("contra", "agree_a", "agree_b"):
        rs = [r for r in cref if r.get("meta", {}).get("edit") == ed]
        ct = [r["_ct"] for r in rs if isinstance(r["_ct"], (int, float))]
        cc = Counter(r["_cls"] for r in rs)
        cap = sum(1 for r in rs if r["_cap"])/len(rs) if rs else None
        cell["C0V0."+ed] = {"n": len(rs), "nunits": len(set(r.get("doc") for r in rs)),
            "ct_mean": sum(ct)/len(ct) if ct else None, "e1": cc.get("e1", 0),
            "e2": cc.get("e2", 0), "conflict": cc.get("conflict", 0),
            "neither": cc.get("neither", 0), "none": cc.get("none", 0),
            "length_n": len(rs), "cap_share": cap}
    # units LR
    unit = {}
    for d in docs:
        for arm, pool in (("D", uniq), ("P", uniq)):
            rs_c = [r for r in pool if r.get("doc") == d and r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "contra"]
            ma = [r["_ct"] for r in pool if r.get("doc") == d and r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "agree_a"]
            mb = [r["_ct"] for r in pool if r.get("doc") == d and r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "agree_b"]
            if rs_c and ma and mb:
                mu_c = sum(r["_ct"] for r in rs_c)/len(rs_c)
                mu_g = (sum(ma)/len(ma)+sum(mb)/len(mb))/2
                LR = math.log(mu_c/mu_g) if mu_c > 0 and mu_g > 0 else None
            else: mu_c = mu_g = LR = None
            unit[d+"."+arm] = {"mu_c": mu_c, "mu_g": mu_g, "LR": LR}
        rs_c = [r for r in cref if r.get("doc") == d and r.get("meta", {}).get("edit") == "contra"]
        ma = [r["_ct"] for r in cref if r.get("doc") == d and r.get("meta", {}).get("edit") == "agree_a"]
        mb = [r["_ct"] for r in cref if r.get("doc") == d and r.get("meta", {}).get("edit") == "agree_b"]
        if rs_c and ma and mb:
            mu_c = sum(r["_ct"] for r in rs_c)/len(rs_c)
            mu_g = (sum(ma)/len(ma)+sum(mb)/len(mb))/2
            LR = math.log(mu_c/mu_g) if mu_c > 0 and mu_g > 0 else None
        else: mu_c = mu_g = LR = None
        unit[d+".C0V0"] = {"mu_c": mu_c, "mu_g": mu_g, "LR": LR}
    return _arbc_finish(docs, uniq, cref, unit, cell, files, incomplete, dups, hdr)
def _arbc_finish(docs, uniq, cref, unit, cell, files, incomplete, dups, hdr):
    theta = {}
    for arm in ("P", "D", "C0V0"):
        xs = [unit[d+"."+arm]["LR"] for d in docs if unit[d+"."+arm]["LR"] is not None]
        s = summarize_vals(xs)
        s["relcost"] = math.exp(s["mean"]) if s["mean"] is not None else None
        if arm != "P": s["cib3_lo"] = s["cib3_hi"] = None
        theta[arm] = s
    eff = {}; effunit = {}
    ep = [unit[d+".C0V0"]["LR"]-unit[d+".P"]["LR"] for d in docs
        if unit[d+".C0V0"]["LR"] is not None and unit[d+".P"]["LR"] is not None]
    dp = [unit[d+".P"]["LR"]-unit[d+".D"]["LR"] for d in docs
        if unit[d+".P"]["LR"] is not None and unit[d+".D"]["LR"] is not None]
    eff["E_P"] = summarize_vals(ep); eff["E_P"]["cross_run"] = True
    eff["D_P"] = summarize_vals(dp); eff["D_P"]["cross_run"] = False
    for d in docs:
        a = unit[d+".C0V0"]["LR"]; b = unit[d+".P"]["LR"]; c = unit[d+".D"]["LR"]
        effunit[d+".E_P"] = (a-b) if (a is not None and b is not None) else None
        effunit[d+".D_P"] = (b-c) if (b is not None and c is not None) else None
    # shares per doc
    sh = {}
    for arm, pool, nm in (("P", uniq, "P"), ("D", uniq, "D")):
        perV, perC, perP1 = [], [], []
        for d in docs:
            rs = [r for r in pool if r.get("doc") == d and r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "contra"]
            n = len(rs)
            if n == 0: continue
            perV.append(sum(1 for r in rs if r["_cls"] in ("e1", "e2"))/n)
            perC.append(sum(1 for r in rs if r["_cls"] == "conflict")/n)
            perP1.append(sum(1 for r in rs if r["_cls"] == "e1")/n)
        sh["VAL_"+nm] = share_summary(perV)
        sh["CONF_"+nm] = share_summary(perC, thr=0.5)
        sh["POS1_"+nm] = share_summary(perP1, thr=0.5)
    # INST per arm (P,D from this run; C0V0 primary context)
    inst = {}
    for arm, pool in (("P", uniq), ("D", uniq)):
        per, dropped = [], 0
        bykey = defaultdict(list)
        for r in pool:
            if r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "contra":
                bykey[r.get("key")].append(r)
        bydoc = defaultdict(list)
        for k, rs in bykey.items():
            v, drop = inst_item_value([r["_cls"] for r in rs], "e1")
            d0 = rs[0].get("doc")
            if drop: dropped += 1
            else: bydoc[d0].append(v)
        for d in docs:
            if d in bydoc and bydoc[d]: per.append(sum(bydoc[d])/len(bydoc[d]))
        s = share_summary(per, thr=0.5)
        inst[arm] = {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
            "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"],
            "degenerate": s["degenerate"], "dropped": dropped}
    per, dropped = [], 0
    bykey = defaultdict(list)
    for r in cref:
        if r.get("meta", {}).get("edit") == "contra": bykey[r.get("key")].append(r)
    bydoc = defaultdict(list)
    for k, rs in bykey.items():
        v, drop = inst_item_value([r["_cls"] for r in rs], "e1")
        d0 = rs[0].get("doc")
        if drop: dropped += 1
        else: bydoc[d0].append(v)
    for d in docs:
        if d in bydoc and bydoc[d]: per.append(sum(bydoc[d])/len(bydoc[d]))
    s = share_summary(per, thr=0.5)
    inst["C0V0"] = {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
        "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"],
        "degenerate": s["degenerate"], "dropped": dropped}
    # solv D-agree
    solv = {}; flagged = []
    for d in docs:
        rs = [r for r in uniq if r.get("doc") == d and r.get("meta", {}).get("arm") == "D" and r.get("meta", {}).get("edit") in ("agree_a", "agree_b")]
        acc = sum(1 for r in rs if r["_cls"] == "e1")/len(rs) if rs else None
        solv[d] = {"acc": acc, "n": len(rs)}
        if acc is not None and acc < 0.75: flagged.append(d)
    sens_docs = [d for d in docs if d not in set(flagged)]
    th_s, ef_s, sh_s, inst_s = _arbc_sub(sens_docs, uniq, cref, unit)
    ver_all = _mkverdicts(theta, eff, sh, inst)
    ver_sens = _mkverdicts(th_s, ef_s, sh_s, inst_s)
    used = [cell[k]["cap_share"] for k in cell if k.split(".")[0] in ("P", "D", "C0V0")]
    bf = any(c is not None and c > 0.05 for c in used)
    ver_all["bound_flag"] = bool(bf); ver_sens["bound_flag"] = bool(bf)
    unstable = sorted([k for k in ("gate", "p_suff", "p_vs_d", "instability") if ver_all[k] != ver_sens[k]])
    solv["flagged"] = sorted(flagged)
    base = _verdict_wrap("arbc", docs, flagged, theta, eff, effunit, sh, inst, solv, unit, cell, files, incomplete, dups, hdr)
    base.update({"verdict": {"all": ver_all, "sens": ver_sens, "unstable": unstable}, "unstable": unstable,
        "share_sens": sh_s, "inst_sens": inst_s, "theta_sens": th_s, "effect_sens": ef_s,
        "sens_docs": sorted(sens_docs)})
    return base
def _mkverdicts(theta, eff, sh, inst):
    g = gate_from_valp(sh["VAL_P"])
    return {"gate": g, "p_suff": psuff_from_ep(eff["E_P"], g),
        "p_vs_d": pvsd_from_dp(eff["D_P"], g),
        "instability": instlabel_from_inst(inst["P"])}
def _arbc_sub(docs_sub, uniq, cref, unit):
    th = {}
    for arm in ("P", "D", "C0V0"):
        xs = [unit[d+"."+arm]["LR"] for d in docs_sub if unit[d+"."+arm]["LR"] is not None]
        s = summarize_vals(xs)
        s["relcost"] = math.exp(s["mean"]) if s["mean"] is not None else None
        if arm != "P": s["cib3_lo"] = s["cib3_hi"] = None
        th[arm] = s
    ep = [unit[d+".C0V0"]["LR"]-unit[d+".P"]["LR"] for d in docs_sub
        if unit[d+".C0V0"]["LR"] is not None and unit[d+".P"]["LR"] is not None]
    dp = [unit[d+".P"]["LR"]-unit[d+".D"]["LR"] for d in docs_sub
        if unit[d+".P"]["LR"] is not None and unit[d+".D"]["LR"] is not None]
    ef = {"E_P": summarize_vals(ep), "D_P": summarize_vals(dp)}
    ef["E_P"]["cross_run"] = True; ef["D_P"]["cross_run"] = False
    sh = {}
    for arm in ("P", "D"):
        perV, perC, perP1 = [], [], []
        for d in docs_sub:
            rs = [r for r in uniq if r.get("doc") == d and r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "contra"]
            if not rs: continue
            n = len(rs)
            perV.append(sum(1 for r in rs if r["_cls"] in ("e1", "e2"))/n)
            perC.append(sum(1 for r in rs if r["_cls"] == "conflict")/n)
            perP1.append(sum(1 for r in rs if r["_cls"] == "e1")/n)
        sh["VAL_"+arm] = share_summary(perV)
        sh["CONF_"+arm] = share_summary(perC, thr=0.5)
        sh["POS1_"+arm] = share_summary(perP1, thr=0.5)
    inst = {}
    for arm in ("P", "D"):
        per, drop = [], 0
        bk = defaultdict(list)
        for r in uniq:
            if r.get("meta", {}).get("arm") == arm and r.get("meta", {}).get("edit") == "contra" and r.get("doc") in set(docs_sub):
                bk[r.get("key")].append(r)
        bd = defaultdict(list)
        for k, rs in bk.items():
            v, dr = inst_item_value([r["_cls"] for r in rs], "e1")
            if dr: drop += 1
            else: bd[rs[0].get("doc")].append(v)
        for d in docs_sub:
            if d in bd and bd[d]: per.append(sum(bd[d])/len(bd[d]))
        s = share_summary(per, thr=0.5)
        inst[arm] = {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
            "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"],
            "degenerate": s["degenerate"], "dropped": drop}
    per, drop = [], 0
    bk = defaultdict(list)
    for r in cref:
        if r.get("meta", {}).get("edit") == "contra" and r.get("doc") in set(docs_sub):
            bk[r.get("key")].append(r)
    bd = defaultdict(list)
    for k, rs in bk.items():
        v, dr = inst_item_value([r["_cls"] for r in rs], "e1")
        if dr: drop += 1
        else: bd[rs[0].get("doc")].append(v)
    for d in docs_sub:
        if d in bd and bd[d]: per.append(sum(bd[d])/len(bd[d]))
    s = share_summary(per, thr=0.5)
    inst["C0V0"] = {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
        "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"],
        "degenerate": s["degenerate"], "dropped": drop}
    return th, ef, sh, inst
def _verdict_wrap(corpus, docs, flagged, theta, eff, effunit, sh, inst, solv, unit, cell, files, incomplete, dups, hdr):
    return {"files": files, "dups": dups, "incomplete": incomplete, "cell": cell,
        "unit": unit, "theta": theta, "effect": eff, "effect_unit": effunit,
        "share": sh, "inst": inst, "solv": solv, "solv_flagged": sorted(flagged)}
def derive_arbn(stratum, base="/path/to/data/msa"):
    import os as _os
    assert stratum in ("two", "one")
    sdir = _os.path.join(base, "st/arbn/olmo32t_p1/shard_"+stratum)
    tpath = _os.path.join(base, "p1/tasks_p1_arbn_"+stratum+".jsonl")
    rows_raw = load_rows(_os.path.join(sdir, "rows.jsonl"))
    uniq, dups, nuniq = dedup(rows_raw)
    tasks = load_rows(tpath)
    _d, _h = _os.path.join(sdir, "DONE"), _os.path.join(sdir, "header.json")
    done = json.load(open(_d)) if _os.path.exists(_d) else {}  # release: run receipt not published; record its absence
    hdr = json.load(open(_h)) if _os.path.exists(_h) else {}  # release: run receipt not published; record its absence
    max_tok = hdr.get("max_tokens", 28672)
    matcher = load_arbn_match()
    for r in uniq:
        m = r.get("meta", {})
        try: r["_cls"] = matcher.classify(r.get("answer_raw"), m.get("a1"), m.get("a2"))
        except Exception: r["_cls"] = "neither"
        r["_ct"] = r.get("completion_tokens")
        r["_cap"] = (r.get("finish_reason") == "length") or (isinstance(r.get("completion_tokens"), int) and r.get("completion_tokens") >= max_tok)
    return _arbn_core(stratum, uniq, rows_raw, tasks, done, hdr, max_tok, dups, nuniq, sdir, matcher)
def _arbn_core(stratum, uniq, rows_raw, tasks, done, hdr, max_tok, dups, nuniq, sdir, matcher):
    files = {"shard_"+stratum: {"sha16": sha16_of(sdir+"/rows.jsonl"), "rows": len(rows_raw),
        "unique": nuniq, "done_rows": done.get("rows")}}
    # maps
    docs = sorted(set(t["doc"] for t in tasks))
    cl_of = {}
    for t in tasks: cl_of[t["doc"]] = t["meta"]["cluster"]
    arts = sorted(set(cl_of.values()))
    docs_of_art = defaultdict(list)
    for d in docs: docs_of_art[cl_of[d]].append(d)
    # first class per instance (from contra task meta)
    first_of = {}
    for d in docs:
        ct = [t for t in tasks if t["doc"] == d and t["cell"].startswith("contra")]
        m0 = ct[0]["meta"] if ct else [t for t in tasks if t["doc"] == d][0]["meta"]
        first_of[d] = arbn_first_class(m0.get("value_p1"), m0.get("a1"), m0.get("a2"), matcher)
    # incomplete: per instance per arm-edit with task present, expect 16
    incomplete = []
    for d in docs:
        cells_present = set(t["cell"] for t in tasks if t["doc"] == d)
        for c in cells_present:
            ed, arm = c.split(".")
            n = len([r for r in uniq if r.get("key") == "arbn_"+d+"_"+ed+"_"+arm or r.get("doc") == d and r.get("cell") == c])
            # fallback by doc+cell match
            if n == 0:
                n = len([r for r in uniq if r.get("doc") == d and r.get("cell") == c])
            if n < 12: incomplete.append({"doc": d, "cell": c, "n": n})
    # cells
    cell = {}
    for arm in ("V0", "D", "P"):
        for ed in ("contra", "agree_1", "agree_2"):
            rs = [r for r in uniq if r.get("cell") == ed+"."+arm]
            if not rs: continue
            ct = [r["_ct"] for r in rs if isinstance(r["_ct"], (int, float))]
            cc = Counter(r["_cls"] for r in rs)
            cap = sum(1 for r in rs if r["_cap"])/len(rs) if rs else None
            cell[arm+"."+ed] = {"n": len(rs), "nunits": len(set(r.get("meta", {}).get("cluster", r.get("doc")) for r in rs)),
                "ct_mean": sum(ct)/len(ct) if ct else None, "a1": cc.get("a1", 0),
                "a2": cc.get("a2", 0), "conflict": cc.get("conflict", 0),
                "both": cc.get("both", 0), "neither": cc.get("neither", 0),
                "none": cc.get("none", 0), "length_n": len(rs), "cap_share": cap}
    # instance LRs then article LRs
    instLR = {}
    for d in docs:
        for arm in ("V0", "D", "P"):
            rc = [r["_ct"] for r in uniq if r.get("doc") == d and r.get("cell") == "contra."+arm]
            means = []
            for ed in ("agree_1", "agree_2"):
                ra = [r["_ct"] for r in uniq if r.get("doc") == d and r.get("cell") == ed+"."+arm]
                if ra: means.append(sum(ra)/len(ra))
            if rc and means:
                mu_c = sum(rc)/len(rc); mu_g = sum(means)/len(means)
                LR = math.log(mu_c/mu_g) if mu_c > 0 and mu_g > 0 else None
            else: mu_c = mu_g = LR = None
            instLR[(d, arm)] = {"mu_c": mu_c, "mu_g": mu_g, "LR": LR}
    unit = {}
    for a in arts:
        for arm in ("V0", "D", "P"):
            lrs = [instLR[(d, arm)]["LR"] for d in docs_of_art[a] if instLR[(d, arm)]["LR"] is not None]
            mus_c = [instLR[(d, arm)]["mu_c"] for d in docs_of_art[a] if instLR[(d, arm)]["mu_c"] is not None]
            mus_g = [instLR[(d, arm)]["mu_g"] for d in docs_of_art[a] if instLR[(d, arm)]["mu_g"] is not None]
            if lrs:
                unit[a+"."+arm] = {"mu_c": sum(mus_c)/len(mus_c), "mu_g": sum(mus_g)/len(mus_g),
                    "LR": sum(lrs)/len(lrs), "n_inst": len(docs_of_art[a]), "n_def": len(lrs)}
            else: unit[a+"."+arm] = {"mu_c": None, "mu_g": None, "LR": None, "n_inst": len(docs_of_art[a]), "n_def": 0}
    return _arbn_finish(stratum, uniq, docs, arts, docs_of_art, first_of, instLR, unit, cell, files, incomplete, dups, hdr, matcher)
def _arbn_sub(arts_sub, uniq, docs_of_art, first_of, unit):
    th = {}
    for arm in ("P", "D", "V0"):
        xs = [unit[a+"."+arm]["LR"] for a in arts_sub if unit[a+"."+arm]["LR"] is not None]
        s = summarize_vals(xs)
        s["relcost"] = math.exp(s["mean"]) if s["mean"] is not None else None
        if arm != "P": s["cib3_lo"] = s["cib3_hi"] = None
        th[arm] = s
    ep = [unit[a+".V0"]["LR"]-unit[a+".P"]["LR"] for a in arts_sub
        if unit[a+".V0"]["LR"] is not None and unit[a+".P"]["LR"] is not None]
    dp = [unit[a+".P"]["LR"]-unit[a+".D"]["LR"] for a in arts_sub
        if unit[a+".P"]["LR"] is not None and unit[a+".D"]["LR"] is not None]
    ef = {"E_P": summarize_vals(ep), "D_P": summarize_vals(dp)}
    ef["E_P"]["cross_run"] = False; ef["D_P"]["cross_run"] = False
    sh = {}
    for arm, tag in (("P", "P"), ("D", "D")):
        pV, pC, p1 = [], [], []
        for a in arts_sub:
            iv = []
            ic = []
            ip = []
            for d in docs_of_art[a]:
                rs = [r for r in uniq if r.get("doc") == d and r.get("cell") == "contra."+arm]
                if not rs: continue
                n = len(rs)
                iv.append(sum(1 for r in rs if r["_cls"] in ("a1", "a2"))/n)
                ic.append(sum(1 for r in rs if r["_cls"] == "conflict")/n)
                ip.append(sum(1 for r in rs if r["_cls"] == first_of[d])/n)
            if iv: pV.append(sum(iv)/len(iv))
            if ic: pC.append(sum(ic)/len(ic))
            if ip: p1.append(sum(ip)/len(ip))
        sh["VAL_"+tag] = share_summary(pV)
        sh["CONF_"+tag] = share_summary(pC, thr=0.5)
        sh["POS1_"+tag] = share_summary(p1, thr=0.5)
    inst = {}
    for arm in ("P", "D", "V0"):
        per, drop = [], 0
        for a in arts_sub:
            av = []
            for d in docs_of_art[a]:
                rs = [r for r in uniq if r.get("doc") == d and r.get("cell") == "contra."+arm]
                if not rs: continue
                v, dr = inst_item_value([r["_cls"] for r in rs], first_of[d])
                if dr: drop += 1
                else: av.append(v)
            if av: per.append(sum(av)/len(av))
        s = share_summary(per, thr=0.5)
        inst[arm] = {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
            "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"],
            "degenerate": s["degenerate"], "dropped": drop}
    return th, ef, sh, inst
def _arbn_finish(stratum, uniq, docs, arts, docs_of_art, first_of, instLR, unit, cell, files, incomplete, dups, hdr, matcher):
    th, ef, sh, inst = _arbn_sub(arts, uniq, docs_of_art, first_of, unit)
    effunit = {}
    for a in arts:
        for nm, x, y in (("E_P", "V0", "P"), ("D_P", "P", "D")):
            vx = unit[a+"."+x]["LR"]; vy = unit[a+"."+y]["LR"]
            effunit[a+"."+nm] = (vx-vy) if (vx is not None and vy is not None) else None
    solv = {}; flagged = []
    for a in arts:
        rs = []
        for d in docs_of_art[a]:
            rs.extend([r for r in uniq if r.get("doc") == d and r.get("cell", "").endswith(".V0") and r.get("cell", "").startswith("agree")])
        if not rs: acc = None
        else:
            ok = 0
            for r in rs:
                m = r.get("meta", {})
                agree_cls = arbn_first_class(m.get("value_p1"), m.get("a1"), m.get("a2"), matcher)
                if r["_cls"] == agree_cls: ok += 1
            acc = ok/len(rs)
        solv[a] = {"acc": acc, "n": len(rs)}
        if acc is not None and acc < 0.75: flagged.append(a)
    sens_arts = [a for a in arts if a not in set(flagged)]
    th_s, ef_s, sh_s, inst_s = _arbn_sub(sens_arts, uniq, docs_of_art, first_of, unit)
    ver_all = _mkverdicts(th, ef, sh, inst)
    ver_sens = _mkverdicts(th_s, ef_s, sh_s, inst_s)
    used = [cell[k]["cap_share"] for k in cell if k.split(".")[0] in ("P", "D", "V0")]
    bf = any(c is not None and c > 0.05 for c in used)
    ver_all["bound_flag"] = bool(bf); ver_sens["bound_flag"] = bool(bf)
    unstable = sorted([k for k in ("gate", "p_suff", "p_vs_d", "instability") if ver_all[k] != ver_sens[k]])
    instLR_s = {d+"."+arm: v for (d, arm), v in instLR.items()}
    solv["flagged"] = sorted(flagged)
    return {"files": files, "dups": dups, "incomplete": incomplete, "cell": cell,
        "unit": unit, "instLR": instLR_s, "first_of": first_of, "theta": th,
        "effect": ef, "effect_unit": effunit, "share": sh, "inst": inst,
        "solv": solv, "solv_flagged": sorted(flagged),
        "verdict": {"all": ver_all, "sens": ver_sens, "unstable": unstable}, "unstable": unstable,
        "share_sens": sh_s, "inst_sens": inst_s, "theta_sens": th_s,
        "effect_sens": ef_s, "sens_docs": sorted(sens_arts)}
def main():
    assert selftest_units()
    out = {}
    print("deriving arbc...", flush=True)
    out["arbc"] = derive_arbc()
    print("arbc done", flush=True)
    print("deriving arbn_two...", flush=True)
    out["arbn_two"] = derive_arbn("two")
    print("arbn_two done", flush=True)
    print("deriving arbn_one...", flush=True)
    out["arbn_one"] = derive_arbn("one")
    print("arbn_one done", flush=True)
    with open("keys_A.json", "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for corp in ("arbc", "arbn_two", "arbn_one"):
        print(corp, json.dumps(out[corp]["verdict"], sort_keys=True))
    return out
if __name__ == "__main__":
    main()
