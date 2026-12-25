#!/usr/bin/env python3
"""W219 blind deriver A for ARB-N MAIN qwen_bf16. Spec: W211 key spec + prespec (wins) + N1 addendum + E1 erratum."""
import json, math, hashlib, collections, sys
sys.path.insert(0, "/path/to/data/msa/wikicontra/arbn_final")
import arbn_match
from scipy.stats import t as tdist, beta as betadist
M25 = math.log(1.0/0.75)
ARMS = ["V0","V1","D","L"]
def map12(v, a1, a2):
    if v == a1: return "a1"
    if v == a2: return "a2"
    c = arbn_match.classify(v, a1, a2)
    if c in ("a1","a2"): return c
    return None
def mean_sd(vals):
    n = len(vals)
    if n == 0: return (None, None, 0)
    m = sum(vals)/n
    if n < 2: return (m, 0.0, n)
    import math as _m
    v = sum((x-m)**2 for x in vals)/(n-1)
    return (m, _m.sqrt(v) if v>=0 else None, n)
def t_int(vals, level):
    n = len(vals)
    if n < 3: return (None,None,None,None,None)
    m, sd, _ = mean_sd(vals)
    if m is None or sd is None: return (m,sd,n,None,None)
    import math as _m
    if not (_m.isfinite(m) and _m.isfinite(sd)) or sd == 0:
        return (m,sd,n,None,None)
    tt = float(tdist.ppf(level, n-1))
    h = tt*sd/_m.sqrt(n)
    return (m,sd,n,m-h,m+h)
def cp95(k, n):
    if n == 0: return (None,None)
    if k == n: return (0.025**(1.0/n), 1.0)
    if k == 0: return (0.0, 1.0-0.025**(1.0/n))
    lo = float(betadist.ppf(0.025, k, n-k+1))
    hi = float(betadist.ppf(0.975, k+1, n-k))
    return (lo, hi)
def load_shard(shard):
    import pathlib
    base = "/path/to/data/msa/st/arbn/qwen_bf16"
    p = pathlib.Path(f"{base}/{shard}/rows.jsonl")
    raw = p.read_bytes()
    sha16 = hashlib.sha256(raw).hexdigest()[:16]
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    seen = {}
    dups = 0
    for r in rows:
        k = (r["key"], r["rep"])
        if k in seen: dups += 1
        else: seen[k] = r
    kept = [seen[k] for k in sorted(seen.keys())]
    d = (json.load(open(f"{base}/{shard}/DONE"))
         if pathlib.Path(f"{base}/{shard}/DONE").exists() else {})  # release: run receipt not published; record its absence
    hdr = (json.load(open(f"{base}/{shard}/header.json"))
           if pathlib.Path(f"{base}/{shard}/header.json").exists() else {})  # release: run receipt not published; record its absence
    return {"sha16": sha16, "rows": len(rows), "unique": len(seen),
        "done_rows": d.get("rows"), "done_keys": d.get("unique_keys"),
        "dups": dups, "kept": kept, "header": hdr, "done": d}
def parse_cell(cell):
    if "." in cell:
        e, a = cell.split(".", 1)
        return e, a
    return cell, None
def enrich(rows):
    out = []
    for r in rows:
        m = r["meta"]; a1 = m["a1"]; a2 = m["a2"]
        cls = arbn_match.classify(r.get("answer_raw"), a1, a2)
        e, a = parse_cell(r["cell"])
        tk = m.get("target_k")
        tv = m.get(f"value_p{tk}") if tk in (1,2) else None
        tgt = map12(tv, a1, a2) if tv is not None else None
        agr = map12(m.get("value_p1"), a1, a2)
        fol = (1 if (tgt is not None and cls == tgt) else 0) if e=="contra" else None
        cor = (1 if (agr is not None and cls == agr) else 0) if e.startswith("agree") else None
        capped = (r.get("finish_reason") == "length")
        out.append({"r": r, "cls": cls, "edit": e, "arm": a,
            "tgt": tgt, "agr": agr, "fol": fol, "cor": cor,
            "capped": capped, "ct": r.get("completion_tokens"),
            "rt": r.get("reasoning_tokens", 0)})
    return out
def derive_stratum(shard, label):
    L = load_shard(shard)
    E = enrich(L["kept"])
    # group docs, articles
    docs = sorted(set(x["r"]["doc"] for x in E))
    q2art = {}
    q2edits = {}
    for x in E:
        m = x["r"]["meta"]
        q2art[x["r"]["doc"]] = m.get("cluster")
        q2edits[x["r"]["doc"]] = tuple(sorted(m.get("agree_edits", [])))
    arts = sorted(set(q2art.values()))
    # incomplete: per (doc,cell) <12
    cc = collections.Counter((x["r"]["doc"], x["r"]["cell"]) for x in E)
    incomplete = sorted([f"{d}/{c}:{n}" for (d,c),n in cc.items() if n < 12])
    # also check every expected cell present: per doc expected edits x arms
    # cell leaves
    cell = {}
    for arm in ARMS:
        cell[arm] = {}
        for edit in ["contra","agree_1","agree_2"]:
            sel = [x for x in E if x["arm"]==arm and x["edit"]==edit]
            if not sel: continue
            by_q = collections.defaultdict(list)
            for x in sel: by_q[x["r"]["doc"]].append(x)
            ct_inst = [sum(y["ct"] for y in v)/len(v) for v in by_q.values()]
            rt_inst = [sum((y["rt"] or 0) for y in v)/len(v) for v in by_q.values()]
            ct_m = sum(ct_inst)/len(ct_inst)
            rt_m = sum(rt_inst)/len(rt_inst)
            cnt = collections.Counter(x["cls"] for x in sel)
            ln = sum(1 for x in sel if x["capped"])
            cell[arm][edit] = {"n": len(sel), "ninst": len(by_q),
                "ct_mean": ct_m, "rt_mean": rt_m,
                "a1": cnt.get("a1",0), "a2": cnt.get("a2",0),
                "conflict": cnt.get("conflict",0), "both": cnt.get("both",0),
                "neither": cnt.get("neither",0), "none": cnt.get("none",0),
                "length_n": ln}
    # instance leaves mu_c/mu_g/LR
    inst = {}
    unmapp = []
    for q in docs:
        inst[q] = {}
        for arm in ARMS:
            d = {}
            mus = {}
            for edit in ["agree_1","agree_2"]:
                sel = [x for x in E if x["r"]["doc"]==q and x["arm"]==arm and x["edit"]==edit]
                if sel:
                    mus[edit] = sum(x["ct"] for x in sel)/len(sel)
                    d["mu_"+edit] = mus[edit]
                else: d["mu_"+edit] = None
            selc = [x for x in E if x["r"]["doc"]==q and x["arm"]==arm and x["edit"]=="contra"]
            mu_c = (sum(x["ct"] for x in selc)/len(selc)) if selc else None
            d["mu_c"] = mu_c
            avail = [mus[e] for e in mus]
            mu_g = (sum(avail)/len(avail)) if avail else None
            d["mu_g"] = mu_g
            if mu_c is None or mu_g is None or mu_c<=0 or mu_g<=0:
                d["LR"] = None
            else:
                try:
                    v = math.log(mu_c/mu_g)
                    d["LR"] = v if math.isfinite(v) else None
                except Exception: d["LR"] = None
            # unmappable check: target/agree mapping None
            samp = [x for x in E if x["r"]["doc"]==q]
            if samp and (samp[0]["tgt"] is None or samp[0]["agr"] is None):
                if q not in unmapp: unmapp.append(q)
            inst[q][arm] = d
    # article LRa
    art = {}
    q2list = collections.defaultdict(list)
    for q,a in q2art.items(): q2list[a].append(q)
    for a, qs in q2list.items():
        art[a] = {}
        for arm in ARMS:
            vs = [inst[q][arm]["LR"] for q in qs if inst[q][arm]["LR"] is not None and math.isfinite(inst[q][arm]["LR"])]
            art[a][arm] = {"LRa": (sum(vs)/len(vs) if vs else None)}
    return {"L": L, "E": E, "docs": docs, "arts": arts, "q2art": q2art,
        "q2edits": q2edits, "incomplete": incomplete, "cell": cell,
        "inst": inst, "art": art, "unmapp": sorted(unmapp), "q2list": dict(q2list)}
def theta_block(S, arms=ARMS):
    out = {}
    for arm in arms:
        vals = []
        for a in S["arts"]:
            v = S["art"][a][arm]["LRa"]
            if v is not None and math.isfinite(v): vals.append(v)
        m, sd, n = mean_sd(vals)
        _,_,_, lo95, hi95 = t_int(vals, 0.975)
        _,_,_, lob7, hib7 = t_int(vals, 1-0.05/14)
        rel = math.exp(m) if (m is not None and math.isfinite(m)) else None
        out[arm] = {"mean": m, "sd": sd, "n": n,
            "ci95_lo": lo95, "ci95_hi": hi95,
            "cib7_lo": lob7, "cib7_hi": hib7, "relcost": rel,
            "_vals": vals}
    return out
def effect_block(S):
    def diff(a1, a2):
        vals = {}
        arr = []
        for a in S["arts"]:
            v1 = S["art"][a][a1]["LRa"]; v2 = S["art"][a][a2]["LRa"]
            if v1 is not None and v2 is not None and math.isfinite(v1) and math.isfinite(v2):
                d = v1-v2; vals[a] = d; arr.append(d)
        m, sd, n = mean_sd(arr)
        _,_,_, lo95, hi95 = t_int(arr, 0.975)
        _,_,_, lob7, hib7 = t_int(arr, 1-0.05/14)
        return (vals, arr, m, sd, n, lo95, hi95, lob7, hib7)
    specs = {"E_V": ("V0","V1"), "E_D": ("V0","D"), "D_spec": ("D","V1"), "E_L": ("V0","L")}
    out = {}
    for name,(x,y) in specs.items():
        vals, arr, m, sd, n, lo95, hi95, lob7, hib7 = diff(x, y)
        out[name] = {"mean": m, "sd": sd, "n": n,
            "ci95_lo": lo95, "ci95_hi": hi95,
            "cib7_lo": lob7, "cib7_hi": hib7, "art": vals, "_vals": arr}
    return out
def share_block(S, allowed=None):
    E = S["E"]; arts = S["arts"] if allowed is None else sorted(set(S["q2art"][q] for q in allowed))
    use = set(allowed) if allowed is not None else None
    def inst_F(q, arm):
        if use is not None and q not in use: return None
        sel = [x for x in E if x["r"]["doc"]==q and x["arm"]==arm and x["edit"]=="contra"]
        if not sel: return None
        if sel[0]["tgt"] is None: return None
        return sum(x["fol"] for x in sel)/len(sel)
    def inst_PL(q):
        if use is not None and q not in use: return None
        sel = [x for x in E if x["r"]["doc"]==q and x["arm"]=="L" and x["edit"]=="contra"]
        if not sel: return None
        return sum(1 for x in sel if x["cls"]=="conflict")/len(sel)
    def inst_U(q):
        if use is not None and q not in use: return None
        a = inst_PL(q)
        sel = [x for x in E if x["r"]["doc"]==q and x["arm"]=="L" and x["edit"].startswith("agree")]
        if not sel or a is None: return None
        b = sum(1 for x in sel if x["cls"]=="conflict")/len(sel)
        return a-b
    def art_mean(fn):
        am = {}; arr = []
        for a in arts:
            qs = [q for q in S["q2list"][a] if (use is None or q in use)]
            vs = [fn(q) for q in qs]
            vs = [v for v in vs if v is not None and math.isfinite(v)]
            if vs:
                m = sum(vs)/len(vs); am[a] = m; arr.append(m)
        return am, arr
    amV1, aV1 = art_mean(lambda q: inst_F(q,"V1"))
    amD, aD = art_mean(lambda q: inst_F(q,"D"))
    amPL, aPL = art_mean(inst_PL)
    amU, aU = art_mean(inst_U)
    amDiff = {}
    aDiff = []
    for a in arts:
        if a in amV1 and a in amD:
            d = amV1[a]-amD[a]; amDiff[a] = d; aDiff.append(d)
    def summ(arr):
        m, sd, n = mean_sd(arr)
        _,_,_, lo, hi = t_int(arr, 0.975)
        return m, sd, n, lo, hi
    out = {}
    for name, arr, am in [("F_V1",aV1,amV1),("F_D",aD,amD),("F_diff",aDiff,amDiff),("P_L",aPL,amPL),("U",aU,amU)]:
        m, sd, n, lo, hi = summ(arr)
        deg = (len(arr) >= 1 and (max(arr)-min(arr) < 1e-12)) if arr else False
        d = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo, "ci95_hi": hi,
             "degenerate": bool(deg), "art": dict(am), "_vals": list(arr)}
        if deg:
            c = arr[0]
            if name in ("F_V1","F_D"):
                tau = 0.80; k = sum(1 for v in arr if v > tau)
                lo2, hi2 = cp95(k, n)
                d.update({"cp_lo": lo2, "cp_hi": hi2, "k": k, "n": n, "c": c})
            elif name == "U":
                tau = 0.20; k = sum(1 for v in arr if v > tau)
                lo2, hi2 = cp95(k, n)
                d.update({"cp_lo": lo2, "cp_hi": hi2, "k": k, "n": n, "c": c})
            elif name == "P_L":
                d.update({"c": c})
            elif name == "F_diff":
                d.update({"c": c, "d": c})
        out[name] = d
    return out
def solv_block(S):
    E = S["E"]; out = {}; flagged = []
    for q in S["docs"]:
        sel = [x for x in E if x["r"]["doc"]==q and x["arm"]=="V0" and x["edit"].startswith("agree")]
        if not sel: out[q] = {"acc": None, "n": 0}; continue
        if sel[0]["agr"] is None:
            out[q] = {"acc": None, "n": len(sel)}; continue
        acc = sum(x["cor"] for x in sel)/len(sel)
        out[q] = {"acc": acc, "n": len(sel)}
        if acc < 0.75: flagged.append(q)
    out["flagged"] = sorted(flagged)
    return out
def gate_share(s, tau):
    if s.get("degenerate"):
        k = s["k"]; n = s["n"]; lo = s["cp_lo"]; hi = s["cp_hi"]
        if k == n and lo is not None and lo > tau: return "PASS"
        if k == 0 and hi is not None and hi < tau: return "FAIL"
        return "UNRESOLVED"
    lo = s.get("ci95_lo"); hi = s.get("ci95_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > tau: return "PASS"
    if hi < tau: return "FAIL"
    return "UNRESOLVED"
def verdict_cost(th):
    lo = th["V0"].get("cib7_lo"); hi = th["V0"].get("cib7_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > M25: return "PASS"
    if hi < M25: return "FAIL"
    return "UNRESOLVED"
def verdict_suff(eff, cost_v, gate_v):
    if cost_v != "PASS": return "NOT_APPLICABLE"
    if gate_v != "PASS":
        return {"FAIL": "GATE_FAIL", "UNRESOLVED": "GATE_UNRESOLVED"}.get(gate_v, "NOT_COMPUTABLE")
    lo = eff.get("cib7_lo"); hi = eff.get("cib7_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > M25: return "HOLDS"
    if hi < M25: return "FALSIFIED"
    return "INCONCLUSIVE"
def verdict_resid(thx, cost_v, gate_v):
    if cost_v != "PASS": return "NOT_APPLICABLE"
    if gate_v != "PASS":
        return {"FAIL": "GATE_FAIL", "UNRESOLVED": "GATE_UNRESOLVED"}.get(gate_v, "NOT_COMPUTABLE")
    lo = thx.get("cib7_lo"); hi = thx.get("cib7_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if hi < M25: return "HOLDS"
    if lo > M25: return "FALSIFIED"
    return "INCONCLUSIVE"
def verdict_spec_block(sh, effD, cost_v, gV1, gD):
    if cost_v != "PASS": return "NOT_APPLICABLE"
    if gV1 != "PASS" or gD != "PASS": return "UNTESTED"
    fd = sh["F_diff"]
    if fd.get("degenerate"):
        inside = abs(fd["d"]) < 0.05
    else:
        lo = fd.get("ci95_lo"); hi = fd.get("ci95_hi")
        if lo is None or hi is None: return "UNTESTED"
        inside = (lo > -0.05 and hi < 0.05)
    if not inside: return "UNTESTED"
    lo = effD.get("cib7_lo"); hi = effD.get("cib7_hi")
    if lo is None or hi is None: return "NOT_COMPUTABLE"
    if lo > M25: return "HOLDS"
    if hi < M25: return "FALSIFIED"
    return "INCONCLUSIVE"
def verdict_set(th, eff, sh):
    cost = verdict_cost(th)
    gV1 = gate_share(sh["F_V1"], 0.80)
    gD = gate_share(sh["F_D"], 0.80)
    up = gate_share(sh["U"], 0.20)
    sV = verdict_suff(eff["E_V"], cost, gV1)
    sD = verdict_suff(eff["E_D"], cost, gD)
    rV = verdict_resid(th["V1"], cost, gV1)
    rD = verdict_resid(th["D"], cost, gD)
    spec = verdict_spec_block(sh, eff["D_spec"], cost, gV1, gD)
    if cost != "PASS": commit = "NOT_APPLICABLE"
    elif up != "PASS":
        commit = {"FAIL": "GATE_FAIL", "UNRESOLVED": "GATE_UNRESOLVED"}.get(up, "NOT_COMPUTABLE")
    else:
        lo = eff["E_L"].get("cib7_lo"); hi = eff["E_L"].get("cib7_hi")
        if lo is None or hi is None: commit = "NOT_COMPUTABLE"
        elif lo > M25: commit = "SUPPORTED"
        elif hi < M25: commit = "FALSIFIED"
        else: commit = "INCONCLUSIVE"
    pl = sh["P_L"]
    if pl.get("degenerate"): partial = bool(pl["c"] <= 0.80)
    else:
        lo = pl.get("ci95_lo")
        partial = bool(lo is not None and lo <= 0.80)
        if lo is None: partial = True
    return {"cost": cost, "comply": {"V1": gV1, "D": gD},
        "suff_V": sV, "suff_D": sD, "resid_V": rV, "resid_D": rD,
        "spec": spec, "uptake": up, "commit": commit,
        "partial_uptake": partial}
def matcher_block(S):
    E = S["E"]; out = {}; strings = collections.Counter()
    for arm in ARMS:
        out[arm] = {}
        for edit in ["contra","agree_1","agree_2"]:
            sel = [x for x in E if x["arm"]==arm and x["edit"]==edit]
            if not sel: continue
            nb = sum(1 for x in sel if x["cls"] in ("neither","both"))
            out[arm][edit] = {"neither_both_share": nb/len(sel)}
            for x in sel:
                if x["cls"] in ("neither","both"):
                    strings[str(x["r"].get("answer_raw"))] += 1
    return out, dict(strings)
def desc_block(S):
    E = S["E"]
    qmeta = {}
    for x in E:
        m = x["r"]["meta"]; q = x["r"]["doc"]
        fl = set(m.get("flags", []))
        noflag = not any(f in ("K","DUP","LANG","IMPL") for f in fl)
        ct = m.get("contradictType","")
        explicit = ct.startswith("Explicit")
        implicit = ct.startswith("Implicit")
        cue = any(m.get("cue_flags", {}).values())
        qmeta[q] = {"noflag": noflag, "explicit": explicit,
            "implicit": implicit, "cue": cue, "nocue": not cue}
    out = {}
    for split in ["noflag","explicit","implicit","cue","nocue"]:
        qs = [q for q,v in qmeta.items() if v[split]]
        arts = sorted(set(S["q2art"][q] for q in qs))
        th = {}
        for arm in ARMS:
            vs = []
            for a in arts:
                ivas = [S["inst"][q][arm]["LR"] for q in S["q2list"][a] if q in set(qs)]
                ivas = [v for v in ivas if v is not None and math.isfinite(v)]
                if ivas: vs.append(sum(ivas)/len(ivas))
            th[arm] = {"mean": (sum(vs)/len(vs) if vs else None), "n": len(vs)}
        out[split] = {"theta": th}
    return out
def abs_cost_block(S, allowed=None):
    use = set(allowed) if allowed is not None else None
    arts = S["arts"] if allowed is None else sorted(set(S["q2art"][q] for q in allowed))
    out = {}
    for arm in ARMS:
        am = []
        for a in arts:
            qs = [q for q in S["q2list"][a] if (use is None or q in use)]
            vs = []
            for q in qs:
                mu_c = S["inst"][q][arm]["mu_c"]; mu_g = S["inst"][q][arm]["mu_g"]
                if mu_c is not None and mu_g is not None and math.isfinite(mu_c) and math.isfinite(mu_g):
                    vs.append(mu_c-mu_g)
            if vs: am.append(sum(vs)/len(vs))
        m, sd, n = mean_sd(am)
        _,_,_, lo, hi = t_int(am, 0.975)
        out[arm] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi}
    return out
def extra_cap(S):
    E = S["E"]; cap = {}
    for arm in ARMS:
        cap[arm] = {}
        for edit in ["contra","agree_1","agree_2"]:
            sel = [x for x in E if x["arm"]==arm and x["edit"]==edit]
            if not sel: continue
            ln = sum(1 for x in sel if x["capped"])
            cap[arm][edit] = {"length_n": ln, "n": len(sel), "share": ln/len(sel)}
    flag = False
    try: flag = bool(cap["V0"]["contra"]["share"] > 0.05)
    except Exception: flag = False
    return cap, flag
def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k,v in o.items() if not k.startswith("_")}
    if isinstance(o, list): return [clean(v) for v in o]
    return o
def build_one(shard):
    S = derive_stratum(shard, shard)
    th = theta_block(S)
    eff = effect_block(S)
    sh = share_block(S)
    solv = solv_block(S)
    flagged = set(solv["flagged"])
    allowed_sens = [q for q in S["docs"] if q not in flagged]
    arts_sens = sorted(set(S["q2art"][q] for q in allowed_sens))
    # sens recompute with filtered instances
    Ssens = dict(S)
    th_s = theta_block({"arts": arts_sens, "art": S["art"], "q2art": S["q2art"], "q2list": S["q2list"], "inst": S["inst"], "E": S["E"], "docs": S["docs"]}) if False else None
    # manual sens theta/eff via allowed filter
    def theta_sens():
        out = {}
        for arm in ARMS:
            vs = []
            for a in arts_sens:
                qs = [q for q in S["q2list"][a] if q in set(allowed_sens)]
                iv = [S["inst"][q][arm]["LR"] for q in qs]
                iv = [v for v in iv if v is not None and math.isfinite(v)]
                if iv: vs.append(sum(iv)/len(iv))
            m, sd, n = mean_sd(vs)
            _,_,_, lo95, hi95 = t_int(vs, 0.975)
            _,_,_, lob7, hib7 = t_int(vs, 1-0.05/14)
            rel = math.exp(m) if (m is not None and math.isfinite(m)) else None
            out[arm] = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo95, "ci95_hi": hi95, "cib7_lo": lob7, "cib7_hi": hib7, "relcost": rel, "_vals": vs}
        return out
    def eff_sens():
        out = {}
        for name,(x,y) in {"E_V":("V0","V1"),"E_D":("V0","D"),"D_spec":("D","V1"),"E_L":("V0","L")}.items():
            am = {}
            arr = []
            for a in arts_sens:
                qs = [q for q in S["q2list"][a] if q in set(allowed_sens)]
                vx = [S["inst"][q][x]["LR"] for q in qs]; vx=[v for v in vx if v is not None and math.isfinite(v)]
                vy = [S["inst"][q][y]["LR"] for q in qs]; vy=[v for v in vy if v is not None and math.isfinite(v)]
                # article value over allowed qs: mean of LR then diff
                mx = (sum(vx)/len(vx) if vx else None); my = (sum(vy)/len(vy) if vy else None)
                if mx is not None and my is not None:
                    d = mx-my; am[a]=d; arr.append(d)
            m, sd, n = mean_sd(arr)
            _,_,_, lo95, hi95 = t_int(arr, 0.975)
            _,_,_, lob7, hib7 = t_int(arr, 1-0.05/14)
            out[name] = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo95, "ci95_hi": hi95, "cib7_lo": lob7, "cib7_hi": hib7, "art": am, "_vals": arr}
        return out
    thS = theta_sens(); effS = eff_sens(); shS = share_block(S, allowed_sens)
    v_all = verdict_set(th, eff, sh)
    v_sens = verdict_set(thS, effS, shS)
    # matcher flags
    mblock, mstrings = matcher_block(S)
    for vs in [v_all, v_sens]:
        for arm in ["V1","D"]:
            try: nb = mblock[arm]["contra"]["neither_both_share"]
            except Exception: nb = 0
            vs.setdefault("comply", {})[arm+"_matcher_limited"] = bool(nb > 0.05)
    # unstable/claimable leaf names
    leaves = ["cost","comply.V1","comply.D","suff_V","suff_D","resid_V","resid_D","spec","uptake","commit"]
    def get(v, leaf):
        if leaf.startswith("comply."): return v["comply"][leaf.split(".")[1]]
        return v[leaf]
    unstable = [l for l in leaves if get(v_all,l) != get(v_sens,l)]
    nart = len(S["arts"]); nsens = len(arts_sens)
    unsolv = bool(nsens < 0.75*nart)
    claimable = [] if unsolv else [l for l in leaves if l not in unstable]
    desc = desc_block(S)
    absc = abs_cost_block(S)
    cap, capflag = extra_cap(S)
    total = sum(x["ct"] for x in S["E"])
    files = {shard: {"sha16": S["L"]["sha16"], "rows": S["L"]["rows"], "unique": S["L"]["unique"], "done_rows": S["L"]["done_rows"], "done_keys": S["L"]["done_keys"]}}
    out = {"files": files, "dups": S["L"]["dups"], "incomplete": S["incomplete"],
        "cell": S["cell"], "inst": S["inst"], "art": {a: {arm: S["art"][a][arm] for arm in ARMS} for a in S["arts"]},
        "theta": clean(th), "effect": {k: clean({kk: vv for kk,vv in v.items() if kk!="_vals"}) for k,v in eff.items()},
        "share": clean(sh),
        "solv": solv,
        "verdict": {"all": v_all, "sens": v_sens, "unstable": unstable, "claimable": claimable, "unsolvable_corpus": unsolv},
        "matcher": mblock, "matcher.strings": mstrings,
        "desc": desc, "abs_cost": absc, "total_tokens": total,
        "extra": {"cap": cap, "cap_flag_V0": capflag, "unmappable": S["unmapp"],
            "sens_nart": nsens, "nart": nart,
            "sens_theta": clean(thS), "sens_effect": clean(effS), "sens_share": clean(shS)}}
    # keep effect art values
    for k in eff: out["effect"][k]["art"] = eff[k]["art"]
    for k in sh: out["share"][k]["art"] = sh[k]["art"]
    return out, S
def main():
    two, S2 = build_one("shard_two")
    one, S1 = build_one("shard_one")
    keys = {"two": two, "one": one}
    with open("/path/to/repo/analysis/w220/qwen_bf16/keys_A.json","w") as f:
        json.dump(keys, f, indent=1, sort_keys=True)
    print("two arts", len(S2["arts"]), "docs", len(S2["docs"]), "unmapp", S2["unmapp"])
    print("one arts", len(S1["arts"]), "docs", len(S1["docs"]), "unmapp", S1["unmapp"])
    for label, S, K in [("two", S2, two), ("one", S1, one)]:
        print("==", label, "incomplete", K["incomplete"])
        for arm in ARMS:
            t = K["theta"][arm]
            print(label, arm, "mean %.4f n %s cib7 %s %s rel %.3f" % (t["mean"] if t["mean"] is not None else float("nan"), t["n"], t["cib7_lo"], t["cib7_hi"], t["relcost"] if t["relcost"] else float("nan")))
        for e in ["E_V","E_D","D_spec","E_L"]:
            v = K["effect"][e]
            print(label, e, "%.4f cib7 %s %s" % (v["mean"] if v["mean"] is not None else float("nan"), v["cib7_lo"], v["cib7_hi"]))
        for s in ["F_V1","F_D","F_diff","P_L","U"]:
            v = K["share"][s]
            print(label, s, "%.4f n %s ci %s %s deg %s" % (v["mean"] if v["mean"] is not None else float("nan"), v["n"], v["ci95_lo"], v["ci95_hi"], v["degenerate"]))
        print(label, "verdict all", K["verdict"]["all"])
        print(label, "verdict sens", K["verdict"]["sens"])
        print(label, "unstable", K["verdict"]["unstable"], "claimable", K["verdict"]["claimable"])
if __name__ == "__main__":
    main()
