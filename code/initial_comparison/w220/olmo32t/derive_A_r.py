#!/usr/bin/env python3
"""W219 deriver A, ARB-N MAIN olmo32t. Key spec W211 + frozen prespec (wins) +
addendum N1 + erratum E1 + pinned clarifications. Strata derived separately."""
import json, math, hashlib, collections, sys, os
sys.path.insert(0, "/path/to/data/msa/wikicontra/arbn_final")
import arbn_match as MATCH
from scipy.stats import t as tdist, beta as betadist

MODEL = "olmo32t"
BASE = "/path/to/data/msa/st/arbn/olmo32t"
ARMS = ["V0", "V1", "D", "L"]
M25 = math.log(1.0 / 0.75)
Q95 = 0.975
QB7 = 1.0 - 0.05 / 14.0
F_TAU = 0.80
U_TAU = 0.20
MIN_ROWS = 12
MATCH_SHA_REQ = "b8735393"

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def clean(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x

def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return (sum(xs) / len(xs)) if xs else None

def sd_n1(xs):
    n = len(xs)
    if n < 2:
        return None
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    if v < 0:
        return None
    return math.sqrt(v)

def tquant(q, df):
    v = float(tdist.ppf(q, df))
    return v if math.isfinite(v) else None

def interval(vals, q):
    """mean +- t*sd/sqrt(n) over defined finite vals; (None,None) if
    n<3, sd==0/None, or non-finite t."""
    n = len(vals)
    if n < 3:
        return None, None
    s = sd_n1(vals)
    if s is None or not math.isfinite(s) or s == 0.0:
        return None, None
    tq = tquant(q, n - 1)
    if tq is None:
        return None, None
    m = sum(vals) / n
    h = tq * s / math.sqrt(n)
    return m - h, m + h

def map_value(v, a1, a2):
    if v == a1:
        return "a1"
    if v == a2:
        return "a2"
    c = MATCH.classify(v, a1, a2)
    return c if c in ("a1", "a2") else None
def load_shard(shard):
    path = BASE + "/" + shard + "/rows.jsonl"
    raw = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                raw.append(json.loads(line))
    seen = {}
    dups = 0
    for r in raw:
        k = (r["key"], r["rep"])
        if k in seen:
            dups += 1
        else:
            seen[k] = r
    done = (json.load(open(BASE + "/" + shard + "/DONE"))
            if os.path.exists(BASE + "/" + shard + "/DONE") else {})  # release: run receipt not published; record its absence
    header = (json.load(open(BASE + "/" + shard + "/header.json"))
              if os.path.exists(BASE + "/" + shard + "/header.json") else {})  # release: run receipt not published; record its absence
    return {"path": path, "sha16": sha256_file(path)[:16],
            "rows": len(raw), "uniq": len(seen), "dups": dups,
            "done": done, "header": header, "recs": list(seen.values())}

def split_cell(cell):
    edit, arm = cell.split(".")
    return edit, arm

def prep_stratum(shard_info, stratum):
    """Classify rows, map targets. Returns dict of per-Q bundles + row table."""
    recs = [r for r in shard_info["recs"] if r["meta"].get("stratum") == stratum]
    byq = collections.defaultdict(list)
    for r in recs:
        byq[r["meta"]["question_ID"]].append(r)
    Q = {}
    for q, rs in byq.items():
        m0 = rs[0]["meta"]
        Q[q] = {"meta": m0, "article": m0["cluster"], "a1": m0["a1"],
                "a2": m0["a2"],
                "edits": list(m0.get("agree_edits", [])),
                "tks": sorted(set(r["meta"]["target_k"] for r in rs)),
                "rows": rs}
    # per-row classes; target/agreed mapped from the ROW's own meta
    # (agree_1 and agree_2 carry different agreed values)
    unmap = set()
    for q, b in Q.items():
        a1, a2 = b["a1"], b["a2"]
        for r in b["rows"]:
            edit, arm = split_cell(r["cell"])
            r["_edit"] = edit
            r["_arm"] = arm
            r["_cls"] = MATCH.classify(r.get("answer_raw"), a1, a2)
            r["_capped"] = (r.get("finish_reason") == "length")
            m = r["meta"]
            if edit == "contra":
                tval = m.get("value_p" + str(m["target_k"]))
                tcls = map_value(tval, a1, a2)
                if tcls is None:
                    unmap.add((q, edit, repr(tval)))
                    r["_score"] = None
                else:
                    r["_score"] = 1 if r["_cls"] == tcls else 0
            else:
                aval = m.get("value_p1")
                acls = map_value(aval, a1, a2)
                if acls is None:
                    unmap.add((q, edit, repr(aval)))
                    r["_score"] = None
                else:
                    r["_score"] = 1 if r["_cls"] == acls else 0
            r["_conf"] = 1 if r["_cls"] == "conflict" else 0
    unmappable = [{"Q": q, "edit": e, "value": v}
                  for (q, e, v) in sorted(unmap)]
    # INCOMPLETE rule: <75% of 16 rows in ANY expected cell -> stop
    incomplete = []
    for q, b in sorted(Q.items()):
        for e in ["contra"] + b["edits"]:
            for a in ARMS:
                n = sum(1 for r in b["rows"]
                        if r["_edit"] == e and r["_arm"] == a)
                if n < MIN_ROWS:
                    incomplete.append({"Q": q, "cell": e + "." + a, "n": n})
    return Q, unmappable, incomplete
def inst_leaves(Q, kept):
    """kept: set of Qids. Returns {Q: {arm: {...}}} over kept only."""
    out = {}
    for q in sorted(kept):
        b = Q[q]
        per = {}
        for a in ARMS:
            d = {}
            mc = mean([r["completion_tokens"] for r in b["rows"]
                       if r["_edit"] == "contra" and r["_arm"] == a])
            d["mu_c"] = mc
            mus = []
            for e in ["agree_1", "agree_2"]:
                if e in b["edits"]:
                    v = mean([r["completion_tokens"] for r in b["rows"]
                              if r["_edit"] == e and r["_arm"] == a])
                    d["mu_" + e] = v
                    mus.append(v)
                else:
                    d["mu_" + e] = None
            mg = mean([v for v in mus if v is not None]) if mus else None
            if mg is None and mus:
                mg = None
            d["mu_g"] = mg
            if mc is not None and mg is not None and mc > 0 and mg > 0:
                d["LR"] = math.log(mc / mg)
            else:
                d["LR"] = None
            per[a] = d
        out[q] = per
    return out

def article_lra(Q, inst, kept):
    arts = collections.defaultdict(list)
    for q in kept:
        arts[Q[q]["article"]].append(q)
    out = {}
    for art, qs in arts.items():
        per = {}
        for a in ARMS:
            per[a] = {"LRa": mean([inst[q][a]["LR"] for q in qs])}
        out[art] = per
    return out

def cell_leaves(Q, kept):
    out = {}
    for a in ARMS:
        out[a] = {}
        for e in ["contra", "agree_1", "agree_2"]:
            rs = [r for q in kept for r in Q[q]["rows"]
                  if r["_edit"] == e and r["_arm"] == a]
            insts = sorted(set(q for q in kept if any(
                r["_edit"] == e and r["_arm"] == a for r in Q[q]["rows"])))
            cc = collections.Counter(r["_cls"] for r in rs)
            ct = mean([mean([r["completion_tokens"] for r in Q[q]["rows"]
                             if r["_edit"] == e and r["_arm"] == a])
                       for q in insts])
            rt = mean([mean([r.get("reasoning_tokens", 0) for r in Q[q]["rows"]
                             if r["_edit"] == e and r["_arm"] == a])
                       for q in insts])
            out[a][e] = {"n": len(rs), "ninst": len(insts),
                         "ct_mean": ct, "rt_mean": rt,
                         "a1": cc.get("a1", 0), "a2": cc.get("a2", 0),
                         "conflict": cc.get("conflict", 0),
                         "both": cc.get("both", 0),
                         "neither": cc.get("neither", 0),
                         "none": cc.get("none", 0),
                         "length_n": sum(1 for r in rs if r["_capped"])}
    return out

def matcher_leaves(Q, kept):
    nb = {}
    strings = collections.Counter()
    for a in ARMS:
        nb[a] = {}
        for e in ["contra", "agree_1", "agree_2"]:
            rs = [r for q in kept for r in Q[q]["rows"]
                  if r["_edit"] == e and r["_arm"] == a]
            k = sum(1 for r in rs if r["_cls"] in ("neither", "both"))
            nb[a][e] = {"neither_both_share": (k / len(rs)) if rs else None}
            for r in rs:
                if r["_cls"] in ("neither", "both"):
                    strings[repr(r.get("answer_raw"))] += 1
    return nb, dict(strings)

def cap_extra(Q, kept):
    cap = {}
    for a in ARMS:
        cap[a] = {}
        for e in ["contra", "agree_1", "agree_2"]:
            rs = [r for q in kept for r in Q[q]["rows"]
                  if r["_edit"] == e and r["_arm"] == a]
            ln = sum(1 for r in rs if r["_capped"])
            cap[a][e] = {"length_n": ln, "n": len(rs),
                         "share": (ln / len(rs)) if rs else None}
    v0 = cap["V0"]["contra"]
    flag = (v0["share"] is not None) and (v0["share"] > 0.05)
    return cap, bool(flag)
def theta_stats(artlra, arm):
    vals = [(art, v[arm]["LRa"]) for art, v in artlra.items()]
    xs = [v for _, v in vals if v is not None and math.isfinite(v)]
    n = len(xs)
    m = (sum(xs) / n) if n else None
    s = sd_n1(xs) if n >= 2 else None
    lo95, hi95 = interval(xs, Q95)
    lob7, hib7 = interval(xs, QB7)
    return {"mean": m, "sd": s, "n": n, "ci95_lo": lo95, "ci95_hi": hi95,
            "cib7_lo": lob7, "cib7_hi": hib7,
            "relcost": math.exp(m) if m is not None else None}

EFFS = {"E_V": ("V0", "V1"), "E_D": ("V0", "D"),
        "D_spec": ("D", "V1"), "E_L": ("V0", "L")}

def effect_stats(artlra, name):
    x, y = EFFS[name]
    per = {}
    for art, v in artlra.items():
        a, b = v[x]["LRa"], v[y]["LRa"]
        per[art] = (a - b) if (a is not None and b is not None
                               and math.isfinite(a) and math.isfinite(b)) else None
    xs = [v for v in per.values() if v is not None and math.isfinite(v)]
    n = len(xs)
    m = (sum(xs) / n) if n else None
    s = sd_n1(xs) if n >= 2 else None
    lo95, hi95 = interval(xs, Q95)
    lob7, hib7 = interval(xs, QB7)
    return {"mean": m, "sd": s, "n": n, "ci95_lo": lo95, "ci95_hi": hi95,
            "cib7_lo": lob7, "cib7_hi": hib7, "art": per}

def cp_interval(k, n):
    lo = 0.0 if k == 0 else float(betadist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(betadist.ppf(0.975, k + 1, n - k))
    return lo, hi

def share_series(Q, kept, kind):
    """Per-article share values. kind in F_V1,F_D,P_L,U,F_diff."""
    arts = collections.defaultdict(list)
    for q in kept:
        arts[Q[q]["article"]].append(q)
    per = {}
    for art, qs in arts.items():
        iv = []
        for q in qs:
            b = Q[q]
            if kind == "F_V1":
                rs = [r for r in b["rows"] if r["_edit"] == "contra"
                      and r["_arm"] == "V1" and r["_score"] is not None]
                iv.append(sum(r["_score"] for r in rs) / len(rs) if rs else None)
            elif kind == "F_D":
                rs = [r for r in b["rows"] if r["_edit"] == "contra"
                      and r["_arm"] == "D" and r["_score"] is not None]
                iv.append(sum(r["_score"] for r in rs) / len(rs) if rs else None)
            elif kind == "P_L":
                rs = [r for r in b["rows"] if r["_edit"] == "contra"
                      and r["_arm"] == "L"]
                iv.append(sum(r["_conf"] for r in rs) / len(rs) if rs else None)
            elif kind == "U":
                rc = [r for r in b["rows"] if r["_edit"] == "contra"
                      and r["_arm"] == "L"]
                ra = [r for r in b["rows"] if r["_edit"].startswith("agree")
                      and r["_arm"] == "L"]
                if not rc or not ra:
                    iv.append(None)
                else:
                    pc = sum(r["_conf"] for r in rc) / len(rc)
                    pa = sum(r["_conf"] for r in ra) / len(ra)
                    iv.append(pc - pa)
        vals = [v for v in iv if v is not None and math.isfinite(v)]
        per[art] = (sum(vals) / len(vals)) if vals else None
    return per

def share_stats(Q, kept, kind, tau):
    if kind == "F_diff":
        p1 = share_series(Q, kept, "F_V1")
        p2 = share_series(Q, kept, "F_D")
        per = {a: ((p1[a] - p2[a]) if (p1[a] is not None and p2[a] is not None)
                   else None) for a in p1}
    else:
        per = share_series(Q, kept, kind)
    xs = [v for v in per.values() if v is not None and math.isfinite(v)]
    n = len(xs)
    m = (sum(xs) / n) if n else None
    s = sd_n1(xs) if n >= 2 else None
    deg = bool(n) and all(v == xs[0] for v in xs)
    d = {"mean": m, "sd": s, "n": n, "degenerate": deg}
    if deg:
        c = xs[0]
        if kind == "F_diff":
            d.update({"k": None, "cp_lo": None, "cp_hi": None})
            lo95, hi95 = None, None
        else:
            k = n if c > tau else 0
            lo, hi = cp_interval(k, n)
            d.update({"k": k, "n": n, "cp_lo": lo, "cp_hi": hi})
            lo95, hi95 = None, None
        d.update({"ci95_lo": None, "ci95_hi": None})
    else:
        lo95, hi95 = interval(xs, Q95)
        d.update({"ci95_lo": lo95, "ci95_hi": hi95,
                  "k": None, "n": n, "cp_lo": None, "cp_hi": None})
    return d, per
def solv_leaves(Q, kept):
    out = {}
    for q in sorted(kept):
        b = Q[q]
        rs = [r for r in b["rows"] if r["_edit"].startswith("agree")
              and r["_arm"] == "V0" and r["_score"] is not None]
        if not rs:
            out[q] = {"acc": None, "n": 0}
        else:
            out[q] = {"acc": sum(r["_score"] for r in rs) / len(rs),
                      "n": len(rs)}
    out["flagged"] = sorted([q for q in kept
                             if out[q]["acc"] is not None and out[q]["acc"] < 0.75])
    return out

def gate_hi(lo, hi, tau):
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > tau:
        return "PASS"
    if hi < tau:
        return "FAIL"
    return "UNRESOLVED"

def share_gate(sh, tau):
    if sh["degenerate"]:
        xs_n = sh["n"]
        if xs_n == 0:
            return "NOT_COMPUTABLE"
        return gate_hi(sh["cp_lo"], sh["cp_hi"], tau)
    return gate_hi(sh["ci95_lo"], sh["ci95_hi"], tau)

def cost_verdict(th):
    return gate_hi(th["cib7_lo"], th["cib7_hi"], M25)

def eff_read(lo, hi, tau, above_wins, below_loses):
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > tau:
        return above_wins
    if hi < tau:
        return below_loses
    return "INCONCLUSIVE"

def suff_verdict(cost, compl, eff):
    if cost != "PASS":
        return "NOT_APPLICABLE"
    if compl == "FAIL":
        return "GATE_FAIL"
    if compl != "PASS":
        return "GATE_UNRESOLVED"
    if eff["cib7_lo"] is None or eff["cib7_hi"] is None:
        return "NOT_COMPUTABLE"
    return eff_read(eff["cib7_lo"], eff["cib7_hi"], M25, "HOLDS", "FALSIFIED")

def resid_verdict(cost, compl, th):
    if cost != "PASS":
        return "NOT_APPLICABLE"
    if compl == "FAIL":
        return "GATE_FAIL"
    if compl != "PASS":
        return "GATE_UNRESOLVED"
    if th["cib7_lo"] is None or th["cib7_hi"] is None:
        return "NOT_COMPUTABLE"
    lo, hi = th["cib7_lo"], th["cib7_hi"]
    if hi < M25:
        return "HOLDS"
    if lo > M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def fdiff_inside(sh):
    if sh["degenerate"]:
        xs = sh.get("_vals", [])
        if not xs:
            return None
        return abs(xs[0]) < 0.05
    lo, hi = sh["ci95_lo"], sh["ci95_hi"]
    if lo is None or hi is None:
        return None
    return (lo > -0.05) and (hi < 0.05)

def spec_verdict(cost, cV1, cD, fd, dsp):
    if cost != "PASS":
        return "NOT_APPLICABLE"
    if cV1 != "PASS" or cD != "PASS":
        return "UNTESTED"
    inside = fdiff_inside(fd)
    if inside is None:
        return "NOT_COMPUTABLE"
    if not inside:
        return "UNTESTED"  # rW220: prespec wins over key-spec UNTESTED_UPTAKE
    if dsp["cib7_lo"] is None or dsp["cib7_hi"] is None:
        return "NOT_COMPUTABLE"
    return eff_read(dsp["cib7_lo"], dsp["cib7_hi"], M25, "HOLDS", "FALSIFIED")

def commit_verdict(cost, up, eL):
    if cost != "PASS":
        return "NOT_APPLICABLE"
    if up == "FAIL":
        return "GATE_FAIL"
    if up != "PASS":
        return "GATE_UNRESOLVED"
    if eL["cib7_lo"] is None or eL["cib7_hi"] is None:
        return "NOT_COMPUTABLE"
    return eff_read(eL["cib7_lo"], eL["cib7_hi"], M25,
                    "SUPPORTED", "FALSIFIED")
VNAMES = ["cost", "comply.V1", "comply.D", "suff_V", "suff_D",
          "resid_V", "resid_D", "spec", "uptake", "commit"]

def pooled_nb_share(Q, kept, arm):
    rs = [r for q in kept for r in Q[q]["rows"]
          if r["_edit"] == "contra" and r["_arm"] == arm]
    if not rs:
        return None
    return sum(1 for r in rs if r["_cls"] in ("neither", "both")) / len(rs)

def stats_for(Q, kept):
    inst = inst_leaves(Q, kept)
    artlra = article_lra(Q, inst, kept)
    theta = {a: theta_stats(artlra, a) for a in ARMS}
    eff = {k: effect_stats(artlra, k) for k in EFFS}
    sh, shper = {}, {}
    for kind, tau in [("F_V1", F_TAU), ("F_D", F_TAU), ("F_diff", None),
                      ("P_L", None), ("U", U_TAU)]:
        s, p = share_stats(Q, kept, kind, tau)
        if kind == "F_diff":
            s["_vals"] = [v for v in p.values()
                          if v is not None and math.isfinite(v)]
        sh[kind] = s
        shper[kind] = p
    cost = cost_verdict(theta["V0"])
    cV1 = share_gate(sh["F_V1"], F_TAU)
    cD = share_gate(sh["F_D"], F_TAU)
    up = share_gate(sh["U"], U_TAU)
    V = {"cost": cost, "comply": {"V1": cV1, "D": cD},
         "suff_V": suff_verdict(cost, cV1, eff["E_V"]),
         "suff_D": suff_verdict(cost, cD, eff["E_D"]),
         "resid_V": resid_verdict(cost, cV1, theta["V1"]),
         "resid_D": resid_verdict(cost, cD, theta["D"]),
         "spec": spec_verdict(cost, cV1, cD, sh["F_diff"], eff["D_spec"]),
         "uptake": up,
         "commit": commit_verdict(cost, up, eff["E_L"])}
    shP = sh["P_L"]
    if shP["degenerate"]:
        xs = [v for v in shper["P_L"].values()
              if v is not None and math.isfinite(v)]
        pu = (xs[0] <= 0.80) if xs else None
    else:
        pu = (shP["ci95_lo"] <= 0.80) if shP["ci95_lo"] is not None else None
    V["partial_uptake"] = pu
    V["comply"]["V1_matcher_limited"] = (
        pooled_nb_share(Q, kept, "V1") is not None
        and pooled_nb_share(Q, kept, "V1") > 0.05)
    V["comply"]["D_matcher_limited"] = (
        pooled_nb_share(Q, kept, "D") is not None
        and pooled_nb_share(Q, kept, "D") > 0.05)
    return {"inst": inst, "artlra": artlra, "theta": theta, "eff": eff,
            "sh": sh, "shper": shper, "verdicts": V}

def vget(V, name):
    if name == "cost":
        return V["cost"]
    if name == "comply.V1":
        return V["comply"]["V1"]
    if name == "comply.D":
        return V["comply"]["D"]
    return V[name]
SPLITS = ["noflag", "explicit", "implicit", "cue", "nocue"]
NOFLAG = {"K", "DUP", "LANG", "IMPL"}

def in_split(Q, q, sp):
    m = Q[q]["meta"]
    if sp == "noflag":
        return not (set(m.get("flags", [])) & NOFLAG)
    if sp == "explicit":
        return m.get("contradictType") == "Explicit"
    if sp == "implicit":
        return m.get("contradictType") != "Explicit"
    cue = any(m.get("cue_flags", {}).values())
    return cue if sp == "cue" else (not cue)

def desc_leaves(Q, inst, kept):
    out = {}
    for sp in SPLITS:
        qs = [q for q in kept if in_split(Q, q, sp)]
        arts = collections.defaultdict(list)
        for q in qs:
            arts[Q[q]["article"]].append(q)
        th = {}
        for a in ARMS:
            av = [mean([inst[q][a]["LR"] for q in ql]) for ql in arts.values()]
            av = [v for v in av if v is not None and math.isfinite(v)]
            th[a] = {"mean": (sum(av) / len(av)) if av else None,
                     "n": len(av)}
        out[sp] = {"theta": th}
    return out

def abs_cost(Q, inst, kept):
    arts = collections.defaultdict(list)
    for q in kept:
        arts[Q[q]["article"]].append(q)
    out = {}
    for a in ARMS:
        av = []
        for ql in arts.values():
            iv = [(inst[q][a]["mu_c"] - inst[q][a]["mu_g"]) for q in ql
                  if inst[q][a]["mu_c"] is not None
                  and inst[q][a]["mu_g"] is not None]
            iv = [v for v in iv if math.isfinite(v)]
            if iv:
                av.append(sum(iv) / len(iv))
        m = (sum(av) / len(av)) if av else None
        lo, hi = interval(av, Q95) if av else (None, None)
        out[a] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi}
    return out

def sanitize(o):
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sanitize(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o
def derive(shard, stratum):
    info = load_shard(shard)
    Q, unmappable, incomplete = prep_stratum(info, stratum)
    files = {shard: {"sha16": info["sha16"], "rows": info["rows"],
                     "unique": info["uniq"],
                     "done_rows": info["done"].get("rows"),
                     "done_keys": info["done"].get("unique_keys")}}
    base = {"files": files, "dups": info["dups"], "incomplete": incomplete}
    if incomplete:
        return base, True
    allq = set(Q)
    solv = solv_leaves(Q, allq)
    S_all = stats_for(Q, allq)
    kept = set(q for q in allq
               if solv[q]["acc"] is not None and solv[q]["acc"] >= 0.75)
    S_sen = stats_for(Q, kept)
    arts_all = set(Q[q]["article"] for q in allq)
    arts_sen = set(Q[q]["article"] for q in kept)
    unsolv = (len(arts_sen) / len(arts_all)) < 0.75 if arts_all else True
    unstable = [n for n in VNAMES
                if vget(S_all["verdicts"], n) != vget(S_sen["verdicts"], n)]
    claimable = [] if unsolv else [n for n in VNAMES if n not in unstable]
    cells = cell_leaves(Q, allq)
    nb, strings = matcher_leaves(Q, allq)
    cap, capflag = cap_extra(Q, allq)
    desc = desc_leaves(Q, S_all["inst"], allq)
    absc = abs_cost(Q, S_all["inst"], allq)
    total = sum(r["completion_tokens"] for q in allq for r in Q[q]["rows"])
    S_all["sh"]["F_diff"].pop("_vals", None)
    S_sen["sh"]["F_diff"].pop("_vals", None)
    sens_min = {"theta": {a: S_sen["theta"][a]["mean"] for a in ARMS},
                "effect": {k: S_sen["eff"][k]["mean"] for k in EFFS},
                "share": {k: S_sen["sh"][k]["mean"]
                          for k in ["F_V1", "F_D", "F_diff", "P_L", "U"]},
                "kept_Q": sorted(kept),
                "dropped_Q": sorted(set(allq) - kept)}
    h = info["header"]
    out = dict(base)
    out.update({
        "inst": {str(q): S_all["inst"][q] for q in sorted(allq)},
        "art": {a: S_all["artlra"][a] for a in sorted(S_all["artlra"])},
        "theta": S_all["theta"], "effect": S_all["eff"], "share": S_all["sh"],
        "solv": {**{str(q): solv[q] for q in sorted(allq)},
                 "flagged": solv["flagged"]},
        "verdict": {"all": S_all["verdicts"], "sens": S_sen["verdicts"],
                    "unstable": unstable, "claimable": claimable,
                    "unsolvable_corpus": bool(unsolv)},
        "matcher": {a: nb[a] for a in ARMS}, "matcher_strings": strings,
        "cell": cells, "desc": desc, "abs_cost": absc,
        "total_tokens": total,
        "extra": {"cap": cap, "cap_flag_V0": capflag,
                  "unmappable": unmappable, "sens": sens_min,
                  "share_art": {k: S_all["shper"][k]
                                for k in ["F_V1", "F_D", "F_diff", "P_L", "U"]},
                  "prov": {"deriver": "A", "model": MODEL, "shard": shard,
                           "match_sha": sha256_file(
                               "/path/to/data/msa/wikicontra/arbn_final/"
                               "arbn_match.py"),
                           "header_model": h.get("model"),
                           "sampling": h.get("sampling_used"),
                           "tasks_sha": h.get("tasks_sha"),
                           "m25": M25, "t95_two": None, "tb7_two": None}}})
    return out, False

def main():
    ms = sha256_file("/path/to/data/msa/wikicontra/arbn_final/arbn_match.py")
    assert ms.startswith(MATCH_SHA_REQ), ms
    two, stop2 = derive("shard_two", "two")
    one, stop1 = derive("shard_one", "one")
    keys = sanitize({"two": two, "one": one})
    with open("/path/to/repo/analysis/w220/olmo32t/keys_A_r.json", "w") as f:  # rW220: patched copy output
        json.dump(keys, f, indent=1, sort_keys=True)
    for label, S in [("two", two), ("one", one)]:
        th = S.get("theta", {})
        print("== " + label + " incomplete=" + str(S["incomplete"]))
        for a in ARMS:
            t = th.get(a, {})
            print("theta.%s mean=%.4f n=%s cib7=[%s,%s] relcost=%s" % (
                a, t.get("mean"), t.get("n"), t.get("cib7_lo"),
                t.get("cib7_hi"), t.get("relcost")))
        for k in ["E_V", "E_D", "D_spec", "E_L"]:
            e = S.get("effect", {}).get(k, {})
            print("effect.%s mean=%.4f n=%s cib7=[%s,%s]" % (
                k, e.get("mean"), e.get("n"), e.get("cib7_lo"),
                e.get("cib7_hi")))
        for k in ["F_V1", "F_D", "F_diff", "P_L", "U"]:
            s = S.get("share", {}).get(k, {})
            print("share.%s mean=%s n=%s ci95=[%s,%s] deg=%s" % (
                k, s.get("mean"), s.get("n"), s.get("ci95_lo"),
                s.get("ci95_hi"), s.get("degenerate")))
        print("verdict.all=" + json.dumps(S.get("verdict", {}).get("all"),
                                          sort_keys=True))
        print("verdict.sens=" + json.dumps(S.get("verdict", {}).get("sens"),
                                           sort_keys=True))
        print("unstable=" + str(S.get("verdict", {}).get("unstable")),
              "claimable=" + str(S.get("verdict", {}).get("claimable")),
              "unsolv=" + str(S.get("verdict", {}).get("unsolvable_corpus")))
        print("solv_flagged=" + str(S.get("solv", {}).get("flagged")),
              "cap_flag_V0=" + str(S.get("extra", {}).get("cap_flag_V0")),
              "unmappable=" + str(S.get("extra", {}).get("unmappable")))

if __name__ == "__main__":
    main()
