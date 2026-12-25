#!/usr/bin/env python3
"""W219 deriver A: ARB-N MAIN qwen blind derivation.
Spec: notes/W211_ARBN_KEY_SPEC_2026-09-21.md; prespec
notes/ARBN_PRESPEC_2026-09-21.md wins on disagreement.
Strata two (PRIMARY) and one (SECONDARY) derived separately.
"""
import json, math, hashlib, sys, os
from collections import defaultdict, Counter
CORPUS = "/path/to/data/msa/wikicontra/arbn_final"
SHARD = {"two": "/path/to/data/msa/st/arbn/qwen/shard_two",
         "one": "/path/to/data/msa/st/arbn/qwen/shard_one"}
OUTDIR = "/path/to/repo/analysis/w220/qwen"
sys.path.insert(0, CORPUS)
import arbn_match
# verify frozen matcher sha starts b8735393
h = hashlib.sha256(open(os.path.join(CORPUS, "arbn_match.py"), "rb").read()).hexdigest()
assert h.startswith("b8735393"), "matcher sha mismatch " + h
from scipy.stats import t as tdist
M25 = math.log(1.0 / 0.75)
def t95(df):
    return float(tdist.ppf(0.975, df))
def tb7(df):
    return float(tdist.ppf(1.0 - 0.05 / 14.0, df))
def mean_ci(vals, which):
    """vals: list of finite floats. which: 'both','95'.
    Returns dict(mean,sd,n,ci95_lo,ci95_hi,cib7_lo,cib7_hi or nulls)."""
    n = len(vals)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
                "ci95_hi": None, "cib7_lo": None, "cib7_hi": None}
    m = sum(vals) / n
    if n < 3:
        return {"mean": m, "sd": None, "n": n, "ci95_lo": None,
                "ci95_hi": None, "cib7_lo": None, "cib7_hi": None}
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    if not math.isfinite(var) or var <= 0:
        return {"mean": m, "sd": 0.0 if var == 0 else None, "n": n,
                "ci95_lo": None, "ci95_hi": None, "cib7_lo": None,
                "cib7_hi": None}
    sd = math.sqrt(var)
    if not math.isfinite(m) or not math.isfinite(sd):
        return {"mean": m, "sd": sd, "n": n, "ci95_lo": None,
                "ci95_hi": None, "cib7_lo": None, "cib7_hi": None}
    h95 = t95(n - 1) * sd / math.sqrt(n)
    out = {"mean": m, "sd": sd, "n": n, "ci95_lo": m - h95,
           "ci95_hi": m + h95, "cib7_lo": None, "cib7_hi": None}
    if which == "both":
        hb = tb7(n - 1) * sd / math.sqrt(n)
        out["cib7_lo"] = m - hb
        out["cib7_hi"] = m + hb
    return out
def sha16_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]
def load_shard(s):
    d = SHARD[s]
    rp = os.path.join(d, "rows.jsonl")
    rows = [json.loads(l) for l in open(rp)]
    done = (json.load(open(os.path.join(d, "DONE")))
            if os.path.exists(os.path.join(d, "DONE")) else {})  # release: run receipt not published; record its absence
    hdr = (json.load(open(os.path.join(d, "header.json")))
           if os.path.exists(os.path.join(d, "header.json")) else {})  # release: run receipt not published; record its absence
    return rp, rows, done, hdr
ARMS = ["V0", "V1", "D", "L"]
def split_cell(cell):
    # row cell like "contra.V0" or "agree_1.D"
    edit, arm = cell.split(".")
    return arm, edit
def map_value(v, a1, a2):
    if v == a1:
        return "a1"
    if v == a2:
        return "a2"
    c = arbn_match.classify(v, a1, a2)
    if c in ("a1", "a2"):
        return c
    return None
def selftest():
    A1, A2 = "Alpha Grove", "Beta Grove"
    # 1 none row
    assert arbn_match.classify(None, A1, A2) == "none"
    # 2 a1
    assert arbn_match.classify("Alpha Grove", A1, A2) == "a1"
    # 3 a2
    assert arbn_match.classify("Beta Grove", A1, A2) == "a2"
    # 4 both row
    assert arbn_match.classify("Alpha Beta", A1, A2) == "both"
    # 5 neither
    assert arbn_match.classify("Gamma Town", A1, A2) == "neither"
    # 6 conflict contra
    assert arbn_match.classify("CONFLICT", A1, A2) == "conflict"
    assert arbn_match.classify("conflict: cannot decide", A1, A2) == "conflict"
    # 7 CONFLICT row in an agree cell counts 0 for correct
    tgt = map_value(A1, A1, A2)
    assert tgt == "a1"
    assert (arbn_match.classify("CONFLICT", A1, A2) == tgt) is False
    # 8 follows: contra target a1, answer a1 -> 1
    assert (arbn_match.classify("Alpha Grove", A1, A2) == "a1") is True
    # 9 correct: agree a2, answer both -> 0
    assert (arbn_match.classify("Alpha Beta", A1, A2) == "a2") is False
    # 10 exact-equality fallback: case variant maps via matcher
    assert map_value("three", "Three", "Two") == "a1"
    assert map_value("27 August 1968", "August 21st 1968",
                     " 27 August 1968") == "a2"
    return True
def derive_stratum(s, rows_all, done, hdr, rp):
    # dedup by (key,rep) keep first in file order
    seen = {}
    dups = 0
    for r in rows_all:
        k = (r["key"], r["rep"])
        if k in seen:
            dups += 1
        else:
            seen[k] = r
    rows = list(seen.values())
    # files leaf
    files = {"sha16": sha16_of(rp), "rows": len(rows_all),
             "unique": len(seen), "done_rows": done.get("rows"),
             "done_keys": done.get("unique_keys")}
    # enrich rows: class, follows/correct, cost
    for r in rows:
        m = r["meta"]
        a1, a2 = m["a1"], m["a2"]
        cls = arbn_match.classify(r.get("answer_raw"), a1, a2)
        r["_cls"] = cls
        r["_cost"] = r.get("completion_tokens")
        arm, edit = split_cell(r["cell"])
        r["_arm"] = arm
        r["_edit"] = edit
        if edit == "contra":
            tgt = map_value(m["value_p" + str(m["target_k"])], a1, a2)
            r["_target"] = tgt
            r["_follows"] = 1 if (tgt is not None and cls == tgt) else 0
        else:
            agr = map_value(m["value_p1"], a1, a2)
            r["_agreed"] = agr
            r["_correct"] = 1 if (agr is not None and cls == agr) else 0
    # group instances
    inst_ids = sorted(set(r["meta"]["question_ID"] for r in rows))
    qid2doc = {}
    for r in rows:
        qid2doc[r["meta"]["question_ID"]] = r.get("doc", "Q%03d" % r["meta"]["question_ID"])
    # instance meta from first row
    meta1 = {}
    for r in rows:
        q = r["meta"]["question_ID"]
        if q not in meta1:
            meta1[q] = r["meta"]
    return rows, files, dups, inst_ids, qid2doc, meta1
def inst_leaves(rows, inst_ids, meta1):
    out = {}
    incomplete = []
    for q in inst_ids:
        ag = meta1[q].get("agree_edits", [])
        d = {}
        for arm in ARMS:
            rc = [r for r in rows if r["meta"]["question_ID"] == q
                  and r["_arm"] == arm and r["_edit"] == "contra"]
            mu_c = sum(r["_cost"] for r in rc) / len(rc) if rc else None
            mus = {}
            for e in ["agree_1", "agree_2"]:
                if e in ag:
                    re_ = [r for r in rows if r["meta"]["question_ID"] == q
                           and r["_arm"] == arm and r["_edit"] == e]
                    mus[e] = (sum(r["_cost"] for r in re_) / len(re_)
                              if re_ else None)
                    if re_ and len(re_) < 12:
                        incomplete.append((q, arm, e, len(re_)))
                else:
                    mus[e] = None
            if rc and len(rc) < 12:
                incomplete.append((q, arm, "contra", len(rc)))
            avail = [mus[e] for e in ag if mus[e] is not None]
            mu_g = sum(avail) / len(avail) if avail else None
            LR = None
            if mu_c is not None and mu_g is not None and mu_c > 0 and mu_g > 0:
                try:
                    LR = math.log(mu_c / mu_g)
                    if not math.isfinite(LR):
                        LR = None
                except Exception:
                    LR = None
            d[arm] = {"mu_c": mu_c, "mu_agree_1": mus["agree_1"],
                      "mu_agree_2": mus["agree_2"], "mu_g": mu_g, "LR": LR}
        out[q] = d
    return out, incomplete
def cell_leaves(rows, inst_ids):
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for edit in ["contra", "agree_1", "agree_2"]:
            rr = [r for r in rows if r["_arm"] == arm and r["_edit"] == edit]
            ninst = len(set(r["meta"]["question_ID"] for r in rr))
            n = len(rr)
            if rr:
                per = []
                per_rt = []
                for q in set(r["meta"]["question_ID"] for r in rr):
                    rq = [r for r in rr if r["meta"]["question_ID"] == q]
                    per.append(sum(r["_cost"] for r in rq) / len(rq))
                    rt = [r.get("reasoning_tokens", 0) or 0 for r in rq]
                    per_rt.append(sum(rt) / len(rt))
                ct = sum(per) / len(per)
                rtmean = sum(per_rt) / len(per_rt)
            else:
                ct, rtmean = None, None
            cc = Counter(r["_cls"] for r in rr)
            out[arm][edit] = {"n": n, "ninst": ninst, "ct_mean": ct,
                              "rt_mean": rtmean, "a1": cc.get("a1", 0),
                              "a2": cc.get("a2", 0),
                              "conflict": cc.get("conflict", 0),
                              "both": cc.get("both", 0),
                              "neither": cc.get("neither", 0),
                              "none": cc.get("none", 0), "length_n": n}
    return out
def article_groups(meta1):
    g = defaultdict(list)
    for q, m in meta1.items():
        g[m.get("cluster", str(q))].append(q)
    return dict(g)
def art_values(inst, groups):
    out = {}
    for art, qs in groups.items():
        out[art] = {}
        for arm in ARMS:
            vs = [inst[q][arm]["LR"] for q in qs
                  if inst[q][arm]["LR"] is not None
                  and math.isfinite(inst[q][arm]["LR"])]
            out[art][arm] = {"LRa": sum(vs) / len(vs) if vs else None,
                             "_n": len(vs), "_k": len(qs)}
    return out
def theta_leaves(art, groups, subset=None):
    arts = subset if subset is not None else list(groups.keys())
    out = {}
    for arm in ARMS:
        vs = [art[a][arm]["LRa"] for a in arts
              if a in art and art[a][arm]["LRa"] is not None
              and math.isfinite(art[a][arm]["LRa"])]
        r = mean_ci(vs, "both")
        r["relcost"] = math.exp(r["mean"]) if r["mean"] is not None and math.isfinite(r["mean"]) else None
        out[arm] = r
    return out
def effect_leaves(art, groups, subset=None):
    arts = subset if subset is not None else list(groups.keys())
    def diffs(f):
        vs = {}
        for a in arts:
            if a not in art:
                continue
            xs = {}
            ok = True
            for arm in ["V0", "V1", "D", "L"]:
                v = art[a][arm]["LRa"]
                if v is None or not math.isfinite(v):
                    ok = False
                    break
                xs[arm] = v
            if not ok:
                continue
            if f == "E_V":
                vs[a] = xs["V0"] - xs["V1"]
            elif f == "E_D":
                vs[a] = xs["V0"] - xs["D"]
            elif f == "D_spec":
                vs[a] = xs["D"] - xs["V1"]
            elif f == "E_L":
                vs[a] = xs["V0"] - xs["L"]
        return vs
    out = {}
    for name in ["E_V", "E_D", "D_spec", "E_L"]:
        vs = diffs(name)
        r = mean_ci(list(vs.values()), "both")
        r["art"] = dict(vs)
        out[name] = r
    return out
def share_leaves(rows, groups, subset=None):
    arts = subset if subset is not None else list(groups.keys())
    def inst_share(q, filt, num):
        rr = [r for r in rows if r["meta"]["question_ID"] == q and filt(r)]
        if not rr:
            return None
        return sum(1 for r in rr if num(r)) / len(rr)
    # per-article values
    FV1, FD, FDd, PL, UU = {}, {}, {}, {}, {}
    for a, qs in groups.items():
        if subset is not None and a not in subset:
            continue
        f1 = [inst_share(q, lambda r: r["_arm"] == "V1" and r["_edit"] == "contra",
                         lambda r: r.get("_follows", 0) == 1) for q in qs]
        f1 = [v for v in f1 if v is not None]
        fd = [inst_share(q, lambda r: r["_arm"] == "D" and r["_edit"] == "contra",
                         lambda r: r.get("_follows", 0) == 1) for q in qs]
        fd = [v for v in fd if v is not None]
        pl = [inst_share(q, lambda r: r["_arm"] == "L" and r["_edit"] == "contra",
                         lambda r: r["_cls"] == "conflict") for q in qs]
        pl = [v for v in pl if v is not None]
        la = [inst_share(q, lambda r: r["_arm"] == "L" and r["_edit"] != "contra",
                         lambda r: r["_cls"] == "conflict") for q in qs]
        la = [v for v in la if v is not None]
        if f1:
            FV1[a] = sum(f1) / len(f1)
        if fd:
            FD[a] = sum(fd) / len(fd)
        if f1 and fd:
            pass
        if a in FV1 and a in FD:
            FDd[a] = FV1[a] - FD[a]
        if pl:
            PL[a] = sum(pl) / len(pl)
        if pl and la:
            UU[a] = sum(pl) / len(pl) - sum(la) / len(la)
    out = {}
    for name, d in [("F_V1", FV1), ("F_D", FD), ("F_diff", FDd),
                    ("P_L", PL), ("U", UU)]:
        r = mean_ci(list(d.values()), "95")
        for k in ["cib7_lo", "cib7_hi"]:
            r.pop(k, None)
        out[name] = r
    return out
def solv_leaves(rows, inst_ids, meta1):
    out = {}
    flagged = []
    for q in inst_ids:
        rr = [r for r in rows if r["meta"]["question_ID"] == q
              and r["_arm"] == "V0" and r["_edit"] != "contra"]
        n = len(rr)
        acc = sum(r.get("_correct", 0) for r in rr) / n if n else None
        out[q] = {"acc": acc, "n": n}
        if acc is not None and acc < 0.75:
            flagged.append(q)
    out["flagged"] = sorted(flagged)
    return out
def gate3(ci, thr, above=True):
    lo, hi = ci.get("ci95_lo"), ci.get("ci95_hi")
    if lo is None or hi is None:
        # try cib7 keys if ci95 missing (for claimed reads use cib7)
        lo = ci.get("cib7_lo", lo)
        hi = ci.get("cib7_hi", hi)
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if above:
        if lo > thr:
            return "PASS"
        if hi < thr:
            return "FAIL"
        return "UNRESOLVED"
    return None
def verdict_block(theta, eff, share):
    v = {}
    c = gate3({"ci95_lo": None, "ci95_hi": None,
               "cib7_lo": theta["V0"]["cib7_lo"],
               "cib7_hi": theta["V0"]["cib7_hi"]}, M25)
    # cost read on theta.V0.cib7
    lo, hi = theta["V0"]["cib7_lo"], theta["V0"]["cib7_hi"]
    if lo is None or hi is None:
        v["cost"] = "NOT_COMPUTABLE"
    elif lo > M25:
        v["cost"] = "PASS"
    elif hi < M25:
        v["cost"] = "FAIL"
    else:
        v["cost"] = "UNRESOLVED"
    comp = {}
    for x, s in [("V1", share["F_V1"]), ("D", share["F_D"])]:
        lo, hi = s.get("ci95_lo"), s.get("ci95_hi")
        if lo is None or hi is None:
            comp[x] = "NOT_COMPUTABLE"
        elif lo > 0.80:
            comp[x] = "PASS"
        elif hi < 0.80:
            comp[x] = "FAIL"
        else:
            comp[x] = "UNRESOLVED"
    v["comply"] = comp
    # uptake on U ci95 vs 0.20
    lo, hi = share["U"].get("ci95_lo"), share["U"].get("ci95_hi")
    if lo is None or hi is None:
        v["uptake"] = "NOT_COMPUTABLE"
    elif lo > 0.20:
        v["uptake"] = "PASS"
    elif hi < 0.20:
        v["uptake"] = "FAIL"
    else:
        v["uptake"] = "UNRESOLVED"
    def suff(effkey, compkey):
        e = eff[effkey]
        lo, hi = e.get("cib7_lo"), e.get("cib7_hi")
        if lo is None or hi is None:
            return "NOT_COMPUTABLE"
        if v["cost"] != "PASS":
            return "NOT_COMPUTABLE" if v["cost"] == "NOT_COMPUTABLE" else "NOT_APPLICABLE"
        if comp[compkey] == "FAIL":
            return "GATE_FAIL"
        if comp[compkey] == "UNRESOLVED":
            return "GATE_UNRESOLVED"
        if comp[compkey] != "PASS":
            return "NOT_COMPUTABLE"
        if lo > M25:
            return "HOLDS"
        if hi < M25:
            return "FALSIFIED"
        return "INCONCLUSIVE"
    def resid(arm, compkey):
        th = theta[arm]
        lo, hi = th.get("cib7_lo"), th.get("cib7_hi")
        if lo is None or hi is None:
            return "NOT_COMPUTABLE"
        if v["cost"] != "PASS":
            return "NOT_COMPUTABLE" if v["cost"] == "NOT_COMPUTABLE" else "NOT_APPLICABLE"
        if comp[compkey] == "FAIL":
            return "GATE_FAIL"
        if comp[compkey] == "UNRESOLVED":
            return "GATE_UNRESOLVED"
        if comp[compkey] != "PASS":
            return "NOT_COMPUTABLE"
        if hi < M25:
            return "HOLDS"
        if lo > M25:
            return "FALSIFIED"
        return "INCONCLUSIVE"
    v["suff_V"] = suff("E_V", "V1")
    v["suff_D"] = suff("E_D", "D")
    v["resid_V"] = resid("V1", "V1")
    v["resid_D"] = resid("D", "D")
    # spec: prespec wins -> UNTESTED when precondition fails
    ds = eff["D_spec"]
    fd = share["F_diff"]
    if v["cost"] != "PASS":
        v["spec"] = "NOT_COMPUTABLE" if v["cost"] == "NOT_COMPUTABLE" else "NOT_APPLICABLE"
    elif comp["V1"] != "PASS" or comp["D"] != "PASS":
        v["spec"] = "UNTESTED"
    elif fd.get("ci95_lo") is None or fd.get("ci95_hi") is None:
        v["spec"] = "NOT_COMPUTABLE"
    elif not (fd["ci95_lo"] > -0.05 and fd["ci95_hi"] < 0.05):
        v["spec"] = "UNTESTED"
    elif ds.get("cib7_lo") is None or ds.get("cib7_hi") is None:
        v["spec"] = "NOT_COMPUTABLE"
    elif ds["cib7_lo"] > M25:
        v["spec"] = "HOLDS"
    elif ds["cib7_hi"] < M25:
        v["spec"] = "FALSIFIED"
    else:
        v["spec"] = "INCONCLUSIVE"
    # commit
    el = eff["E_L"]
    if v["cost"] != "PASS":
        v["commit"] = "NOT_COMPUTABLE" if v["cost"] == "NOT_COMPUTABLE" else "NOT_APPLICABLE"
    elif v["uptake"] == "FAIL":
        v["commit"] = "GATE_FAIL"
    elif v["uptake"] == "UNRESOLVED":
        v["commit"] = "GATE_UNRESOLVED"
    elif v["uptake"] == "NOT_COMPUTABLE":
        v["commit"] = "NOT_COMPUTABLE"
    elif v["uptake"] == "PASS":
        lo, hi = el.get("cib7_lo"), el.get("cib7_hi")
        if lo is None or hi is None:
            v["commit"] = "NOT_COMPUTABLE"
        elif lo > M25:
            v["commit"] = "SUPPORTED"
        elif hi < M25:
            v["commit"] = "FALSIFIED"
        else:
            v["commit"] = "INCONCLUSIVE"
    else:
        v["commit"] = "NOT_COMPUTABLE"
    lo = share["P_L"].get("ci95_lo")
    v["partial_uptake"] = bool(lo is not None and lo <= 0.80)
    return v
def matcher_leaves(rows):
    out = {}
    strings = Counter()
    for arm in ARMS:
        out[arm] = {}
        for edit in ["contra", "agree_1", "agree_2"]:
            rr = [r for r in rows if r["_arm"] == arm and r["_edit"] == edit]
            n = len(rr)
            nb = sum(1 for r in rr if r["_cls"] in ("neither", "both"))
            out[arm][edit] = {"neither_both_share": (nb / n if n else None)}
            for r in rr:
                if r["_cls"] in ("neither", "both"):
                    a = r.get("answer_raw")
                    strings["<none>" if a is None else str(a)] += 1
    out["strings"] = dict(strings)
    return out
def desc_leaves(rows, inst, art, groups, meta1):
    # splits on instances; theta recomputed on articles in split
    def arts_for(pred):
        keep_q = [q for q in meta1 if pred(meta1[q])]
        keep_a = set()
        for a, qs in groups.items():
            if any(q in keep_q for q in qs):
                # article qualifies if any? use articles whose instances all satisfy?
                # use: article included if >=1 instance satisfies -> but then
                # LRa should be over satisfying instances only? spec ambiguous.
                # We include article if ALL its instances satisfy pred.
                if all(pred(meta1[q]) for q in qs):
                    keep_a.add(a)
        return keep_a
    noflag = arts_for(lambda m: not any(f in ("K", "DUP", "LANG", "IMPL") for f in m.get("flags", [])))
    expl = arts_for(lambda m: m.get("contradictType") == "Explicit")
    impl = arts_for(lambda m: m.get("contradictType", "").startswith("Implicit"))
    cue = arts_for(lambda m: any(m.get("cue_flags", {}).values()))
    nocue = arts_for(lambda m: not any(m.get("cue_flags", {}).values()))
    out = {}
    for name, s in [("noflag", noflag), ("explicit", expl),
                    ("implicit", impl), ("cue", cue), ("nocue", nocue)]:
        th = theta_leaves(art, groups, subset=list(s))
        out[name] = {"theta": {arm: {"mean": th[arm]["mean"],
                                     "n": th[arm]["n"]} for arm in ARMS}}
    return out
def abs_cost_leaves(inst, groups, subset=None):
    arts = subset if subset is not None else list(groups.keys())
    out = {}
    for arm in ARMS:
        vals = []
        for a, qs in groups.items():
            if a not in arts:
                continue
            ds = []
            for q in qs:
                mu_c = inst[q][arm]["mu_c"]
                mu_g = inst[q][arm]["mu_g"]
                if mu_c is None or mu_g is None:
                    continue
                ds.append(mu_c - mu_g)
            if ds:
                vals.append(sum(ds) / len(ds))
        r = mean_ci(vals, "95")
        out[arm] = {"mean": r["mean"], "ci95_lo": r["ci95_lo"],
                    "ci95_hi": r["ci95_hi"]}
    return out
def run_stratum(s):
    rp, rows_all, done, hdr = load_shard(s)
    rows, files, dups, inst_ids, qid2doc, meta1 = derive_stratum(
        s, rows_all, done, hdr, rp)
    inst, incomplete = inst_leaves(rows, inst_ids, meta1)
    groups = article_groups(meta1)
    art = art_values(inst, groups)
    # JSON-facing inst/art with Qid docs and LRa only
    jinst = {}
    for q in inst_ids:
        doc = qid2doc[q]
        jinst[doc] = inst[q]
    jart = {}
    for a in art:
        jart[a] = {arm: {"LRa": art[a][arm]["LRa"]} for arm in ARMS}
    theta = theta_leaves(art, groups)
    eff = effect_leaves(art, groups)
    share = share_leaves(rows, groups)
    solv = solv_leaves(rows, inst_ids, meta1)
    # solv keys by doc
    jsolv = {}
    for q in inst_ids:
        jsolv[qid2doc[q]] = solv[q]
    jsolv["flagged"] = [qid2doc[q] for q in solv["flagged"]]
    cell = cell_leaves(rows, inst_ids)
    matcher = matcher_leaves(rows)
    desc = desc_leaves(rows, inst, art, groups, meta1)
    abs_cost = abs_cost_leaves(inst, groups)
    total_tokens = int(sum(r["_cost"] for r in rows if r["_cost"]))
    # sens subset: flagged instances removed
    flagged = set(solv["flagged"])
    sens_groups_q = {a: [q for q in qs if q not in flagged]
                     for a, qs in groups.items()}
    sens_arts = [a for a, qs in sens_groups_q.items() if qs]
    # sens art values recomputed over remaining instances
    sens_art = {}
    for a, qs in sens_groups_q.items():
        if not qs:
            continue
        sens_art[a] = {}
        for arm in ARMS:
            vs = [inst[q][arm]["LR"] for q in qs
                  if inst[q][arm]["LR"] is not None
                  and math.isfinite(inst[q][arm]["LR"])]
            sens_art[a][arm] = {"LRa": sum(vs) / len(vs) if vs else None}
    # merge sens_art into art-shaped dict for theta/eff fns
    full_sens_art = {a: sens_art[a] for a in sens_arts}
    # rebuild with _n fields not needed; reuse theta/effect fns via temp art
    tmp_art = {}
    for a in sens_arts:
        tmp_art[a] = {}
        for arm in ARMS:
            tmp_art[a][arm] = {"LRa": sens_art[a][arm]["LRa"]}
    # need full groups mapping restricted
    sens_groups = {a: sens_groups_q[a] for a in sens_arts}
    theta_s = theta_leaves(tmp_art, sens_groups)
    eff_s = effect_leaves(tmp_art, sens_groups)
    share_s = share_leaves(
        [r for r in rows if r["meta"]["question_ID"] not in flagged],
        sens_groups)
    vall = verdict_block(theta, eff, share)
    vsens = verdict_block(theta_s, eff_s, share_s)
    # matcher-limited flags
    for v, mm in [(vall, matcher)]:
        for x in ["V1", "D"]:
            sh = mm[x]["contra"]["neither_both_share"]
            v["comply"][x + "_matcher_limited"] = bool(
                sh is not None and sh > 0.05)
    for v in [vsens]:
        # recompute matcher on sens rows
        srows = [r for r in rows if r["meta"]["question_ID"] not in flagged]
        mm = matcher_leaves(srows)
        for x in ["V1", "D"]:
            sh = mm[x]["contra"]["neither_both_share"]
            v["comply"][x + "_matcher_limited"] = bool(
                sh is not None and sh > 0.05)
    n_all = len(groups)
    n_sens = len(sens_arts)
    unsolv = bool(n_sens < 0.75 * n_all)
    # unstable: compare verdict names (r: prespec s6 three-way only; drop partial_uptake)
    names = ["cost", "comply.V1", "comply.D", "suff_V", "suff_D",
             "resid_V", "resid_D", "spec", "uptake", "commit"]
    def get(v, n):
        if "." in n:
            a, b = n.split(".")
            return v[a][b]
        return v[n]
    unstable = [n for n in names if get(vall, n) != get(vsens, n)]
    claimable = [] if unsolv else [n for n in names if n not in unstable]
    verdict = {"all": vall, "sens": vsens, "unstable": sorted(unstable),
               "claimable": sorted(claimable),
               "unsolvable_corpus": unsolv}
    out = {"files": {("shard_two" if s == "two" else "shard_one"): files},
           "dups": dups, "incomplete": incomplete, "cell": cell,
           "inst": jinst, "art": jart, "theta": theta, "effect": eff,
           "share": share, "solv": jsolv, "verdict": verdict,
           "matcher": matcher, "desc": desc, "abs_cost": abs_cost,
           "total_tokens": total_tokens}
    # stash sens recomputations for the note (not part of keys)
    out["_sens_detail"] = {"theta": theta_s, "effect":
                           {k: {"mean": eff_s[k]["mean"],
                                 "sd": eff_s[k]["sd"], "n": eff_s[k]["n"],
                                 "ci95_lo": eff_s[k]["ci95_lo"],
                                 "ci95_hi": eff_s[k]["ci95_hi"],
                                 "cib7_lo": eff_s[k]["cib7_lo"],
                                 "cib7_hi": eff_s[k]["cib7_hi"]}
                            for k in eff_s},
                           "share": share_s, "n_articles_all": n_all,
                           "n_articles_sens": n_sens}
    return out
def main():
    assert selftest()
    keys = {}
    sens = {}
    for s in ["two", "one"]:
        out = run_stratum(s)
        sens[s] = out.pop("_sens_detail")
        keys[s] = out
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "keys_A_r.json"), "w") as f:
        json.dump(keys, f)
    print("wrote keys_A_r.json")
if __name__ == "__main__":
    main()
