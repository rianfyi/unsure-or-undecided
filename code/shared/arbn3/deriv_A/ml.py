"""Leg-Q stage (spec 5)."""
import os
import js
import bd
import md_lq
import hf
from lq import h6 as _h6, commit as _commit, run_frozen, copy_legq
def legq(M, L, hs, F, recs, tasks, H, reg, root, outdir, rdiv_na):
    mx = reg["models"][M]["max_tokens"]
    import id as _id
    _id.qd(tasks["legq"])
    g = bd.grade_qd(recs["legq"], tasks["legq"], H, mx)
    ldir = os.path.join(outdir, "legq_%s" % M)
    rows = []
    KK = ("text", "model", "rep", "completion_tokens", "reasoning_tokens",
          "answer_tokens", "thinking", "think_closed", "finish_reason")
    for (k, rep), r in recs["legq"]["unique"].items():
        t = dict(tasks["legq"].get(k, {}))
        for kk in KK:
            if kk in r:
                t[kk] = r[kk]
        rows.append(t)
    cp = copy_legq(rows, ldir)
    qa = os.path.join(root, "analysis/arbq/deriv_%s/arbq_confirm.py")
    fr = run_frozen(qa % "A", qa % "B", ldir, ldir)
    fz = {}
    for LL in ("A", "B"):
        o = fr[LL]
        for h in ("H1", "H2", "H3p", "H4", "H5"):
            hh = (o.get("hypotheses") or {}).get(h, {})
            if not hh and LL == "B":
                hh = (o.get("hypotheses") or {}).get("H3'", {})
            fz[(LL, h)] = {"p": hh.get("p_max"), "holm": hh.get("holm_reject")}
    A = fr["A"]
    cl = {c["hyp"] + "." + c["stratum"] + "." + c["arm"]: c.get("p")
          for c in A.get("constituents", [])}
    ec = {}
    for hh, ss, aa in [("H1", "N", "ET-1"), ("H1", "N", "ET-2"),
                       ("H1", "M", "ET-1"), ("H1", "M", "ET-2"),
                       ("H3p", "E", "ET-1"), ("H3p", "E", "ET-2"),
                       ("H4", "N", "ET-1"), ("H4", "N", "ET-2")]:
        kk = "%s.%s.%s" % (hh, ss, aa)
        ec[kk] = cl.get(kk)
    assert len(ec) == 8 and all(v is not None for v in ec.values()), "ET-core"
    ep = max(v if v is not None else 1.0 for v in ec.values())
    er = "HOLDS" if ep < 0.025 else "NOT_HELD"
    hs["ETcore"] = {"rule": er, "p": ep, "hold": er == "HOLDS", "rev": False}
    L["H.ETcore"] = {"rule": er, "p": ep, "verdict": er, "omitted": False,
                     "labels": [], "hold": er == "HOLDS", "rev": False,
                     "holm": None, "quoted": None,
                     "rdiv": "R n/a" if rdiv_na else False}
    h6 = {}
    for w in ("R2", "R3"):
        for b in ("C", "R"):
            h6[(w, b)] = _h6(md_lq.h6w(g, tasks["legq"], b, w), b,
                             1, 0.28768207245178085)
    M25 = 0.28768207245178085
    for w in ("R2", "R3"):
        for b in ("C", "R"):
            L["H.H6.%s.%s" % (w, b)] = dict(h6[(w, b)])
    hC = h6[("R2", "C")]["hold"] and h6[("R3", "C")]["hold"]
    hR = h6[("R2", "R")]["hold"] and h6[("R3", "R")]["hold"]
    ubs = [h6[(w, "C")]["ub"] for w in ("R2", "R3")]
    rC = all(u is not None and u < M25 for u in ubs)
    rd = "R n/a" if rdiv_na else bool(hC != hR)
    rule = "HOLDS" if (hC and not rd) else ("REVERSED" if rC else "INCONCLUSIVE")
    if rd and rd != "R n/a":
        rule = "INCONCLUSIVE"
    ps = [h6[(w, b)]["p"] if h6[(w, b)]["p"] is not None else 1.0
          for w in ("R2", "R3") for b in ("C", "R")]
    hs["H6"] = {"rule": rule, "p": max(ps), "hold": rule == "HOLDS",
                "rev": rule == "REVERSED"}
    for w in ("R2", "R3"):
        ub = h6[(w, "C")]["ub"]
        raw = bool(ub is not None and ub < M25)
        F["F7.%s" % w] = hf.f_entry({"defined": ub is not None, "raw": raw,
                                     "withheld": False, "fires": raw,
                                     "unsolv": False, "bound": ub,
                                     "ratio": None, "rdiv": rd})
    cm = {}
    for s in ("N", "M"):
        c = _commit(md_lq.commitw(g, s))
        cm[s] = dict(c, theta=None, lb=None, ub=None)
    L.update(md_lq.assemble(cp, {LL: {h: fz[(LL, h)] for h in
                                      ("H1", "H2", "H3p", "H4", "H5")}
                                 for LL in ("A", "B")}, ec, h6, cm))
    return g
