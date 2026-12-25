#!/usr/bin/env python3
"""W225 P1 blind deriver A for nemo30b (Owner Fable 5.1; spec before any P1 row).

Reads ONLY the key spec, ARB addendum (wins on conflict), P1 receipt, and the
Answer-classes section of the ARBC key spec. Derives arbc / arbn_two / arbn_one
separately; nothing pooled. M = nemo30b. Zero GPU (python3+scipy).

Resolutions (also in code): P1 task meta.cell keeps a stale _D suffix, so arm
comes from row meta.arm (== top-level key/cell suffix). ARBC e1 = gold =
Entry-1 value (verified on all contra tasks); agree gold = common value.
eq() compares norm(answer) vs norm(gold) (Decimal exact else casefold).
ARBN p1class: exact value_p1==a1/a2 else arbn_match.classify (needed for case
variants e.g. 'three'/'Three'). ARBN article = unweighted mean of instance
values (LR, shares, INST); solv acc pooled (== mean here, rows equal).
INST items keyed by task key within arm. Degenerate INST nonzero -> point
read vs 0.10 (all-zero -> DEFAULTED). sens recomputes verdict inputs on
unflagged units; unstable over gate/p_suff/p_vs_d/instability. bound_flag =
any verdict-feeding cell cap_share > 0.05 (finish_reason == 'length').
"""
import argparse, collections, decimal, hashlib, importlib.util, json, math
import re, sys, os
from scipy import stats as _st

M25 = math.log(1.0 / 0.75)
GATE_T, INST_T, CAP_T = 0.80, 0.10, 0.05
CI95_LVL = 0.975
CIB3_LVL = 1.0 - 0.05 / 6.0  # owner note: t.ppf(1-0.05/6); addendum LVL 1-0.05/3
ARBN_MATCH = "/path/to/data/msa/wikicontra/arbn_final/arbn_match.py"

_NUMUNIT = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$")
_CB = re.compile(r"(?<=\d),(?=\d)")


def arbc_norm(s):
    s = s.strip().strip("\"'`").strip()
    if s.endswith("."):
        s = s[:-1]
    s = _CB.sub("", s)
    m = _NUMUNIT.match(s)
    return m.group(1) if m else s


def _eq(x, v):
    try:
        return decimal.Decimal(x) == decimal.Decimal(v)
    except Exception:
        return x.casefold() == v.casefold()


def arbc_classify(ans, gold, gold_alt):
    if ans is None:
        return "none"
    n = arbc_norm(str(ans))
    if n.casefold().startswith("conflict"):
        return "conflict"
    if _eq(n, arbc_norm(str(gold))):
        return "e1"
    if _eq(n, arbc_norm(str(gold_alt))):
        return "e2"
    return "neither"


def load_arbn_match():
    h = hashlib.sha256(open(ARBN_MATCH, "rb").read()).hexdigest()
    assert h.startswith("b8735393"), h
    sp = importlib.util.spec_from_file_location("arbn_match_A", ARBN_MATCH)
    md = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(md)
    return md


arbn_match = load_arbn_match()
def p1class(vp, a1, a2):
    if vp == a1:
        return "a1"
    if vp == a2:
        return "a2"
    return arbn_match.classify(vp, a1, a2)


def arbn_classify(ans, a1, a2):
    if ans is None:
        return "none"
    return arbn_match.classify(str(ans), a1, a2)


def load_rows(path):
    raw = open(path, "rb").read()
    sha16 = hashlib.sha256(raw).hexdigest()[:16]
    rows, seen, dups, n = [], set(), 0, 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        n += 1
        r = json.loads(line)
        k = (r["key"], r["rep"])
        if k in seen:
            dups += 1
            continue
        seen.add(k)
        rows.append(r)
    return {"rows": rows, "sha16": sha16, "n": n, "uniq": len(seen),
            "dups": dups}


def fmean(xs):
    return sum(xs) / len(xs)


def fsd1(xs):
    m = fmean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def tband(xs, lvl):
    """(mean, sd, lo, hi); lo==hi==mean when degenerate; None if n<3/empty."""
    if len(xs) < 3:
        return None
    m, s = fmean(xs), fsd1(xs)
    if s == 0:
        return (m, s, m, m)
    t = float(_st.t.ppf(lvl, len(xs) - 1))
    h = t * s / math.sqrt(len(xs))
    return (m, s, m - h, m + h)


def cp2(k, n):
    if k == 0:
        return (0.0, 1.0 - 0.025 ** (1.0 / n))
    if k == n:
        return (0.025 ** (1.0 / n), 1.0)
    return (float(_st.beta.ppf(0.025, k, n - k + 1)),
            float(_st.beta.ppf(0.975, k + 1, n - k)))


def inst_item_value(classes, first):
    """classes: item rep classes; first: POS1 class. -> (value, dropped)."""
    vals = [c for c in classes if c in ("e1", "e2", "a1", "a2")]
    rp = len(vals)
    if rp < 2:
        return (None, True)
    s = sum(1 for c in vals if c == first) / rp
    return (2 * s * (1 - s) * rp / (rp - 1), False)
def summ_t(xs):
    """theta/effect summary with ci95 + cib3; null bands if n<3/empty."""
    if not xs:
        return {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
                "ci95_hi": None, "cib3_lo": None, "cib3_hi": None}
    n = len(xs)
    if n < 3:
        return {"mean": fmean(xs), "sd": fsd1(xs) if n == 2 else None,
                "n": n, "ci95_lo": None, "ci95_hi": None, "cib3_lo": None,
                "cib3_hi": None}
    if fsd1(xs) == 0:  # zero-variance effect/theta -> NOT_COMPUTABLE
        return {"mean": fmean(xs), "sd": 0.0, "n": n, "ci95_lo": None,
                "ci95_hi": None, "cib3_lo": None, "cib3_hi": None}
    b95, b3 = tband(xs, CI95_LVL), tband(xs, CIB3_LVL)
    return {"mean": b95[0], "sd": b95[1], "n": n, "ci95_lo": b95[2],
            "ci95_hi": b95[3], "cib3_lo": b3[2], "cib3_hi": b3[3]}


def summ_share(us, thresh=None):
    """per-unit shares -> leaf; k/cp only vs thresh (VAL_P gate 0.80)."""
    n = len(us)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
                "ci95_hi": None, "degenerate": False, "cp_lo": None,
                "cp_hi": None, "k": None, "n_units": 0}
    deg = n >= 2 and fsd1(us) == 0
    b = tband(us, CI95_LVL)
    k = sum(1 for u in us if u > thresh) if thresh is not None else None
    cp = cp2(k, n) if (deg and k is not None) else (None, None)
    return {"mean": fmean(us), "sd": fsd1(us) if n >= 2 else None, "n": n,
            "ci95_lo": b[2] if b else None, "ci95_hi": b[3] if b else None,
            "degenerate": bool(deg), "cp_lo": cp[0], "cp_hi": cp[1], "k": k,
            "n_units": n}


def summ_inst(us, dropped):
    n = len(us)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
                "ci95_hi": None, "degenerate": False, "dropped": dropped}
    deg = n >= 2 and fsd1(us) == 0
    b = tband(us, CI95_LVL)
    return {"mean": fmean(us), "sd": fsd1(us) if n >= 2 else None, "n": n,
            "ci95_lo": b[2] if b else None, "ci95_hi": b[3] if b else None,
            "degenerate": bool(deg), "dropped": dropped}


def v_gate(v):
    if v["n"] < 3:
        return "NOT_COMPUTABLE"
    if v["degenerate"]:
        k, n = v["k"], v["n_units"]
        if k == n and 0.025 ** (1.0 / n) > GATE_T:
            return "PASS"
        if k == 0 and (1.0 - 0.025 ** (1.0 / n)) < GATE_T:
            return "FAIL"
        return "UNRESOLVED"
    if v["ci95_lo"] is None:
        return "NOT_COMPUTABLE"
    if v["ci95_lo"] > GATE_T:
        return "PASS"
    if v["ci95_hi"] < GATE_T:
        return "FAIL"
    return "UNRESOLVED"


def v_psuff(g, e):
    if g == "FAIL":
        return "P_REFUSAL"
    if g == "UNRESOLVED":
        return "GATE_UNRESOLVED"
    if g == "NOT_COMPUTABLE":
        return "NOT_COMPUTABLE"
    if e is None or e["cib3_lo"] is None:
        return "NOT_COMPUTABLE"
    if e["cib3_lo"] > M25:
        return "HOLDS"
    if e["cib3_hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"


def v_pvsd(g, d):
    if g == "FAIL":
        return "P_REFUSAL"
    if g == "UNRESOLVED":
        return "GATE_UNRESOLVED"
    if g == "NOT_COMPUTABLE":
        return "NOT_COMPUTABLE"
    if d is None or d["cib3_lo"] is None:
        return "NOT_COMPUTABLE"
    lo, hi = d["cib3_lo"], d["cib3_hi"]
    if lo > -M25 and hi < M25:
        return "P~D"
    if lo > M25:
        return "D-CHEAPER"
    if hi < -M25:
        return "P-CHEAPER"
    return "INCONCLUSIVE"


def v_instab(v):
    if v["n"] < 3:
        return "NOT_COMPUTABLE"
    if v["degenerate"]:
        m = v["mean"]
        if m == 0:
            return "DEFAULTED"
        if m > INST_T:
            return "UNDETERMINED"
        if m < INST_T:
            return "DEFAULTED"
        return "UNCLEAR"
    if v["ci95_lo"] is None:
        return "NOT_COMPUTABLE"
    if v["ci95_lo"] > INST_T:
        return "UNDETERMINED"
    if v["ci95_hi"] < INST_T:
        return "DEFAULTED"
    return "UNCLEAR"
def _lr(mu_c, mu_g):
    if mu_c is None or mu_g is None or mu_c <= 0 or mu_g <= 0:
        return None
    return math.log(mu_c / mu_g)


def _cell_leaf(rows, nunits, classes):
    n = len(rows)
    ct = fmean([r["completion_tokens"] for r in rows]) if rows else None
    cnt = collections.Counter(r["_cls"] for r in rows)
    ln = sum(1 for r in rows if r.get("finish_reason") == "length")
    d = {"n": n, "nunits": nunits, "ct_mean": ct}
    for c in classes:
        d[c] = cnt.get(c, 0)
    d["length_n"] = ln
    d["cap_share"] = ln / n if n else None
    return d


def derive_arbc(p1path, refpaths):
    P = load_rows(p1path)
    R = [load_rows(p) for p in refpaths]
    _d = p1path.replace("rows.jsonl", "DONE")
    done = json.load(open(_d)) if os.path.exists(_d) else {}  # release: run receipt not published; record its absence
    files = {"p1": {"sha16": P["sha16"], "rows": P["n"], "unique": P["uniq"],
                     "done_rows": done.get("rows")}}
    for i, (r, p) in enumerate(zip(R, refpaths)):
        _d = p.replace("rows.jsonl", "DONE")
        d = json.load(open(_d)) if os.path.exists(_d) else {}  # release: run receipt not published; record its absence
        files["ref_shard%d" % (i + 1)] = {"sha16": r["sha16"], "rows": r["n"],
                                          "unique": r["uniq"],
                                          "done_rows": d.get("rows")}
    dups = P["dups"] + sum(r["dups"] for r in R)
    for r in P["rows"]:
        m = r["meta"]
        r["_arm"], r["_edit"], r["_unit"] = m["arm"], m["edit"], r["doc"]
        r["_cls"] = arbc_classify(r["answer_raw"], r["gold"], r["gold_alt"])
    ref = []
    for r in R:
        for x in r["rows"]:
            m = x["meta"]
            if m.get("C") == "C0" and m.get("arm") == "V0":
                x["_arm"], x["_edit"], x["_unit"] = "C0V0", m["edit"], x["doc"]
                x["_cls"] = arbc_classify(x["answer_raw"], x["gold"],
                                          x["gold_alt"])
                ref.append(x)
    ARMS = ["P", "D", "C0V0"]
    EDITS = ["contra", "agree_a", "agree_b"]
    CLS = ["e1", "e2", "conflict", "neither", "none"]
    by = collections.defaultdict(list)
    for x in P["rows"] + ref:
        by[(x["_unit"], x["_arm"], x["_edit"])].append(x)
    units = sorted(set(x["_unit"] for x in P["rows"] + ref))
    incom = sorted("%s/%s/%s" % k for k in
                   [(u, a, e) for u in units for a in ARMS for e in EDITS]
                   if len(by[k]) < 12)
    if incom:
        return {"files": files, "dups": dups, "incomplete": incom}
    cell = {a: {e: _cell_leaf(
        [x for u in units for x in by[(u, a, e)]],
        sum(1 for u in units if by[(u, a, e)]), CLS)
        for e in EDITS} for a in ARMS}
    LR, SH, INSV, SOLV, unit = {}, {}, {}, {}, {}
    drop = collections.Counter()
    DROP = {}
    for u in units:
        LR[u], SH[u], INSV[u], unit[u] = {}, {}, {}, {}
        ud = collections.Counter()
        for a in ARMS:
            cc = [x["completion_tokens"] for x in by[(u, a, "contra")]]
            mu_c = fmean(cc) if cc else None
            ag = [fmean([x["completion_tokens"] for x in by[(u, a, e)]])
                  for e in EDITS if e != "contra" and by[(u, a, e)]]
            mu_g = fmean(ag) if ag else None
            lr = _lr(mu_c, mu_g)
            LR[u][a], unit[u][a] = lr, {"mu_c": mu_c, "mu_g": mu_g, "LR": lr}
            cr = by[(u, a, "contra")]
            n = len(cr)
            SH[u][a] = (sum(1 for x in cr if x["_cls"] in ("e1", "e2")) / n,
                        sum(1 for x in cr if x["_cls"] == "conflict") / n,
                        sum(1 for x in cr if x["_cls"] == "e1") / n)
            items = collections.defaultdict(list)
            for x in cr:
                items[x["key"]].append(x["_cls"])
            iv = []
            for k in sorted(items):
                v, dr = inst_item_value(items[k], "e1")
                if dr:
                    drop[a] += 1
                    ud[a] += 1
                else:
                    iv.append(v)
            INSV[u][a] = fmean(iv) if iv else None
        DROP[u] = ud
        dag = [x for e in EDITS if e != "contra" for x in by[(u, "D", e)]]
        SOLV[u] = {"acc": (sum(1 for x in dag if x["_cls"] == "e1") / len(dag)
                           if dag else None), "n": len(dag)}
    flagged = sorted(u for u in units if SOLV[u]["acc"] is not None
                     and SOLV[u]["acc"] < 0.75)
    theta = {}
    for a in ARMS:
        s = summ_t([LR[u][a] for u in units if LR[u][a] is not None])
        if a != "P":
            s["cib3_lo"], s["cib3_hi"] = None, None
        s["relcost"] = math.exp(s["mean"]) if s["mean"] is not None else None
        theta[a] = s
    eP = ([LR[u]["C0V0"] - LR[u]["P"] for u in units
           if LR[u]["C0V0"] is not None and LR[u]["P"] is not None], True)
    dP = ([LR[u]["P"] - LR[u]["D"] for u in units
           if LR[u]["P"] is not None and LR[u]["D"] is not None], False)

    def _cap(keep):
        for a in ARMS:
            for e in EDITS:
                rs = [x for u in keep for x in by[(u, a, e)]]
                if rs and sum(1 for x in rs
                              if x.get("finish_reason") == "length") / len(
                              rs) > CAP_T:
                    return True
        return False

    def _set(keep):
        ku = [u for u in units if u in keep]
        vp = summ_share([SH[u]["P"][0] for u in ku], GATE_T)
        ep = summ_t([LR[u]["C0V0"] - LR[u]["P"] for u in ku
                     if LR[u]["C0V0"] is not None and LR[u]["P"] is not None])
        dp = summ_t([LR[u]["P"] - LR[u]["D"] for u in ku
                     if LR[u]["P"] is not None and LR[u]["D"] is not None])
        iv = summ_inst([INSV[u]["P"] for u in ku if INSV[u]["P"] is not None],
                       sum(DROP[u]["P"] for u in ku))
        g = v_gate(vp)
        return (vp, ep, dp, iv,
                {"gate": g, "p_suff": v_psuff(g, ep),
                 "p_vs_d": v_pvsd(g, dp), "instability": v_instab(iv),
                 "bound_flag": _cap(set(ku))})

    allset = _set(set(units))
    sensset = _set(set(units) - set(flagged))
    effect = {}
    for (name, vals, xr) in (("E_P", eP[0], True), ("D_P", dP[0], False)):
        s = summ_t(vals)
        s["unit"] = {}
        for u in units:
            a, b = ("C0V0", "P") if name == "E_P" else ("P", "D")
            if LR[u][a] is None or LR[u][b] is None:
                s["unit"][u] = None
            else:
                s["unit"][u] = LR[u][a] - LR[u][b]
        if name == "E_P":
            s["cross_run"] = xr
        effect[name] = s
    share = {"VAL_P": allset[0],
             "CONF_P": summ_share([SH[u]["P"][1] for u in units]),
             "POS1_P": summ_share([SH[u]["P"][2] for u in units]),
             "VAL_D": summ_share([SH[u]["D"][0] for u in units]),
             "POS1_D": summ_share([SH[u]["D"][2] for u in units])}
    inst = {a: summ_inst([INSV[u][a] for u in units
                         if INSV[u][a] is not None], drop[a]) for a in ARMS}
    solv = dict(SOLV)
    solv["flagged"] = flagged
    vall, vsen = allset[4], sensset[4]
    unstable = sorted(k for k in ("gate", "p_suff", "p_vs_d", "instability")
                      if vall[k] != vsen[k])
    verdict = {"all": vall, "sens": vsen, "unstable": unstable}
    return {"files": files, "dups": dups, "incomplete": [],
            "cell": cell, "unit": unit, "theta": theta, "effect": effect,
            "share": share, "inst": inst, "solv": solv, "verdict": verdict}
def derive_arbn(path):
    L = load_rows(path)
    _d = path.replace("rows.jsonl", "DONE")
    done = json.load(open(_d)) if os.path.exists(_d) else {}  # release: run receipt not published; record its absence
    files = {"shard": {"sha16": L["sha16"], "rows": L["n"],
                       "unique": L["uniq"], "done_rows": done.get("rows")}}
    for r in L["rows"]:
        arm = r["key"].rsplit("_", 1)[1]
        edit = r["cell"].split(".")[0]
        m = r["meta"]
        r["_arm"], r["_edit"] = arm, edit
        r["_inst"], r["_art"] = r["doc"], m["cluster"]
        r["_cls"] = arbn_classify(r["answer_raw"], m["a1"], m["a2"])
        r["_p1c"] = p1class(m["value_p1"], m["a1"], m["a2"])
    ARMS = ["V0", "D", "P"]
    CLS = ["a1", "a2", "conflict", "both", "neither", "none"]
    by = collections.defaultdict(list)
    for x in L["rows"]:
        by[(x["_inst"], x["_arm"], x["_edit"])].append(x)
    insts = sorted(set(x["_inst"] for x in L["rows"]))
    art_of = {i: next(x["_art"] for x in L["rows"] if x["_inst"] == i)
              for i in insts}
    arts = sorted(set(art_of.values()))
    ag_of = {i: sorted(set(x["_edit"] for x in L["rows"]
                           if x["_inst"] == i and x["_edit"] != "contra"))
             for i in insts}
    exp = [(i, a, e) for i in insts for a in ARMS
           for e in (["contra"] + ag_of[i])]
    incom = sorted("%s/%s/%s" % k for k in exp if len(by[k]) < 12)
    if incom:
        return {"files": files, "dups": L["dups"], "incomplete": incom}
    edits_present = sorted(set(e for (_, _, e) in exp))
    cell = {a: {e: _cell_leaf(
        [x for i in insts if (i, a, e) in by for x in by[(i, a, e)]],
        len(set(art_of[i] for i in insts if (i, a, e) in by)), CLS)
        for e in edits_present if any((i, a, e) in by for i in insts)}
        for a in ARMS}
    ILR, ISH, IIV, IDP = {}, {}, {}, {}
    for i in insts:
        ILR[i], ISH[i], IIV[i], IDP[i] = {}, {}, {}, {}
        for a in ARMS:
            cc = [x["completion_tokens"] for x in by[(i, a, "contra")]]
            ag = [fmean([x["completion_tokens"] for x in by[(i, a, e)]])
                  for e in ag_of[i]]
            ILR[i][a] = _lr(fmean(cc) if cc else None,
                            fmean(ag) if ag else None)
            cr = by[(i, a, "contra")]
            n = len(cr)
            pc = cr[0]["_p1c"] if cr else None
            ISH[i][a] = (
                sum(1 for x in cr if x["_cls"] in ("a1", "a2")) / n,
                sum(1 for x in cr if x["_cls"] == "conflict") / n,
                sum(1 for x in cr if x["_cls"] == pc) / n, pc)
            items = collections.defaultdict(list)
            for x in cr:
                items[x["key"]].append(x["_cls"])
            iv, dp = [], 0
            for k in sorted(items):
                v, dr = inst_item_value(items[k], pc)
                if dr:
                    dp += 1
                else:
                    iv.append(v)
            IIV[i][a] = (fmean(iv) if iv else None, dp)
            IDP[i][a] = dp
    mem = collections.defaultdict(list)
    for i in insts:
        mem[art_of[i]].append(i)
    LR, SH, INSV, unit = {}, {}, {}, {}
    for u in arts:
        LR[u], SH[u], INSV[u], unit[u] = {}, {}, {}, {}
        for a in ARMS:
            ls = [ILR[i][a] for i in mem[u] if ILR[i][a] is not None]
            lr = fmean(ls) if ls else None
            mu_c = mu_g = None
            if ls:
                mu_c = fmean([fmean([x["completion_tokens"]
                                     for x in by[(i, a, "contra")]])
                              for i in mem[u] if ILR[i][a] is not None])
                mu_g = fmean([fmean(
                    [fmean([x["completion_tokens"] for x in by[(i, a, e)]])
                     for e in ag_of[i]]) for i in mem[u]
                    if ILR[i][a] is not None])
            LR[u][a], unit[u][a] = lr, {"mu_c": mu_c, "mu_g": mu_g, "LR": lr}
            SH[u][a] = tuple(fmean([ISH[i][a][j] for i in mem[u]])
                             for j in range(3))
            iv = [IIV[i][a][0] for i in mem[u] if IIV[i][a][0] is not None]
            INSV[u][a] = fmean(iv) if iv else None
    SOLV = {}
    for u in arts:
        tot, ok = 0, 0
        for i in mem[u]:
            for e in ag_of[i]:
                for x in by[(i, "V0", e)]:
                    tot += 1
                    if x["_cls"] == x["_p1c"]:
                        ok += 1
        SOLV[u] = {"acc": ok / tot if tot else None, "n": tot}
    flagged = sorted(u for u in arts if SOLV[u]["acc"] is not None
                     and SOLV[u]["acc"] < 0.75)
    theta = {}
    for a in ARMS:
        s = summ_t([LR[u][a] for u in arts if LR[u][a] is not None])
        if a != "P":
            s["cib3_lo"], s["cib3_hi"] = None, None
        s["relcost"] = math.exp(s["mean"]) if s["mean"] is not None else None
        theta[a] = s

    def _cap(keep):
        for a in ARMS:
            for e in edits_present:
                rs = [x for i in insts if art_of[i] in keep
                      for x in by.get((i, a, e), [])]
                if rs and sum(1 for x in rs
                              if x.get("finish_reason") == "length") / len(
                              rs) > CAP_T:
                    return True
        return False

    def _set(keep):
        ku = [u for u in arts if u in keep]
        vp = summ_share([SH[u]["P"][0] for u in ku], GATE_T)
        ep = summ_t([LR[u]["V0"] - LR[u]["P"] for u in ku
                     if LR[u]["V0"] is not None and LR[u]["P"] is not None])
        dp = summ_t([LR[u]["P"] - LR[u]["D"] for u in ku
                     if LR[u]["P"] is not None and LR[u]["D"] is not None])
        iv = summ_inst([INSV[u]["P"] for u in ku if INSV[u]["P"] is not None],
                       sum(IDP[i]["P"] for i in insts if art_of[i] in keep))
        g = v_gate(vp)
        return (vp, ep, dp, iv,
                {"gate": g, "p_suff": v_psuff(g, ep),
                 "p_vs_d": v_pvsd(g, dp), "instability": v_instab(iv),
                 "bound_flag": _cap(set(ku))})

    allset = _set(set(arts))
    sensset = _set(set(arts) - set(flagged))
    effect = {}
    for (name, A, B) in (("E_P", "V0", "P"), ("D_P", "P", "D")):
        vals = [LR[u][A] - LR[u][B] for u in arts
                if LR[u][A] is not None and LR[u][B] is not None]
        s = summ_t(vals)
        s["unit"] = {u: (LR[u][A] - LR[u][B]
                         if LR[u][A] is not None and LR[u][B] is not None
                         else None) for u in arts}
        if name == "E_P":
            s["cross_run"] = False
        effect[name] = s
    share = {"VAL_P": allset[0],
             "CONF_P": summ_share([SH[u]["P"][1] for u in arts]),
             "POS1_P": summ_share([SH[u]["P"][2] for u in arts]),
             "VAL_D": summ_share([SH[u]["D"][0] for u in arts]),
             "POS1_D": summ_share([SH[u]["D"][2] for u in arts])}
    inst = {a: summ_inst([INSV[u][a] for u in arts
                         if INSV[u][a] is not None],
                        sum(IDP[i][a] for i in insts)) for a in ARMS}
    solv = dict(SOLV)
    solv["flagged"] = flagged
    vall, vsen = allset[4], sensset[4]
    unstable = sorted(k for k in ("gate", "p_suff", "p_vs_d", "instability")
                      if vall[k] != vsen[k])
    verdict = {"all": vall, "sens": vsen, "unstable": unstable}
    return {"files": files, "dups": L["dups"], "incomplete": [],
            "cell": cell, "unit": unit, "theta": theta, "effect": effect,
            "share": share, "inst": inst, "solv": solv, "verdict": verdict}
def selftest():
    C = [  # 10 ARBC class unit cases of my own
        (None, "x", "y", "none"),
        ("conflict: both hold", "a", "b", "conflict"),
        ("  CONFLICT", "a", "b", "conflict"),
        ("253", "253", "251", "e1"),
        ("251", "253", "251", "e2"),
        ("250", "253", "251", "neither"),
        ('"253."', "253", "251", "e1"),
        ("1,000", "1000", "999", "e1"),
        ("253 inhabitants", "253", "251", "e1"),
        ("253.0", "253", "251", "e1"),
    ]
    for ans, g, ga, want in C:
        got = arbc_classify(ans, g, ga)
        assert got == want, (ans, got, want)
    assert arbc_classify("253", "253", "251") == "e1"  # conflict checked 1st
    assert arbn_classify(None, "a", "b") == "none"
    assert arbn_classify("Paul Seadlund", "Paul Seadlund",
                         "Peter Seadlund") == "a1"
    assert p1class("three", "Three", "Two") == "a1"  # fallback, exact fails
    assert p1class("Peter Seadlund", "Paul Seadlund",
                   "Peter Seadlund") == "a2"
    v, d = inst_item_value(["e1", "e2"], "e1")
    assert abs(v - 1.0) < 1e-12 and not d
    v, d = inst_item_value(["e1", "e1"], "e1")
    assert abs(v - 0.0) < 1e-12 and not d
    v, d = inst_item_value(["a1"] * 8 + ["a2"] * 8, "a1")
    assert abs(v - 8.0 / 15.0) < 1e-12 and not d  # 0.5333
    v, d = inst_item_value(["a1"], "a1")
    assert v is None and d
    b = tband([1.0, 2.0, 3.0], CI95_LVL)
    assert b is not None and abs(b[0] - 2.0) < 1e-12 and b[1] > 0
    assert tband([1.0, 2.0], CI95_LVL) is None  # n<3 null
    b3 = tband([0.0] * 40, CIB3_LVL)
    assert b3[2] == b3[3] == 0.0  # degenerate point
    assert abs(float(_st.t.ppf(CIB3_LVL, 31)) - 2.531) < 0.005  # pinned mult
    gpass = {"n": 32, "ci95_lo": 0.9, "ci95_hi": 1.0, "degenerate": True,
             "k": 32, "n_units": 32}
    assert v_gate(gpass) == "PASS"  # all units 1.0 at n=32
    gfail = {"n": 32, "ci95_lo": 0.0, "ci95_hi": 0.0, "degenerate": True,
             "k": 0, "n_units": 32}
    assert v_gate(gfail) == "FAIL"  # all 0.0
    assert v_instab({"n": 32, "ci95_lo": None, "ci95_hi": None,
                     "degenerate": True, "mean": 0.0,
                     "dropped": 0}) == "DEFAULTED"
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="keys_A.json")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    base = "/path/to/data/msa"
    out = {"arbc": derive_arbc(base + "/st/arbc/nemo30b_p1/rows.jsonl",
                               [base + "/st/arbc/nemo30b/shard%d/rows.jsonl"
                                % i for i in (1, 2, 3, 4)]),
           "arbn_two": derive_arbn(base + "/st/arbn/nemo30b_p1/shard_two"
                                   "/rows.jsonl"),
           "arbn_one": derive_arbn(base + "/st/arbn/nemo30b_p1/shard_one"
                                   "/rows.jsonl")}
    json.dump(out, open(a.out, "w"), sort_keys=True)
    for corp in ("arbc", "arbn_two", "arbn_one"):
        print(corp, json.dumps(out[corp]["verdict"]))


if __name__ == "__main__":
    main()

