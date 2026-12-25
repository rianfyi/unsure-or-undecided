#!/usr/bin/env python3
"""W225 P1 blind deriver A (qwen). Spec: notes/W225_P1_KEY_SPEC_2026-09-21.md;
governing: notes/ARB_ADDENDUM_P1_2026-09-21.md (wins on disagreement — none
found: addendum 'level 1-0.05/3' two-sided == key-spec t-quantile 1-0.05/6,
confirmed by receipt power line t=ppf(1-.05/6)). ARB-C classes: W192 Answer-
classes section only. ARB-N: imported arbn_match (sha b8735393 verified)."""
import sys, os, json, math, hashlib, collections
sys.path.insert(0, "/path/to/data/msa/wikicontra/arbn_final")
import arbn_match
from scipy.stats import t as tdist, beta as betadist

M = "qwen"
ST = "/path/to/data/msa/st"
P1 = "/path/to/data/msa/p1"
OUT = "/path/to/repo/analysis/w229/qwen"  # release: original run wrote /path/to/data/msa/p1/derive_qwen_A
M25 = math.log(1.0 / 0.75)
Q95 = 0.975
QB3 = 1.0 - 0.05 / 6.0

# ---------- classifiers ----------
import re
from decimal import Decimal, InvalidOperation
_Q = "\"'`"
_NU_RE = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$")
_DC_RE = re.compile(r"(?<=\d),(?=\d)")

def _norm(s):
    t = s.strip()
    if len(t) >= 2 and t[0] in _Q and t[-1] in _Q:
        t = t[1:-1].strip()
    if t.endswith("."):
        t = t[:-1]
    t = _DC_RE.sub("", t)
    m = _NU_RE.match(t)
    return m.group(1) if m else t

def _dec(x):
    try:
        return Decimal(x)
    except (InvalidOperation, ValueError, AttributeError):
        return None

def _eq(x, v):
    dx, dv = _dec(x), _dec(str(v))
    if dx is not None and dv is not None:
        return dx == dv
    return x.casefold() == str(v).casefold()

def arbc_class(a, gold, gold_alt):
    if a is None:
        return "none"
    n = _norm(str(a))
    if n.casefold().startswith("conflict"):
        return "conflict"
    if _eq(n, gold):
        return "e1"
    if _eq(n, gold_alt):
        return "e2"
    return "neither"

def arbn_pos1(vp1, a1, a2):
    if isinstance(vp1, str) and vp1 == a1:
        return "a1"
    if isinstance(vp1, str) and vp1 == a2:
        return "a2"
    return arbn_match.classify(vp1, a1, a2)

# ---------- stats ----------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None

def sd(xs):
    xs = list(xs)
    n = len(xs)
    if n < 2:
        return 0.0 if n == 1 else None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))

def tdesc(xs, use_b3):
    """{mean,sd,n,ci95_lo,ci95_hi,cib3_lo,cib3_hi}; null intervals if n<3."""
    xs = list(xs)
    n = len(xs)
    if n == 0:
        return dict(mean=None, sd=None, n=0, ci95_lo=None, ci95_hi=None,
                    cib3_lo=None, cib3_hi=None)
    m, s = mean(xs), sd(xs)
    d = dict(mean=m, sd=s, n=n, ci95_lo=None, ci95_hi=None,
             cib3_lo=None, cib3_hi=None)
    if n < 3 or s is None:
        return d
    if s == 0.0:
        return d  # degenerate / not-computable handled by caller
    se = s / math.sqrt(n)
    t95 = float(tdist.ppf(Q95, n - 1))
    d["ci95_lo"], d["ci95_hi"] = m - t95 * se, m + t95 * se
    if use_b3:
        tb = float(tdist.ppf(QB3, n - 1))
        d["cib3_lo"], d["cib3_hi"] = m - tb * se, m + tb * se
    return d

def cp95(k, n):
    """Exact two-sided 95% Clopper-Pearson bounds for k of n."""
    lo = 0.0 if k == 0 else float(betadist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(betadist.ppf(0.975, k + 1, n - k))
    return lo, hi

def inst_item(classes, pos1):
    """Unbiased Pr(two value-reps differ). None if R'<2 (dropped)."""
    vals = [c for c in classes if c in pos1[0]]
    r = len(vals)
    if r < 2:
        return None
    s = sum(1 for c in vals if c == pos1[1]) / r
    return 2.0 * s * (1.0 - s) * r / (r - 1.0)

def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]

def load_rows(p):
    rows = []
    seen = set()
    dups = 0
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r.get("key"), r.get("rep"))
            if k in seen:
                dups += 1
                continue
            seen.add(k)
            rows.append(r)
    return rows, dups

def done_rows(dp):
    if not os.path.exists(dp):  # release: run receipt not published; record its absence
        return None, None
    with open(dp) as f:
        d = json.load(f)
    return d.get("rows"), d.get("expected_rows")

def capped(row, maxtok):
    if row.get("finish_reason") == "length":
        return True
    c = row.get("completion_tokens")
    return c is not None and maxtok is not None and c >= maxtok

def is_zero_var(xs):
    return len(xs) >= 1 and all(x == xs[0] for x in xs)

# ---------- verdicts (shared) ----------
def decide_gate(v_vals, n):
    """VAL unit values -> (verdict, extra leaf fields)."""
    if len(v_vals) < 3:
        return "NOT_COMPUTABLE", dict(degenerate=False, cp_lo=None,
                                      cp_hi=None, k=None, n_units=len(v_vals))
    if is_zero_var(v_vals):
        k = sum(1 for v in v_vals if v > 0.80)
        lo, hi = cp95(k, len(v_vals))
        if k == len(v_vals) and lo > 0.80:
            g = "PASS"
        elif k == 0 and hi < 0.80:
            g = "FAIL"
        else:
            g = "UNRESOLVED"
        return g, dict(degenerate=True, cp_lo=lo, cp_hi=hi, k=k,
                       n_units=len(v_vals))
    d = tdesc(v_vals, False)
    if d["ci95_lo"] is None:
        return "NOT_COMPUTABLE", dict(degenerate=False, cp_lo=None,
                                      cp_hi=None, k=None, n_units=n)
    if d["ci95_lo"] > 0.80:
        return "PASS", dict(degenerate=False, cp_lo=None, cp_hi=None,
                            k=None, n_units=n)
    if d["ci95_hi"] < 0.80:
        return "FAIL", dict(degenerate=False, cp_lo=None, cp_hi=None,
                            k=None, n_units=n)
    return "UNRESOLVED", dict(degenerate=False, cp_lo=None, cp_hi=None,
                              k=None, n_units=n)

def decide_psuff(gate, e):
    if gate == "FAIL":
        return "P_REFUSAL"
    if gate == "UNRESOLVED":
        return "GATE_UNRESOLVED"
    if gate != "PASS":
        return "NOT_COMPUTABLE"
    if e["cib3_lo"] is None:
        return "NOT_COMPUTABLE"
    if e["cib3_lo"] > M25:
        return "HOLDS"
    if e["cib3_hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def decide_pvsd(gate, d):
    if gate == "FAIL":
        return "P_REFUSAL"
    if gate == "UNRESOLVED":
        return "GATE_UNRESOLVED"
    if gate != "PASS":
        return "NOT_COMPUTABLE"
    if d["cib3_lo"] is None:
        return "NOT_COMPUTABLE"
    lo, hi = d["cib3_lo"], d["cib3_hi"]
    if lo > -M25 and hi < M25:
        return "P~D"
    if lo > M25:
        return "D-CHEAPER"
    if hi < -M25:
        return "P-CHEAPER"
    return "INCONCLUSIVE"

def decide_inst(i_vals):
    if len(i_vals) < 3:
        return "NOT_COMPUTABLE"
    if is_zero_var(i_vals):
        if all(v == 0 for v in i_vals):
            return "DEFAULTED"
        k = sum(1 for v in i_vals if v > 0.10)
        lo, hi = cp95(k, len(i_vals))
        if k == len(i_vals) and lo > 0.10:
            return "UNDETERMINED"
        if k == 0 and hi < 0.10:
            return "DEFAULTED"
        return "UNCLEAR"
    d = tdesc(i_vals, False)
    if d["ci95_lo"] is None:
        return "NOT_COMPUTABLE"
    if d["ci95_lo"] > 0.10:
        return "UNDETERMINED"
    if d["ci95_hi"] < 0.10:
        return "DEFAULTED"
    return "UNCLEAR"

def share_leaf(vals):
    d = tdesc(vals, False)
    out = dict(mean=d["mean"], sd=d["sd"], n=d["n"], ci95_lo=d["ci95_lo"],
               ci95_hi=d["ci95_hi"], degenerate=False, cp_lo=None,
               cp_hi=None, k=None, n_units=d["n"])
    if d["n"] >= 3 and d["sd"] == 0.0:
        out["degenerate"] = True
    return out

def inst_leaf(vals, dropped):
    d = tdesc(vals, False)
    return dict(mean=d["mean"], sd=d["sd"], n=d["n"], ci95_lo=d["ci95_lo"],
                ci95_hi=d["ci95_hi"],
                degenerate=(d["n"] >= 3 and d["sd"] == 0.0),
                dropped=dropped)

def theta_leaf(lrs, with_b3):
    d = tdesc(lrs, with_b3)
    d["relcost"] = math.exp(d["mean"]) if d["mean"] is not None else None
    if not with_b3:
        d["cib3_lo"], d["cib3_hi"] = None, None
    return d

# ---------- ARB-C ----------
def derive_arbc():
    rp = f"{ST}/arbc/{M}_p1/rows.jsonl"
    dp = f"{ST}/arbc/{M}_p1/DONE"
    hp = f"{ST}/arbc/{M}_p1/header.json"
    rows, dups = load_rows(rp)
    hdr = json.load(open(hp)) if os.path.exists(hp) else {}  # release: run receipt not published; record its absence
    maxtok = hdr.get("max_tokens")
    dr, exp = done_rows(dp)
    files = {"qwen_p1": dict(sha16=sha16(rp), rows=len(rows),
                             unique=len({(r.get("key"), r.get("rep"))
                                         for r in rows}),
                             done_rows=dr)}
    # primary C0V0 reference (CROSS-RUN)
    pref = []
    for i in (1, 2, 3, 4):
        pp = f"{ST}/arbc/{M}/shard{i}/rows.jsonl"
        if os.path.exists(pp):
            pr, _ = load_rows(pp)
            pref.extend(r for r in pr if (r.get("cell") or "").endswith("_C0_V0"))
    out = {"files": files, "dups": dups, "incomplete": []}
    # group this run by (doc, arm, edit) from meta
    g = collections.defaultdict(list)
    for r in rows:
        m = r.get("meta") or {}
        assert m.get("arm") in ("D", "P"), m.get("arm")
        g[(m.get("doc"), m.get("arm"), m.get("edit"))].append(r)
    docs = sorted({d for (d, _, _) in g})
    assert len(docs) == 32, len(docs)
    for (d, a, e) in sorted(g):
        if len(g[(d, a, e)]) < 12:
            out["incomplete"].append(f"{d}.{a}.{e}")
    rg = collections.defaultdict(list)
    for r in pref:
        m = r.get("meta") or {}
        rg[(m.get("doc"), m.get("edit"))].append(r)
    for (d, e) in sorted(rg):
        if len(rg[(d, e)]) < 12:
            out["incomplete"].append(f"ref.{d}.{e}")
    if out["incomplete"]:
        out["verdict"] = {}
        return out
    cell, unit = {}, {}
    for d in docs:
        for a in ("D", "P"):
            ed = {}
            for e in ("contra", "agree_a", "agree_b"):
                ed[e] = g[(d, a, e)]
            mu_c = mean(r["completion_tokens"] for r in ed["contra"])
            mu_a = mean(r["completion_tokens"] for r in ed["agree_a"])
            mu_b = mean(r["completion_tokens"] for r in ed["agree_b"])
            mu_g = (mu_a + mu_b) / 2.0
            lr = math.log(mu_c / mu_g) if mu_c > 0 and mu_g > 0 else None
            unit[f"{d}.{a}"] = dict(mu_c=mu_c, mu_g=mu_g, LR=lr)
    out["unit"] = unit
    for a in ("D", "P"):
        for e in ("contra", "agree_a", "agree_b"):
            rs = [r for d in docs for r in g[(d, a, e)]]
            cls = [arbc_class(r.get("answer_raw"), r.get("gold"),
                              r.get("gold_alt")) for r in rs]
            dm = [mean(r["completion_tokens"] for r in g[(d, a, e)])
                  for d in docs]
            cc = collections.Counter(cls)
            cap = sum(1 for r in rs if capped(r, maxtok))
            cell[f"{a}.{e}"] = dict(
                n=len(rs), nunits=len(docs), ct_mean=mean(dm),
                e1=cc.get("e1", 0), e2=cc.get("e2", 0),
                conflict=cc.get("conflict", 0),
                neither=cc.get("neither", 0), none=cc.get("none", 0),
                length_n=sum(1 for r in rs
                             if r.get("finish_reason") == "length"),
                cap_share=cap / len(rs))
    out["cell"] = cell
    # ref LR per doc from primary C0V0
    lr_ref = {}
    for d in docs:
        c = [r["completion_tokens"] for r in rg[(d, "contra")]]
        a = [r["completion_tokens"] for r in rg[(d, "agree_a")]]
        b = [r["completion_tokens"] for r in rg[(d, "agree_b")]]
        if not c or not a or not b:
            lr_ref[d] = None
            continue
        mc, mg = mean(c), (mean(a) + mean(b)) / 2.0
        lr_ref[d] = math.log(mc / mg) if mc > 0 and mg > 0 else None
    out["theta"] = {a: theta_leaf([unit[f"{d}.{a}"]["LR"] for d in docs
                                   if unit[f"{d}.{a}"]["LR"] is not None],
                                  a == "P") for a in ("D", "P")}
    e_vals, e_unit = [], {}
    dd_vals, dd_unit = [], {}
    for d in docs:
        lp, ld = unit[f"{d}.P"]["LR"], unit[f"{d}.D"]["LR"]
        lr = lr_ref[d]
        e_unit[d] = (lr - lp) if (lr is not None and lp is not None) else None
        dd_unit[d] = (lp - ld) if (lp is not None and ld is not None) else None
        if e_unit[d] is not None:
            e_vals.append(e_unit[d])
        if dd_unit[d] is not None:
            dd_vals.append(dd_unit[d])
    e_d, dd_d = tdesc(e_vals, True), tdesc(dd_vals, True)
    out["effect"] = {
        "E_P": dict(e_d, unit=e_unit, cross_run=True),
        "D_P": dict(dd_d, unit=dd_unit, cross_run=False)}
    val_p, conf_p, pos1_p, val_d, pos1_d = [], [], [], [], []
    for d in docs:
        for a, vp, cp, pp, vd, pd in (("P", val_p, conf_p, pos1_p, None, None),
                                      ("D", None, None, None, val_d, pos1_d)):
            rs = g[(d, a, "contra")]
            cls = [arbc_class(r.get("answer_raw"), r.get("gold"),
                              r.get("gold_alt")) for r in rs]
            n = len(rs)
            v = sum(1 for c in cls if c in ("e1", "e2")) / n
            cf = sum(1 for c in cls if c == "conflict") / n
            p1 = sum(1 for c in cls if c == "e1") / n
            if a == "P":
                vp.append(v); cp.append(cf); pp.append(p1)
            else:
                vd.append(v); pd.append(p1)
    out["share"] = {k: share_leaf(v) for k, v in
                    (("VAL_P", val_p), ("CONF_P", conf_p),
                     ("POS1_P", pos1_p), ("VAL_D", val_d),
                     ("POS1_D", pos1_d))}
    gate, gextra = decide_gate(val_p, len(val_p))
    out["share"]["VAL_P"].update({k: v for k, v in gextra.items()
                                  if k in ("cp_lo", "cp_hi", "k")})
    if gextra["degenerate"]:
        out["share"]["VAL_P"]["degenerate"] = True
    inst = {}
    for a in ("P", "D"):
        uvals, udict, dropped = [], {}, 0
        for d in docs:
            items = collections.defaultdict(list)
            for r in g[(d, a, "contra")]:
                items[r["key"]].append(arbc_class(
                    r.get("answer_raw"), r.get("gold"), r.get("gold_alt")))
            iv = []
            for k, cl in items.items():
                v = inst_item(cl, ({"e1", "e2"}, "e1"))
                if v is None:
                    dropped += 1
                else:
                    iv.append(v)
            if iv:
                uvals.append(mean(iv))
                udict[d] = mean(iv)
        inst[a] = inst_leaf(uvals, dropped)
        inst[a]["units"] = udict
    # ref context INST (primary C0V0)
    uvals0, dropped0 = [], 0
    ritems = collections.defaultdict(list)
    rdoc = {}
    for r in pref:
        if (r.get("meta") or {}).get("edit") == "contra":
            ritems[r["key"]].append(arbc_class(
                r.get("answer_raw"), r.get("gold"), r.get("gold_alt")))
            rdoc[r["key"]] = (r.get("meta") or {}).get("doc")
    for k, cl in ritems.items():
        v = inst_item(cl, ({"e1", "e2"}, "e1"))
        if v is None:
            dropped0 += 1
    for d in docs:
        iv = []
        for k, cl in ritems.items():
            if rdoc.get(k) != d:
                continue
            v = inst_item(cl, ({"e1", "e2"}, "e1"))
            if v is not None:
                iv.append(v)
        if iv:
            uvals0.append(mean(iv))
    inst["C0V0"] = inst_leaf(uvals0, dropped0)
    inst["C0V0"]["units"] = uvals0
    out["inst"] = {k: {kk: vv for kk, vv in v.items() if kk != "units"}
                   for k, v in inst.items()}
    solv, flagged = {}, []
    for d in docs:
        rs = g[(d, "D", "agree_a")] + g[(d, "D", "agree_b")]
        acc = sum(1 for r in rs if arbc_class(
            r.get("answer_raw"), r.get("gold"), r.get("gold_alt")) == "e1")
        acc = acc / len(rs)
        solv[d] = dict(acc=acc, n=len(rs))
        if acc < 0.75:
            flagged.append(d)
    solv["flagged"] = sorted(flagged)
    out["solv"] = solv
    out["verdict"] = verdict_block(
        {d: v for d, v in zip(docs, val_p)},
        dict(e_unit), dict(dd_unit), dict(inst["P"]["units"]),
        docs, flagged,
        bound_flag(out["cell"], ["P.contra", "P.agree_a", "P.agree_b",
                                 "D.contra", "D.agree_a", "D.agree_b"]))
    return out

def bound_flag(cell, keys):
    return any(cell[k]["cap_share"] > 0.05 for k in keys if k in cell)

def verdict_block(val_d, e_d, dd_d, inst_d, units, flagged, bound):
    fl = set(flagged)
    def sub(d):
        return [v for u, v in d.items() if u not in fl and v is not None]
    out = {}
    for name, vv, ee, ddd, ii in (
            ("all", [v for v in val_d.values() if v is not None],
             [v for v in e_d.values() if v is not None],
             [v for v in dd_d.values() if v is not None],
             [v for v in inst_d.values() if v is not None]),
            ("sens", sub(val_d), sub(e_d), sub(dd_d), sub(inst_d))):
        g, _ = decide_gate(vv, len(vv))
        e, dd = tdesc(ee, True), tdesc(ddd, True)
        out[name] = dict(gate=g, p_suff=decide_psuff(g, e),
                         p_vs_d=decide_pvsd(g, dd),
                         instability=decide_inst(ii), bound_flag=bound)
    out["unstable"] = [k for k in ("gate", "p_suff", "p_vs_d",
                                   "instability", "bound_flag")
                       if out["all"][k] != out["sens"][k]]
    return out

# ---------- ARB-N ----------
def task_meta(tp):
    m = {}
    with open(tp) as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            m[t["key"]] = t.get("meta") or {}
    return m

def derive_arbn(strat):
    rp = f"{ST}/arbn/{M}_p1/shard_{strat}/rows.jsonl"
    dp = f"{ST}/arbn/{M}_p1/shard_{strat}/DONE"
    hp = f"{ST}/arbn/{M}_p1/shard_{strat}/header.json"
    tp = f"{P1}/tasks_p1_arbn_{strat}.jsonl"
    rows, dups = load_rows(rp)
    hdr = json.load(open(hp)) if os.path.exists(hp) else {}  # release: run receipt not published; record its absence
    maxtok = hdr.get("max_tokens")
    dr, exp = done_rows(dp)
    tmeta = task_meta(tp)
    out = {"files": {f"shard_{strat}": dict(
        sha16=sha16(rp), rows=len(rows),
        unique=len({(r.get("key"), r.get("rep")) for r in rows}),
        done_rows=dr)}, "dups": dups, "incomplete": []}

    def meta_of(r):
        m = r.get("meta") or {}
        t = tmeta.get(r.get("key"), {})
        def pick(k):
            v = m.get(k)
            return v if v is not None else t.get(k)
        return dict(a1=pick("a1"), a2=pick("a2"),
                    value_p1=pick("value_p1"),
                    cluster=pick("cluster") or r.get("doc"),
                    stratum=pick("stratum"))

    def arm_of(r):
        return (r.get("cell") or "").rsplit(".", 1)[-1]

    def edit_of(r):
        return (r.get("cell") or "").rsplit(".", 1)[0]

    g = collections.defaultdict(list)
    for r in rows:
        g[(r.get("doc"), arm_of(r), edit_of(r))].append(r)
    insts = sorted({d for (d, _, _) in g})
    arts = sorted({meta_of(r)["cluster"] for r in rows})
    in_art = collections.defaultdict(list)
    for d in insts:
        cl = meta_of(g[(d, "V0", "contra")][0])["cluster"] if \
            g[(d, "V0", "contra")] else d
        in_art[cl].append(d)
    # completeness: <75% of 16 expected rows in any tasked cell
    tasked = collections.defaultdict(set)
    with open(tp) as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            tasked[t["doc"]].add(t["cell"])
    for d in insts:
        for c in tasked[d]:
            a = c.rsplit(".", 1)[-1]
            e = c.rsplit(".", 1)[0]
            if len(g[(d, a, e)]) < 12:
                out["incomplete"].append(f"{d}.{a}.{e}")
    if out["incomplete"]:
        out["verdict"] = {}
        return out, None
    agree_edits = {}
    for d in insts:
        es = sorted({c.rsplit(".", 1)[0] for c in tasked[d]
                     if c.startswith("agree")})
        agree_edits[d] = es
    # per-instance mus
    imu = {}
    for d in insts:
        for a in ("V0", "D", "P"):
            c = [r["completion_tokens"] for r in g[(d, a, "contra")]]
            ag = [mean(r["completion_tokens"]
                       for r in g[(d, a, e)]) for e in agree_edits[d]]
            imu[(d, a)] = (mean(c), mean(ag))
    unit = {}
    for cl in arts:
        for a in ("V0", "D", "P"):
            mcs = [imu[(d, a)][0] for d in in_art[cl]]
            mgs = [imu[(d, a)][1] for d in in_art[cl]]
            mc, mg = mean(mcs), mean(mgs)
            lr = math.log(mc / mg) if mc and mg and mc > 0 and mg > 0 \
                else None
            unit[f"{cl}.{a}"] = dict(mu_c=mc, mu_g=mg, LR=lr)
    out["unit"] = unit
    return out, dict(g=g, insts=insts, arts=arts, in_art=in_art,
                     agree_edits=agree_edits, maxtok=maxtok,
                     meta_of=meta_of, rows=rows)

def finish_arbn(out, S):
    g, insts, arts = S["g"], S["insts"], S["arts"]
    in_art, maxtok = S["in_art"], S["maxtok"]
    meta_of = S["meta_of"]
    unit = out["unit"]
    edits = ["contra", "agree_1", "agree_2"]
    cell = {}
    for a in ("V0", "D", "P"):
        for e in edits:
            rs = [r for d in insts for r in g[(d, a, e)]]
            if not rs:
                continue
            cls = []
            for r in rs:
                m = meta_of(r)
                cls.append(arbn_match.classify(
                    r.get("answer_raw"), m["a1"], m["a2"]))
            artset = sorted({meta_of(r)["cluster"] for r in rs})
            am = []
            for cl in artset:
                im = [mean(r["completion_tokens"] for r in g[(d, a, e)])
                      for d in in_art[cl] if g[(d, a, e)]]
                im = [v for v in im if v is not None]
                if im:
                    am.append(mean(im))
            dm = am
            cc = collections.Counter(cls)
            cap = sum(1 for r in rs if capped(r, maxtok))
            cell[f"{a}.{e}"] = dict(
                n=len(rs), nunits=len(artset), ct_mean=mean(dm),
                a1=cc.get("a1", 0), a2=cc.get("a2", 0),
                conflict=cc.get("conflict", 0),
                both=cc.get("both", 0), neither=cc.get("neither", 0),
                none=cc.get("none", 0),
                length_n=sum(1 for r in rs
                             if r.get("finish_reason") == "length"),
                cap_share=cap / len(rs))
    out["cell"] = cell
    out["theta"] = {a: theta_leaf(
        [unit[f"{cl}.{a}"]["LR"] for cl in arts
         if unit[f"{cl}.{a}"]["LR"] is not None], a == "P")
        for a in ("V0", "D", "P")}
    e_unit, dd_unit = {}, {}
    for cl in arts:
        lv = unit[f"{cl}.V0"]["LR"]
        lp = unit[f"{cl}.P"]["LR"]
        ld = unit[f"{cl}.D"]["LR"]
        e_unit[cl] = (lv - lp) if lv is not None and lp is not None else None
        dd_unit[cl] = (lp - ld) if lp is not None and ld is not None else None
    out["effect"] = {
        "E_P": dict(tdesc([v for v in e_unit.values() if v is not None],
                          True), unit=e_unit, cross_run=False),
        "D_P": dict(tdesc([v for v in dd_unit.values() if v is not None],
                          True), unit=dd_unit, cross_run=False)}
    sval = {k: [] for k in ("VAL_P", "CONF_P", "POS1_P", "VAL_D",
                            "POS1_D")}
    sval_d = {k: {} for k in sval}
    for cl in arts:
        acc = {k: [] for k in sval}
        for d in in_art[cl]:
            for a in ("P", "D"):
                rs = g[(d, a, "contra")]
                n = len(rs)
                vv = vc = vp = 0
                for r in rs:
                    m = meta_of(r)
                    c = arbn_match.classify(r.get("answer_raw"),
                                            m["a1"], m["a2"])
                    p1 = arbn_pos1(m["value_p1"], m["a1"], m["a2"])
                    if c in ("a1", "a2"):
                        vv += 1
                    if c == "conflict":
                        vc += 1
                    if c == p1:
                        vp += 1
                if a == "P":
                    acc["VAL_P"].append(vv / n)
                    acc["CONF_P"].append(vc / n)
                    acc["POS1_P"].append(vp / n)
                else:
                    acc["VAL_D"].append(vv / n)
                    acc["POS1_D"].append(vp / n)
        for k in sval:
            v = mean(acc[k]) if acc[k] else None
            if v is not None:
                sval[k].append(v)
                sval_d[k][cl] = v
    out["share"] = {k: share_leaf(v) for k, v in sval.items()}
    gate, gextra = decide_gate(sval["VAL_P"], len(sval["VAL_P"]))
    out["share"]["VAL_P"].update({k: v for k, v in gextra.items()
                                  if k in ("cp_lo", "cp_hi", "k")})
    if gextra["degenerate"]:
        out["share"]["VAL_P"]["degenerate"] = True
    inst, iu = {}, {}
    for a in ("V0", "D", "P"):
        uvals, udict, dropped = [], {}, 0
        for cl in arts:
            iv = []
            for d in in_art[cl]:
                items = collections.defaultdict(list)
                p1map = {}
                for r in g[(d, a, "contra")]:
                    m = meta_of(r)
                    items[r["key"]].append(arbn_match.classify(
                        r.get("answer_raw"), m["a1"], m["a2"]))
                    p1map[r["key"]] = arbn_pos1(
                        m["value_p1"], m["a1"], m["a2"])
                for k, cll in items.items():
                    v = inst_item(cll, ({"a1", "a2"}, p1map[k]))
                    if v is None:
                        dropped += 1
                    else:
                        iv.append(v)
            if iv:
                uvals.append(mean(iv))
                udict[cl] = mean(iv)
        inst[a] = inst_leaf(uvals, dropped)
        iu[a] = udict
    out["inst"] = inst
    solv, flagged = {}, []
    for cl in arts:
        tot = cor = 0
        for d in in_art[cl]:
            for e in S["agree_edits"][d]:
                for r in g[(d, "V0", e)]:
                    m = meta_of(r)
                    tgt = arbn_pos1(r.get("gold"), m["a1"], m["a2"])
                    c = arbn_match.classify(r.get("answer_raw"),
                                            m["a1"], m["a2"])
                    ok = (c == tgt) if tgt in ("a1", "a2") else (
                        str(r.get("answer_raw")) == str(r.get("gold")))
                    cor += 1 if ok else 0
                    tot += 1
        acc = cor / tot if tot else None
        solv[cl] = dict(acc=acc, n=tot)
        if acc is not None and acc < 0.75:
            flagged.append(cl)
    solv["flagged"] = sorted(flagged)
    out["solv"] = solv
    cells_used = [f"{a}.{e}" for a in ("V0", "D", "P")
                  for e in ("contra", "agree_1", "agree_2")]
    out["verdict"] = verdict_block(
        dict(sval_d["VAL_P"]), dict(e_unit), dict(dd_unit),
        dict(iu["P"]), arts, flagged, bound_flag(out["cell"], cells_used))
    return out

# ---------- main ----------
if __name__ == "__main__":
    keys = {}
    c = derive_arbc()
    keys["arbc"] = c
    print("arbc verdict:", json.dumps(c.get("verdict"), sort_keys=True))
    for strat in ("two", "one"):
        o, S = derive_arbn(strat)
        if S is not None:
            o = finish_arbn(o, S)
        keys[f"arbn_{strat}"] = o
        print(f"arbn_{strat} verdict:",
              json.dumps(o.get("verdict"), sort_keys=True))
    with open(f"{OUT}/keys_A.json", "w") as f:
        json.dump(keys, f, sort_keys=True)
    print("wrote", f"{OUT}/keys_A.json")



