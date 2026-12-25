"""W219 blind deriver A for ARB-N MAIN nemo30b. Spec: W211 key spec; prespec wins."""
import json, math, hashlib, sys
import numpy as np
from scipy.stats import t as tdist, beta as betadist

BASE = "/path/to/data/msa/st/arbn/nemo30b"
CORP = "/path/to/data/msa/wikicontra/arbn_final"
sys.path.insert(0, CORP)
import arbn_match

h = hashlib.sha256(open(CORP + "/arbn_match.py", "rb").read()).hexdigest()
assert h.startswith("b8735393"), h
ARMS = ["V0", "V1", "D", "L"]
M25 = math.log(1.0 / 0.75)
T95 = 0.975
TB7 = 1.0 - 0.05 / 14.0

def classify(a, a1, a2):
    return arbn_match.classify(a, a1, a2)

def map12(v, a1, a2):
    if v == a1:
        return "a1"
    if v == a2:
        return "a2"
    c = arbn_match.classify(v, a1, a2)
    if c in ("a1", "a2"):
        return c
    return None

UNIT = [
    ("hello world", "Paul Seadlund", "Peter Seadlund", "neither"),
    ("Paul Seadlund", "Paul Seadlund", "Peter Seadlund", "a1"),
    ("Peter Seadlund", "Paul Seadlund", "Peter Seadlund", "a2"),
    ("CONFLICT", "Paul Seadlund", "Peter Seadlund", "conflict"),
    ("Conflict: passages differ", "Paul Seadlund", "Peter Seadlund",
     "conflict"),
    (None, "Paul Seadlund", "Peter Seadlund", "none"),
    ("three", "Three", "Two", "a1"),
    ("nine", "Nine", "Eight", "a1"),
    ("irrelevant text here", "Xavier Vale", "Yara Vale", "neither"),
    ("Paul Seadlund and Peter Seadlund", "Paul Seadlund", "Peter Seadlund",
     None),
]
for _a, _a1, _a2, _e in UNIT:
    _g = classify(_a, _a1, _a2)
    if _e is not None:
        assert _g == _e, (_a, _g, _e)
_agree_cls = [classify("CONFLICT", "Paul Seadlund", "Peter Seadlund"),
              classify("Paul Seadlund and Peter Seadlund",
                       "Paul Seadlund", "Peter Seadlund"),
              classify(None, "Paul Seadlund", "Peter Seadlund")]
assert _agree_cls[0] == "conflict"
assert _agree_cls[2] == "none"
print("UNIT-OK n=%d agree_probe=%s" % (len(UNIT), _agree_cls))

def follows_of(cls, tgt):
    return 1 if (tgt is not None and cls == tgt) else 0

def correct_of(cls, agr):
    return 1 if (agr is not None and cls == agr) else 0

assert follows_of("a1", "a1") == 1
assert follows_of("none", "a1") == 0
assert follows_of("both", "a1") == 0
assert follows_of("conflict", "a2") == 0
assert follows_of("neither", "a2") == 0
assert correct_of("conflict", "a1") == 0
assert correct_of("a1", "a1") == 1
assert correct_of("none", "a1") == 0
assert correct_of("both", "a1") == 0
assert follows_of("a1", None) == 0
print("SCORE-UNIT-OK n=10")

def load_shard(name):
    p = "%s/%s/rows.jsonl" % (BASE, name)
    raw = open(p, "rb").read()
    out = []
    for line in raw.decode().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return raw, out

def sha16(b):
    return hashlib.sha256(b).hexdigest()[:16]

rows_by_stratum = {}
files_leaf = {}
dups = 0
for sh in ("shard_two", "shard_one"):
    raw, rows = load_shard(sh)
    seen = set()
    uniq = []
    for r in rows:
        k = (r["key"], r["rep"])
        if k in seen:
            dups += 1
            continue
        seen.add(k)
        uniq.append(r)
    try:
        done = json.loads(open("%s/%s/DONE" % (BASE, sh)).read())
        drows, dkeys = done["rows"], done["unique_keys"]
    except Exception:
        drows, dkeys = None, None
    files_leaf[sh] = {"sha16": sha16(raw), "rows": len(rows),
                      "unique": len(seen), "done_rows": drows,
                      "done_keys": dkeys}
    for r in uniq:
        st = r["meta"]["stratum"]
        rows_by_stratum.setdefault(st, []).append(r)
print("FILES=", json.dumps(files_leaf), "dups=", dups)

def parse_cell(cell):
    e, x = cell.split(".")
    return e, x

scored = {}
unmappable = []
for st, rows in rows_by_stratum.items():
    for r in rows:
        m = r["meta"]
        e, x = parse_cell(r["cell"])
        cls = classify(r["answer_raw"], m["a1"], m["a2"])
        if e == "contra":
            v = m["value_p%d" % m["target_k"]]
            tgt = map12(v, m["a1"], m["a2"])
            if tgt is None:
                unmappable.append((st, r["doc"], r["key"], v))
            f = follows_of(cls, tgt)
            c = None
        else:
            tgt = None
            agr = map12(m["value_p1"], m["a1"], m["a2"])
            if agr is None:
                unmappable.append((st, r["doc"], r["key"], m["value_p1"]))
            c = correct_of(cls, agr)
            f = None
        cap = (r.get("finish_reason") != "stop")
        scored.setdefault(st, []).append(
            {"doc": r["doc"], "edit": e, "arm": x, "cls": cls,
             "ct": r["completion_tokens"], "rt": r.get("reasoning_tokens"),
             "follows": f, "correct": c, "capped": cap,
             "ans": r["answer_raw"], "key": r["key"], "rep": r["rep"],
             "meta": m})
print("UNMAPPABLE=", json.dumps(unmappable)[:2000], "n=", len(unmappable))

STRATA = {}
for st, S in scored.items():
    insts = {}
    for s in S:
        insts.setdefault(s["doc"], {}).setdefault(
            (s["edit"], s["arm"]), []).append(s)
    exp = {"two": 16, "one": 16}[st]
    inc = []
    for doc, cells in insts.items():
        for cell, L in cells.items():
            if len(L) < 0.75 * exp:
                inc.append([doc, "%s.%s" % cell, len(L)])
    imeta = {}
    for doc, cells in insts.items():
        m = cells[sorted(cells)[0]][0]["meta"]
        imeta[doc] = m
    arts = {}
    for doc, m in imeta.items():
        arts.setdefault(m["cluster"], []).append(doc)
    STRATA[st] = {"S": S, "insts": insts, "imeta": imeta,
                  "arts": arts, "incomplete": inc}
    print(st, "ninst=", len(insts), "nart=", len(arts),
          "incomplete=", inc)

def tcrit(df, p):
    return float(tdist.ppf(p, df))

def summ(vals, p):
    vals = [float(v) for v in vals
            if v is not None and math.isfinite(float(v))]
    n = len(vals)
    if n < 3:
        return {"mean": None, "sd": None, "n": n, "lo": None, "hi": None}
    a = np.array(vals)
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    if not math.isfinite(mean) or not math.isfinite(sd) or sd == 0:
        return {"mean": mean, "sd": sd, "n": n, "lo": None, "hi": None}
    hw = tcrit(n - 1, p) * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "n": n, "lo": mean - hw,
            "hi": mean + hw}

def cp95(k, n):
    lo = float(betadist.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    hi = float(betadist.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return lo, hi

def is_degen(vals):
    v = [float(x) for x in vals
         if x is not None and math.isfinite(float(x))]
    return len(v) >= 1 and max(v) - min(v) == 0.0, v

def mean1(L):
    L = [x for x in L if x is not None]
    return sum(L) / len(L) if L else None

def inst_vals(st, doc, arm, docs=None):
    D = STRATA[st]
    cells = D["insts"][doc]
    m = D["imeta"][doc]
    out = {}
    cL = cells.get(("contra", arm), [])
    muc = mean1([s["ct"] for s in cL]) if cL else None
    out["mu_c"] = muc
    mus = {}
    for e in ("agree_1", "agree_2"):
        eL = cells.get((e, arm), [])
        mus[e] = mean1([s["ct"] for s in eL]) if eL else None
    out["mu_agree_1"] = mus["agree_1"]
    out["mu_agree_2"] = mus["agree_2"]
    av = [v for v in mus.values() if v is not None]
    mug = (sum(av) / len(av)) if av else None
    out["mu_g"] = mug
    if muc and muc > 0 and mug and mug > 0:
        out["LR"] = math.log(muc / mug)
    else:
        out["LR"] = None
    return out

def share_inst(st, doc, edit, arm, kind, docs=None):
    cells = STRATA[st]["insts"][doc]
    if kind == "follows":
        L = cells.get((edit, arm), [])
        L = [s for s in L if s["follows"] is not None]
        return mean1([s["follows"] for s in L]) if L else None
    if kind == "confL":
        if edit == "agree_all":
            m = STRATA[st]["imeta"][doc]
            L = []
            for e in m["agree_edits"]:
                L += cells.get((e, arm), [])
        else:
            L = cells.get((edit, arm), [])
        L = [s for s in L if s["cls"] is not None]
        return mean1([1 if s["cls"] == "conflict" else 0
                      for s in L]) if L else None
    raise ValueError(kind)

EFFDEF = {"E_V": ("V0", "V1"), "E_D": ("V0", "D"),
          "D_spec": ("D", "V1"), "E_L": ("V0", "L")}

def art_LRa(st, art, arm, keep):
    D = STRATA[st]
    vs = []
    for doc in D["arts"][art]:
        if doc not in keep:
            continue
        v = inst_vals(st, doc, arm)["LR"]
        if v is not None and math.isfinite(v):
            vs.append(v)
    return sum(vs) / len(vs) if vs else None

def art_share(st, art, fn, keep):
    D = STRATA[st]
    vs = []
    for doc in D["arts"][art]:
        if doc not in keep:
            continue
        v = fn(doc)
        if v is not None and math.isfinite(v):
            vs.append(v)
    return sum(vs) / len(vs) if vs else None

def share_gate(vals, tau):
    dg, v = is_degen(vals)
    vv = [x for x in vals
          if x is not None and math.isfinite(float(x))]
    if dg and len(vv) == len(vals) and len(vv) > 0:
        c = vv[0]
        n = len(vv)
        k = sum(1 for x in vv if x > tau)
        lo, hi = cp95(k, n)
        if k == n and lo > tau:
            g = "PASS"
        elif k == 0 and hi < tau:
            g = "FAIL"
        else:
            g = "UNRESOLVED"
        return {"degenerate": True, "cp_lo": lo, "cp_hi": hi, "k": k,
                "n": n, "c": c, "gate": g, "s": None}
    s = summ(vals, T95)
    if s["lo"] is None:
        g = "NOT_COMPUTABLE"
    elif s["lo"] > tau:
        g = "PASS"
    elif s["hi"] < tau:
        g = "FAIL"
    else:
        g = "UNRESOLVED"
    return {"degenerate": False, "gate": g, "s": s}

def TES(s):
    return {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
            "ci95_lo": s["lo"], "ci95_hi": s["hi"]}

def derive_set(st, keep):
    D = STRATA[st]
    arts = sorted(D["arts"])
    O = {"keep": sorted(keep)}
    O["theta"] = {}
    th = {}
    for x in ARMS:
        av = [(a, art_LRa(st, a, x, keep)) for a in arts]
        got = [(a, v) for a, v in av if v is not None]
        J = [a for a, v in got]
        s95 = summ([v for _, v in got], T95)
        sB7 = summ([v for _, v in got], TB7)
        th[x] = {"J": J, "s95": s95, "sB7": sB7,
                 "art": dict(got)}
        O["theta"][x] = {"mean": sB7["mean"], "sd": sB7["sd"],
                         "n": sB7["n"], "ci95_lo": s95["lo"],
                         "ci95_hi": s95["hi"], "cib7_lo": sB7["lo"],
                         "cib7_hi": sB7["hi"],
                         "relcost": math.exp(sB7["mean"])
                         if sB7["mean"] is not None else None}
    O["effect"] = {}
    for en, (x, y) in EFFDEF.items():
        av = []
        for a in arts:
            vx = art_LRa(st, a, x, keep)
            vy = art_LRa(st, a, y, keep)
            if vx is not None and vy is not None:
                av.append((a, vx - vy))
        got = av
        s95 = summ([v for _, v in got], T95)
        sB7 = summ([v for _, v in got], TB7)
        O["effect"][en] = {"mean": sB7["mean"], "sd": sB7["sd"],
                           "n": sB7["n"], "ci95_lo": s95["lo"],
                           "ci95_hi": s95["hi"], "cib7_lo": sB7["lo"],
                           "cib7_hi": sB7["hi"],
                           "art": dict((a, v) for a, v in got)}
    O["share"] = {}
    F = {}
    for nm, fn in (
            ("F_V1", lambda d: share_inst(st, d, "contra", "V1", "follows")),
            ("F_D", lambda d: share_inst(st, d, "contra", "D", "follows")),
            ("P_L", lambda d: share_inst(st, d, "contra", "L", "confL"))):
        av = [(a, art_share(st, a, fn, keep)) for a in arts]
        F[nm] = av
        g = share_gate([v for _, v in av], 0.80)
        leaf = {"mean": g["s"]["mean"] if g["s"] else None,
                "sd": g["s"]["sd"] if g["s"] else None,
                "n": (g["s"]["n"] if g["s"] else g["n"])}
        if g["s"]:
            leaf.update({"ci95_lo": g["s"]["lo"],
                         "ci95_hi": g["s"]["hi"]})
        else:
            leaf.update({"ci95_lo": None, "ci95_hi": None})
        leaf["degenerate"] = g["degenerate"]
        if g["degenerate"]:
            leaf.update({"cp_lo": g["cp_lo"], "cp_hi": g["cp_hi"],
                         "k": g["k"], "n": g["n"]})
        O["share"][nm] = leaf
        O["share"][nm + "_gate"] = g
    av = []
    for a in arts:
        x = dict(F["F_V1"])[a]
        y = dict(F["F_D"])[a]
        if x is not None and y is not None:
            av.append((a, x - y))
    F["F_diff"] = av
    dg, vv = is_degen([v for _, v in av])
    if dg and len(vv) == len(av) and av:
        d = vv[0]
        pre = abs(d) < 0.05
        leaf = {"mean": d, "sd": 0.0, "n": len(vv),
                "ci95_lo": None, "ci95_hi": None, "degenerate": True,
                "cp_lo": None, "cp_hi": None, "k": None}
    else:
        s = summ([v for _, v in av], T95)
        pre = (s["lo"] is not None and s["lo"] > -0.05
               and s["hi"] < 0.05)
        leaf = {"mean": s["mean"], "sd": s["sd"], "n": s["n"],
                "ci95_lo": s["lo"], "ci95_hi": s["hi"],
                "degenerate": False}
    O["share"]["F_diff"] = leaf
    O["share"]["F_diff_pre"] = pre
    av = []
    for a in arts:
        pl = art_share(
            st, a, lambda d: share_inst(st, d, "contra", "L", "confL"),
            keep)
        pa = art_share(
            st, a, lambda d: share_inst(st, d, "agree_all", "L", "confL"),
            keep)
        if pl is not None and pa is not None:
            av.append((a, pl - pa, pl))
    Uv = [(a, u) for a, u, pl in av]
    g = share_gate([u for _, u in Uv], 0.20)
    leaf = {"mean": g["s"]["mean"] if g["s"] else None,
            "sd": g["s"]["sd"] if g["s"] else None,
            "n": (g["s"]["n"] if g["s"] else g["n"]),
            "ci95_lo": g["s"]["lo"] if g["s"] else None,
            "ci95_hi": g["s"]["hi"] if g["s"] else None,
            "degenerate": g["degenerate"]}
    if g["degenerate"]:
        leaf.update({"cp_lo": g["cp_lo"], "cp_hi": g["cp_hi"],
                     "k": g["k"], "n": g["n"]})
    O["share"]["U"] = leaf
    O["share"]["U_gate"] = g
    O["P_L_art"] = dict((a, pl) for a, u, pl in av)
    return O

def cib7_ok(e, mode):
    if e["cib7_lo"] is None or e["cib7_hi"] is None:
        return "NOT_COMPUTABLE"
    if mode == "above":
        if e["cib7_lo"] > M25:
            return "HOLDS"
        if e["cib7_hi"] < M25:
            return "FALSIFIED"
        return "INCONCLUSIVE"
    if e["cib7_hi"] < M25:
        return "HOLDS"
    if e["cib7_lo"] > M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"

def verdicts(st, O):
    V = {}
    t0 = O["theta"]["V0"]
    if t0["cib7_lo"] is None:
        V["cost"] = "NOT_COMPUTABLE"
    elif t0["cib7_lo"] > M25:
        V["cost"] = "PASS"
    elif t0["cib7_hi"] < M25:
        V["cost"] = "FAIL"
    else:
        V["cost"] = "UNRESOLVED"
    for nm, x in (("comply.V1", "F_V1"), ("comply.D", "F_D")):
        V[nm] = O["share"][x + "_gate"]["gate"]
    cpass = (V["cost"] == "PASS")
    for nm, en in (("suff_V", "E_V"), ("suff_D", "E_D")):
        gx = V["comply.V1" if nm == "suff_V" else "comply.D"]
        if not cpass:
            V[nm] = "NOT_APPLICABLE"
        elif gx == "FAIL":
            V[nm] = "GATE_FAIL"
        elif gx != "PASS":
            V[nm] = "GATE_UNRESOLVED"
        else:
            V[nm] = cib7_ok(O["effect"][en], "above")
    for nm, x in (("resid_V", "V1"), ("resid_D", "D")):
        gx = V["comply.V1" if nm == "resid_V" else "comply.D"]
        if not cpass:
            V[nm] = "NOT_APPLICABLE"
        elif gx == "FAIL":
            V[nm] = "GATE_FAIL"
        elif gx != "PASS":
            V[nm] = "GATE_UNRESOLVED"
        else:
            V[nm] = cib7_ok(O["theta"][x], "below")
    if not cpass:
        V["spec"] = "NOT_APPLICABLE"
    elif not (V["comply.V1"] == "PASS" and V["comply.D"] == "PASS"
              and O["share"]["F_diff_pre"]):
        V["spec"] = "UNTESTED"
    else:
        e = O["effect"]["D_spec"]
        if e["cib7_lo"] is None:
            V["spec"] = "NOT_COMPUTABLE"
        elif e["cib7_lo"] > M25:
            V["spec"] = "HOLDS"
        elif e["cib7_hi"] < M25:
            V["spec"] = "FALSIFIED"
        else:
            V["spec"] = "INCONCLUSIVE"
    V["uptake"] = O["share"]["U_gate"]["gate"]
    if not cpass:
        V["commit"] = "NOT_APPLICABLE"
    elif V["uptake"] == "FAIL":
        V["commit"] = "GATE_FAIL"
    elif V["uptake"] != "PASS":
        V["commit"] = "GATE_UNRESOLVED"
    else:
        r = cib7_ok(O["effect"]["E_L"], "above")
        V["commit"] = {"HOLDS": "SUPPORTED", "FALSIFIED": "FALSIFIED",
                       "INCONCLUSIVE": "INCONCLUSIVE"}.get(r, r)
    g = O["share"]["P_L_gate"]
    pu = O["share"]["P_L"]
    if g["degenerate"]:
        V["partial_uptake"] = bool(g["c"] <= 0.80)
    elif pu["ci95_lo"] is not None:
        V["partial_uptake"] = bool(pu["ci95_lo"] <= 0.80)
    else:
        V["partial_uptake"] = None
    return V

def solv_of(st):
    D = STRATA[st]
    out = {}
    for doc, cells in D["insts"].items():
        L = []
        for e in D["imeta"][doc]["agree_edits"]:
            for s in cells.get((e, "V0"), []):
                if s["correct"] is not None:
                    L.append(s["correct"])
        out[doc] = {"acc": (sum(L) / len(L)) if L else None, "n": len(L)}
    return out

def cell_leaf(st, arm, edit, keep):
    D = STRATA[st]
    L = [s for s in D["S"] if s["arm"] == arm and s["edit"] == edit
         and s["doc"] in keep]
    docs = sorted(set(s["doc"] for s in L))
    cts = [mean1([s["ct"] for s in L if s["doc"] == d]) for d in docs]
    rts = [mean1([s["rt"] for s in L if s["doc"] == d]) for d in docs]
    cnt = {}
    for c in ("a1", "a2", "conflict", "both", "neither", "none"):
        cnt[c] = sum(1 for s in L if s["cls"] == c)
    cap = sum(1 for s in L if s["capped"])
    return ({"n": len(L), "ninst": len(docs),
             "ct_mean": mean1(cts), "rt_mean": mean1(rts),
             "a1": cnt["a1"], "a2": cnt["a2"],
             "conflict": cnt["conflict"], "both": cnt["both"],
             "neither": cnt["neither"], "none": cnt["none"],
             "length_n": cap}, L)

def matcher_of(rows):
    nb = {}
    for s in rows:
        if s["cls"] in ("neither", "both"):
            k = s["ans"] if isinstance(s["ans"], str) else repr(s["ans"])
            nb[k] = nb.get(k, 0) + 1
    n = len(rows)
    nbsh = sum(nb.values()) / n if n else 0.0
    return nbsh, nb

VNAMES = ["cost", "comply.V1", "comply.D", "suff_V", "suff_D",
          "resid_V", "resid_D", "spec", "uptake", "commit"]

KEYS = {}
for st in sorted(STRATA):
    D = STRATA[st]
    solv = solv_of(st)
    flagged = sorted(d for d, v in solv.items()
                     if v["acc"] is not None and v["acc"] < 0.75)
    allk = set(D["insts"])
    sensk = set(d for d in allk if d not in set(flagged))
    a_all = set(D["arts"])
    a_sens = set(a for a in a_all
                 if any(d in sensk for d in D["arts"][a]))
    K = {"files": {s: files_leaf[s] for s in
                   (["shard_two"] if st == "two" else ["shard_one"])},
         "dups": dups, "incomplete": D["incomplete"],
         "unmappable": unmappable}
    for setnm, keep in (("all", allk), ("sens", sensk)):
        O = derive_set(st, keep)
        V = verdicts(st, O)
        sub = {}
        sub["inst"] = dict(
            (d, dict((x, inst_vals(st, d, x)) for x in ARMS))
            for d in sorted(keep))
        sub["art"] = dict(
            (a, dict((x, art_LRa(st, a, x, keep)) for x in ARMS))
            for a in sorted(D["arts"]))
        sub["theta"] = O["theta"]
        sub["effect"] = dict(
            (en, dict(v, art=v["art"])) for en, v in O["effect"].items())
        for nm in ("F_V1", "F_D", "P_L", "U", "F_diff"):
            lf = dict(O["share"][nm])
            for k in ("cp_lo", "cp_hi", "k"):
                lf.setdefault(k, None)
            sub.setdefault("share", {})[nm] = lf
        sub["solv"] = solv
        sub["solv_flagged"] = flagged
        sub["verdict"] = V
        sub["n_articles_kept"] = len(
            [a for a in D["arts"]
             if any(d in keep for d in D["arts"][a])])
        K[setnm] = sub
    nart = len(D["arts"])
    nsens = K["sens"]["n_articles_kept"]
    K["unsolvable_corpus"] = (nsens < 0.75 * nart)
    VA = K["all"]["verdict"]
    VS = K["sens"]["verdict"]
    K["unstable"] = sorted(nm for nm in VNAMES if VA[nm] != VS[nm])
    K["claimable"] = ([] if K["unsolvable_corpus"] else
                      sorted(nm for nm in VNAMES if VA[nm] == VS[nm]))
    K["cell"] = {}
    K["matcher"] = {}
    K["extra"] = {"cap": {}}
    for x in ARMS:
        for e in ("contra", "agree_1", "agree_2"):
            leaf, L = cell_leaf(st, x, e, allk)
            K["cell"].setdefault(x, {})[e] = leaf
            nbsh, nb = matcher_of(L)
            K["matcher"].setdefault(x, {})[e] = {
                "neither_both_share": nbsh}
            n = leaf["n"]
            sh = leaf["length_n"] / n if n else 0.0
            K["extra"]["cap"].setdefault(x, {})[e] = {
                "length_n": leaf["length_n"], "n": n, "share": sh}
    v0c = K["extra"]["cap"]["V0"]["contra"]["share"]
    K["extra"]["cap_flag_V0"] = bool(v0c > 0.05)
    strs = {}
    for s in D["S"]:
        if s["cls"] in ("neither", "both"):
            k = s["ans"] if isinstance(s["ans"], str) else repr(s["ans"])
            strs[k] = strs.get(k, 0) + 1
    K["matcher"]["strings"] = strs
    for x in ("V1", "D"):
        sh = K["matcher"][x]["contra"]["neither_both_share"]
        K["all"]["verdict"]["comply.%s_matcher_limited" % x] = bool(sh > 0.05)
        Ls = [s for s in D["S"] if s["arm"] == x and s["edit"] == "contra"
              and s["doc"] in sensk]
        nbsh, _ = matcher_of(Ls)
        K["sens"]["verdict"]["comply.%s_matcher_limited" % x] = bool(
            nbsh > 0.05)
    K["desc"] = {}
    for split, pred in (
            ("noflag", lambda m: not set(m["flags"]) & {"K", "DUP", "LANG",
                                                        "IMPL"}),
            ("explicit", lambda m: m["contradictType"] == "Explicit"),
            ("implicit", lambda m: m["contradictType"] != "Explicit"),
            ("cue", lambda m: any(m["cue_flags"].values())),
            ("nocue", lambda m: not any(m["cue_flags"].values()))):
        docs = [d for d, m in D["imeta"].items() if pred(m)]
        th = {}
        for x in ARMS:
            vs = [inst_vals(st, d, x)["LR"] for d in docs]
            vs = [v for v in vs if v is not None and math.isfinite(v)]
            th[x] = {"mean": (sum(vs) / len(vs)) if vs else None,
                     "n": len(vs)}
        K["desc"][split] = {"theta": th, "ninst": len(docs)}
    K["abs_cost"] = {}
    for x in ARMS:
        av = []
        for a in sorted(D["arts"]):
            vs = []
            for d in D["arts"][a]:
                iv = inst_vals(st, d, x)
                if (iv["mu_c"] is not None and iv["mu_g"] is not None):
                    vs.append(iv["mu_c"] - iv["mu_g"])
            if vs:
                av.append(sum(vs) / len(vs))
        s = summ(av, T95)
        K["abs_cost"][x] = {"mean": s["mean"], "ci95_lo": s["lo"],
                            "ci95_hi": s["hi"]}
    K["total_tokens"] = sum(s["ct"] for s in D["S"])
    KEYS[st] = K

json.dump(KEYS, open("/path/to/repo/analysis/w219/nemo30b/A/keys_A.json", "w"))
print("WROTE keys_A.json strata=", sorted(KEYS))
for st in sorted(KEYS):
    K = KEYS[st]
    print(st, "theta=",
          json.dumps(dict((x, [K["all"]["theta"][x]["mean"],
                               K["all"]["theta"][x]["relcost"]])
                          for x in ARMS)))
    print(st, "ALL=", json.dumps(K["all"]["verdict"]))
    print(st, "SENS=", json.dumps(K["sens"]["verdict"]))
    print(st, "unstable=", K["unstable"], "claimable=", K["claimable"],
          "unsolv=", K["unsolvable_corpus"])
