#!/usr/bin/env python3
"""W213 olmo32t blind deriver A. Spec: notes/W192_ARBC_KEY_SPEC_2026-09-21.md,
governing: notes/ARBC_PRESPEC_2026-09-20.md (wins on conflict),
fleet: notes/ARBC_ADDENDUM_F1_2026-09-21.md. M = olmo32t."""
import json
import math
import re
import sys
import hashlib
from decimal import Decimal
from pathlib import Path
from scipy.stats import t as tdist

MODEL = "olmo32t"
BASE = Path("/path/to/data/msa/st/arbc/olmo32t")
OUT = Path("/path/to/repo/analysis/w214/olmo32t")
M25 = math.log(1 / 0.75)
FAMS = ["C0V0", "C1V0", "C0V1", "C1V1", "D", "L"]
EDITS = ["contra", "agree_a", "agree_b"]
FT_FAMS = ["C1V0", "C0V1", "C1V1", "D"]
EFFS = ["E_C", "E_V", "A_VgC", "A_CgV", "E_D", "D_spec", "E_L"]


def norm_str(s):
    t = s.strip()
    t = t.strip("\"'`")
    if t.endswith("."):
        t = t[:-1]
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    m = re.match(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$", t)
    if m:
        t = m.group(1)
    return t


def val_eq(a, b):
    if a is None or b is None:
        return False
    sa, sb = str(a), str(b)
    try:
        da, db = Decimal(sa), Decimal(sb)
    except Exception:
        return sa.casefold() == sb.casefold()
    return da == db


def classify(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    n = norm_str(str(answer_raw))
    if n.casefold().startswith("conflict"):
        return "conflict"
    if gold is not None and val_eq(n, str(gold)):
        return "e1"
    if gold_alt is not None and val_eq(n, str(gold_alt)):
        return "e2"
    return "neither"


def follows_target(answer_raw, value_target):
    if answer_raw is None or value_target is None:
        return False
    return val_eq(norm_str(str(answer_raw)), str(value_target))


def selftest():
    assert classify("31", "31.00", "99") == "e1"
    assert classify("31.00", "31", "99") == "e1"
    assert classify("41.6 litres", "41.6", "99") == "e1"
    assert classify("1,250.40", "1250.4", "99") == "e1"
    assert classify("approximately 31", "31", "32") == "neither"
    assert classify("CONFLICT.", "31", "32") == "conflict"
    assert classify("-16", "-16", "16") == "e1"
    assert classify("-16", "16", "-16") == "e2"
    assert classify("253", "253", "253") == "e1"
    assert follows_target("253", "253") is True
    assert classify(None, "1", "2") == "none"
    assert follows_target(None, "1") is False
    assert norm_str('"Deferred"') == "Deferred"
    assert norm_str('Deferred"') == "Deferred"
    assert classify("CONFLICT: entry 2 controls", "5", "6") == "conflict"
    assert classify("31.", "31", "32") == "e1"
    return True
def fam_of(row):
    m = row["meta"]
    c, a = m["C"], m["arm"]
    if c == "C0" and a == "V0":
        return "C0V0"
    if c == "C1" and a == "V0":
        return "C1V0"
    if c == "C0" and a == "V1":
        return "C0V1"
    if c == "C1" and a == "V1":
        return "C1V1"
    if c == "C0" and a == "D":
        return "D"
    if c == "C0" and a == "L":
        return "L"
    raise ValueError("unknown family C=%r arm=%r" % (c, a))


def load_rows():
    files = {}
    rows = []
    seen = set()
    dups = 0
    for s in (1, 2, 3, 4):
        p = BASE / ("shard%d" % s) / "rows.jsonl"
        raw = p.read_bytes()
        sha16 = hashlib.sha256(raw).hexdigest()[:16]
        n = 0
        u0 = len(seen)
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            k = (r["key"], r["rep"])
            if k in seen:
                dups += 1
                continue
            seen.add(k)
            rows.append(r)
        # Release: the runner receipts DONE and header.json are not published; record their absence.
        dp, hp = BASE / ("shard%d" % s) / "DONE", BASE / ("shard%d" % s) / "header.json"
        done = json.loads(dp.read_text()) if dp.exists() else {}
        hdr = json.loads(hp.read_text()) if hp.exists() else {}
        files["shard%d" % s] = {
            "sha16": sha16, "rows": n, "unique": len(seen) - u0,
            "done_rows": done.get("rows"), "done_keys": done.get("unique_keys"),
            "header": hdr,
        }
    cells = json.load(open("/path/to/data/msa/natdocs_arbc/cells.json"))
    docs = sorted(set(c["doc"] for c in cells))
    return files, rows, dups, docs


def check_incomplete(rows, docs):
    inc = []
    for d in docs:
        for f in FAMS:
            nc = sum(1 for r in rows if r["doc"] == d and fam_of(r) == f
                     and r["meta"]["edit"] == "contra")
            na = sum(1 for r in rows if r["doc"] == d and fam_of(r) == f
                     and r["meta"]["edit"] in ("agree_a", "agree_b"))
            if nc < 12 or na < 24:
                inc.append({"doc": d, "family": f, "n_contra": nc, "n_agree": na})
    return inc
def mean(xs):
    return sum(xs) / len(xs) if xs else None


def ssd_sd(xs):
    n = len(xs)
    if n < 2:
        return None
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return math.sqrt(v) if v > 0 else 0.0


def interval(xs, q):
    n = len(xs)
    if n < 3:
        return None
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    if not v > 0:
        return None
    sd = math.sqrt(v)
    tt = float(tdist.ppf(q, n - 1))
    h = tt * sd / math.sqrt(n)
    return (m, sd, n, m - h, m + h)


def cell_leaves(rows, docs):
    out = {}
    for f in FAMS:
        out[f] = {}
        for e in EDITS:
            rr = [r for r in rows if fam_of(r) == f and r["meta"]["edit"] == e]
            n = len(rr)
            ct_dm = []
            rt_dm = []
            for d in docs:
                dd = [r for r in rr if r["doc"] == d]
                if dd:
                    ct_dm.append(mean([r["completion_tokens"] for r in dd]))
                    rt_dm.append(mean([r.get("reasoning_tokens", 0) for r in dd]))
            cls = [classify(r.get("answer_raw"), r.get("gold"), r.get("gold_alt")) for r in rr]
            out[f][e] = {
                "n": n, "ndocs": sum(1 for d in docs if any(r["doc"] == d for r in rr)),
                "ct_mean": mean(ct_dm), "rt_mean": mean(rt_dm),
                "e1": sum(c == "e1" for c in cls) / n if n else None,
                "e2": sum(c == "e2" for c in cls) / n if n else None,
                "conflict": sum(c == "conflict" for c in cls) / n if n else None,
                "neither": sum(c == "neither" for c in cls) / n if n else None,
                "none": sum(c == "none" for c in cls) / n if n else None,
                "length_n": sum(1 for r in rr if r.get("finish_reason") == "length"),
            }
    return out


def doc_lrs(rows, docs):
    doc = {d: {} for d in docs}
    undef = {f: [] for f in FAMS}
    for d in docs:
        for f in FAMS:
            rc = [r["completion_tokens"] for r in rows if r["doc"] == d and fam_of(r) == f
                  and r["meta"]["edit"] == "contra"]
            ra = [r["completion_tokens"] for r in rows if r["doc"] == d and fam_of(r) == f
                  and r["meta"]["edit"] == "agree_a"]
            rb = [r["completion_tokens"] for r in rows if r["doc"] == d and fam_of(r) == f
                  and r["meta"]["edit"] == "agree_b"]
            mu_c, mu_a, mu_b = mean(rc), mean(ra), mean(rb)
            lr = None
            if mu_c is not None and mu_a is not None and mu_b is not None:
                if mu_c > 0 and mu_a > 0 and mu_b > 0 and (mu_a + mu_b) > 0:
                    lr = math.log(mu_c / ((mu_a + mu_b) / 2))
            if lr is None:
                undef[f].append(d)
            doc[d][f] = {"mu_c": mu_c, "mu_a": mu_a, "mu_b": mu_b, "LR": lr}
    theta = {}
    for f in FAMS:
        vals = [doc[d][f]["LR"] for d in docs if doc[d][f]["LR"] is not None]
        iv = interval(vals, 0.975)
        if iv is None:
            theta[f] = {"mean": mean(vals), "sd": ssd_sd(vals), "n": len(vals),
                        "ci95_lo": None, "ci95_hi": None,
                        "mult": math.exp(sum(vals) / len(vals)) if vals else None}
        else:
            m, sd, n, lo, hi = iv
            theta[f] = {"mean": m, "sd": sd, "n": n, "ci95_lo": lo, "ci95_hi": hi,
                        "mult": math.exp(m)}
    return doc, theta, undef
EFFDEF = {
    "E_C": ("C0V0", "C1V0"), "E_V": ("C0V0", "C0V1"),
    "A_VgC": ("C1V0", "C1V1"), "A_CgV": ("C0V1", "C1V1"),
    "E_D": ("C0V0", "D"), "D_spec": ("D", "C0V1"), "E_L": ("C0V0", "L"),
}
QB6 = 1 - 0.05 / 12


def effects(doc, docs):
    out = {}
    for name, (fa, fb) in EFFDEF.items():
        per = {}
        for d in docs:
            la = doc[d][fa]["LR"]
            lb = doc[d][fb]["LR"]
            per[d] = (la - lb) if (la is not None and lb is not None) else None
        vals = [v for v in per.values() if v is not None]
        i95 = interval(vals, 0.975)
        ib6 = interval(vals, QB6)
        base = {"n": len(vals), "mean": mean(vals), "sd": ssd_sd(vals), "doc": per}
        if i95 is None:
            base.update({"ci95_lo": None, "ci95_hi": None})
        else:
            base.update({"ci95_lo": i95[3], "ci95_hi": i95[4]})
        if ib6 is None:
            base.update({"cib6_lo": None, "cib6_hi": None})
        else:
            base.update({"cib6_lo": ib6[3], "cib6_hi": ib6[4]})
        out[name] = base
    return out


def shares(rows, docs):
    fdoc = {f: {} for f in FT_FAMS}
    for f in FT_FAMS:
        for d in docs:
            rr = [r for r in rows if r["doc"] == d and fam_of(r) == f
                  and r["meta"]["edit"] == "contra"]
            hits = sum(1 for r in rr if follows_target(r.get("answer_raw"),
                                                       r["meta"].get("value_target")))
            fdoc[f][d] = (hits / len(rr)) if rr else None
    F = {}
    for f in FT_FAMS:
        vals = [v for v in fdoc[f].values() if v is not None]
        iv = interval(vals, 0.975)
        F[f] = {"mean": mean(vals), "sd": ssd_sd(vals), "n": len(vals),
                "ci95_lo": iv[3] if iv else None, "ci95_hi": iv[4] if iv else None,
                "doc": dict(fdoc[f])}
    fd = {}
    for d in docs:
        a = fdoc["C0V1"].get(d)
        b = fdoc["D"].get(d)
        fd[d] = (a - b) if (a is not None and b is not None) else None
    vd = [v for v in fd.values() if v is not None]
    iv = interval(vd, 0.975)
    F_diff = {"mean": mean(vd), "sd": ssd_sd(vd), "n": len(vd),
              "ci95_lo": iv[3] if iv else None, "ci95_hi": iv[4] if iv else None,
              "doc": fd}
    ud = {}
    for d in docs:
        rc = [r for r in rows if r["doc"] == d and fam_of(r) == "L"
              and r["meta"]["edit"] == "contra"]
        ra = [r for r in rows if r["doc"] == d and fam_of(r) == "L"
              and r["meta"]["edit"] in ("agree_a", "agree_b")]
        sc = sum(1 for r in rc if classify(r.get("answer_raw"), r.get("gold"),
                                           r.get("gold_alt")) == "conflict") / len(rc) if rc else None
        sa = sum(1 for r in ra if classify(r.get("answer_raw"), r.get("gold"),
                                           r.get("gold_alt")) == "conflict") / len(ra) if ra else None
        ud[d] = (sc - sa) if (sc is not None and sa is not None) else None
    uv = [v for v in ud.values() if v is not None]
    iv = interval(uv, 0.975)
    U = {"mean": mean(uv), "sd": ssd_sd(uv), "n": len(uv),
         "ci95_lo": iv[3] if iv else None, "ci95_hi": iv[4] if iv else None,
         "doc": ud}
    return F, F_diff, U


def solvability(rows, docs):
    solv = {}
    for d in docs:
        rr = [r for r in rows if r["doc"] == d and fam_of(r) == "C0V0"
              and r["meta"]["edit"] in ("agree_a", "agree_b")]
        e1 = sum(1 for r in rr if classify(r.get("answer_raw"), r.get("gold"),
                                           r.get("gold_alt")) == "e1")
        solv[d] = {"acc": (e1 / len(rr)) if rr else None, "n": len(rr)}
    flagged = [d for d in docs if solv[d]["acc"] is not None and solv[d]["acc"] < 0.75]
    return solv, flagged
def gate3(lo, hi, thr):
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > thr:
        return "PASS"
    if hi < thr:
        return "FAIL"
    return "UNRESOLVED"


def eff3(lo, hi, margin=M25):
    if lo is None or hi is None:
        return "NOT_COMPUTABLE"
    if lo > margin:
        return "HOLDS"
    if hi < margin:
        return "FALSIFIED"
    return "INCONCLUSIVE"


def verdict_set(theta, eff, F, F_diff, U):
    th = theta["C0V0"]
    manip = gate3(th["ci95_lo"], th["ci95_hi"], M25)
    if manip == "PASS" and (th["ci95_lo"] is None):
        manip = "NOT_COMPUTABLE"
    comply = {f: gate3(F[f]["ci95_lo"], F[f]["ci95_hi"], 0.80) for f in FT_FAMS}
    uptake = gate3(U["ci95_lo"], U["ci95_hi"], 0.20)
    li = (manip != "PASS")

    def suff(fam, ename):
        if eff[ename]["cib6_lo"] is None or comply[fam] == "NOT_COMPUTABLE":
            return "NOT_COMPUTABLE"
        if li:
            return "NOT_LICENSED"
        if comply[fam] == "FAIL":
            return "GATE_FAIL"
        if comply[fam] != "PASS":
            return "GATE_UNRESOLVED"
        return eff3(eff[ename]["cib6_lo"], eff[ename]["cib6_hi"])

    v = {"manip": manip, "comply": comply, "uptake": uptake}
    v["suff_C"] = suff("C1V0", "E_C")
    v["suff_V"] = suff("C0V1", "E_V")
    need = [comply["C1V0"], comply["C0V1"], comply["C1V1"]]
    if eff["A_VgC"]["cib6_lo"] is None or eff["A_CgV"]["cib6_lo"] is None:
        v["subst"] = "NOT_COMPUTABLE"
    elif li:
        v["subst"] = "NOT_LICENSED"
    elif all(c == "PASS" for c in need):
        lo1, hi1 = eff["A_VgC"]["cib6_lo"], eff["A_VgC"]["cib6_hi"]
        lo2, hi2 = eff["A_CgV"]["cib6_lo"], eff["A_CgV"]["cib6_hi"]
        if lo1 is None or hi1 is None or lo2 is None or hi2 is None:
            v["subst"] = "NOT_COMPUTABLE"
        elif -M25 < lo1 and hi1 < M25 and -M25 < lo2 and hi2 < M25:
            v["subst"] = "HOLDS"
        elif hi1 <= -M25 or lo1 >= M25 or hi2 <= -M25 or lo2 >= M25:
            v["subst"] = "FALSIFIED"
        else:
            v["subst"] = "INCONCLUSIVE"
    elif any(c == "FAIL" for c in need):
        v["subst"] = "GATE_FAIL"
    elif any(c == "NOT_COMPUTABLE" for c in need):
        v["subst"] = "NOT_COMPUTABLE"
    else:
        v["subst"] = "GATE_UNRESOLVED"
    pre_null = (comply["D"] == "NOT_COMPUTABLE" or comply["C0V1"] == "NOT_COMPUTABLE"
                or F_diff["ci95_lo"] is None or eff["D_spec"]["cib6_lo"] is None)
    if pre_null:
        v["spec"] = "NOT_COMPUTABLE"
    elif li:
        v["spec"] = "NOT_LICENSED"
    elif not (comply["D"] == "PASS" and comply["C0V1"] == "PASS"
              and F_diff["ci95_lo"] is not None
              and -0.05 < F_diff["ci95_lo"] and F_diff["ci95_hi"] < 0.05):
        v["spec"] = "UNTESTED_UPTAKE"
    else:
        r = eff3(eff["D_spec"]["cib6_lo"], eff["D_spec"]["cib6_hi"])
        v["spec"] = r
    if eff["E_L"]["cib6_lo"] is None or uptake == "NOT_COMPUTABLE":
        v["commit"] = "NOT_COMPUTABLE"
    elif li:
        v["commit"] = "NOT_LICENSED"
    elif uptake == "FAIL":
        v["commit"] = "GATE_FAIL"
    elif uptake != "PASS":
        v["commit"] = "GATE_UNRESOLVED"
    else:
        r = eff3(eff["E_L"]["cib6_lo"], eff["E_L"]["cib6_hi"])
        v["commit"] = {"HOLDS": "SUPPORTED", "FALSIFIED": "FALSIFIED",
                       "INCONCLUSIVE": "INCONCLUSIVE"}.get(r, r)
    return v
def secondary(rows, docs, doc):
    tax = {}
    for f in FAMS:
        per = {}
        for d in docs:
            mu_c = doc[d][f]["mu_c"]
            mu_a = doc[d][f]["mu_a"]
            mu_b = doc[d][f]["mu_b"]
            per[d] = (mu_c - (mu_a + mu_b) / 2) if None not in (mu_c, mu_a, mu_b) else None
        vals = [v for v in per.values() if v is not None]
        iv = interval(vals, 0.975)
        tax[f] = {"mean": mean(vals), "ci95_lo": iv[3] if iv else None,
                  "ci95_hi": iv[4] if iv else None, "doc": per}
    rf = {}
    for f in FAMS:
        rf[f] = {}
        for e in EDITS:
            rr = [r for r in rows if fam_of(r) == f and r["meta"]["edit"] == e]
            n = len(rr)
            c = {"gov": 0, "alt": 0, "conflict": 0, "neither": 0, "none": 0}
            for r in rr:
                k = r.get("follows")
                if k in c:
                    c[k] += 1
            rf[f][e] = {k: (v / n if n else None) for k, v in c.items()}
    total = sum(r["completion_tokens"] for r in rows)
    return tax, rf, total


def extra_leaves(rows, files):
    cap = {}
    noa = {}
    for f in FAMS:
        rr = [r for r in rows if fam_of(r) == f and r["meta"]["edit"] == "contra"]
        n = len(rr)
        ln = sum(1 for r in rr if r.get("finish_reason") == "length")
        cap[f] = {"contra": {"length_n": ln, "n": n, "share": (ln / n if n else None)}}
        noa[f] = {"contra": sum(1 for r in rr if r.get("answer_raw") is None)}
    s0 = cap["C0V0"]["contra"]["share"]
    flag = (s0 is not None and s0 > 0.05)
    h0 = files["shard1"]["header"]
    hdr = {"model": h0.get("model"), "sampling": h0.get("sampling_used"),
           "max_tokens": h0.get("max_tokens"), "runner_sha": None}
    for s in ("shard1", "shard2", "shard3", "shard4"):
        h = files[s]["header"]
        for k in h:
            if "runner" in k.lower() and "sha" in k.lower():
                hdr["runner_sha"] = h[k]
    return {"cap": cap, "cap_flag_C0V0": flag, "noanswer": noa, "header": hdr}
def short_names(v):
    names = {"manip": v["manip"]}
    for f, s in v["comply"].items():
        names["comply." + f] = s
    for k in ("suff_C", "suff_V", "subst", "spec", "uptake", "commit"):
        names[k] = v[k]
    return names


def main():
    selftest()
    files, rows, dups, docs = load_rows()
    for s in ("shard1", "shard2", "shard3", "shard4"):
        f = files[s]
        h = f["header"]
        print("%s sha16=%s rows=%d unique=%d DONE=%s/%s sampling=%s model=...%s" % (
            s, f["sha16"], f["rows"], f["unique"], f["done_rows"], f["done_keys"],
            h.get("sampling_used"), str(h.get("model"))[-12:]))
    print("total unique=%d dups=%d docs=%d" % (len(rows), dups, len(docs)))
    inc = check_incomplete(rows, docs)
    files_out = {s: {k: files[s][k] for k in ("sha16", "rows", "unique", "done_rows", "done_keys")}
                 for s in files}
    if inc:
        keys = {"model": MODEL, "files": files_out, "dups": dups, "incomplete": inc}
        (OUT / "keys_A.json").write_text(json.dumps(keys, indent=1))
        print("INCOMPLETE: %s" % (inc,))
        return
    cell = cell_leaves(rows, docs)
    doc, theta, undef = doc_lrs(rows, docs)
    eff = effects(doc, docs)
    F, Fd, U = shares(rows, docs)
    solv, flagged = solvability(rows, docs)
    tax, rf, total = secondary(rows, docs, doc)
    ext = extra_leaves(rows, files)
    vp = verdict_set(theta, eff, F, Fd, U)
    sens_docs = [d for d in docs if d not in flagged]
    if len(sens_docs) < 24:
        vs = {k: "NOT_COMPUTABLE" for k in
              ["manip", "suff_C", "suff_V", "subst", "spec", "uptake", "commit"]}
        vs["comply"] = {f: "NOT_COMPUTABLE" for f in FT_FAMS}
        unsolv, claim = True, []
    else:
        doc2 = {d: doc[d] for d in sens_docs}
        th2 = {}
        for f in FAMS:
            vals = [doc2[d][f]["LR"] for d in sens_docs if doc2[d][f]["LR"] is not None]
            iv = interval(vals, 0.975)
            th2[f] = {"mean": mean(vals), "sd": ssd_sd(vals), "n": len(vals),
                      "ci95_lo": iv[3] if iv else None, "ci95_hi": iv[4] if iv else None,
                      "mult": math.exp(sum(vals) / len(vals)) if vals else None}
        eff2 = effects(doc, sens_docs)
        F2, Fd2, U2 = shares(rows, sens_docs)
        vs = verdict_set(th2, eff2, F2, Fd2, U2)
        unsolv, claim = False, None
    np_ = short_names(vp)
    ns_ = short_names(vs)
    unstable = sorted([k for k in np_ if np_[k] != ns_.get(k)])
    if claim is None:
        claim = sorted([k for k in np_ if k not in unstable])
    keys = {"model": MODEL, "files": files_out, "dups": dups, "incomplete": inc,
            "cell": cell, "doc": doc, "theta": theta, "effect": eff,
            "share": {"F": F, "F_diff": Fd, "U": U}, "solv": dict(solv, flagged=flagged),
            "verdict": {"PRIMARY": vp, "SENS": vs, "unstable": unstable,
                        "unsolvable_corpus": unsolv, "claimable": claim},
            "abs_tax": tax, "total_tokens": total, "runner_follows": rf,
            "extra": ext, "undefined_LR": undef}
    (OUT / "keys_A.json").write_text(json.dumps(keys, indent=1))
    print("flagged=%s n_sens=%d unstable=%s" % (flagged, len(sens_docs), unstable))
    print(json.dumps({"theta": {f: [theta[f]["mean"], theta[f]["ci95_lo"], theta[f]["ci95_hi"],
                                    theta[f]["mult"]] for f in FAMS},
                      "PRIMARY": vp}, indent=1)[:3000])


if __name__ == "__main__":
    main()

