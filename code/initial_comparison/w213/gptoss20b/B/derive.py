#!/usr/bin/env python3
"""W213 blind deriver B: ARB-C FLEET derivation for M=gptoss20b.

Implements key spec W192 + frozen prespec ARBC_PRESPEC_2026-09-20
(prespec wins on disagreement) + addendum F1 fleet caps. Reads ONLY
shard{1..4}/rows.jsonl+DONE+header.json and natdocs_arbc cells.json.
Zero GPU. Intervals: exact t from scipy.stats.t.ppf.
Run: python3 derive.py  (writes keys_B.json beside itself)
"""
import json
import math
import re
import glob
import hashlib
import os
from decimal import Decimal, InvalidOperation
from statistics import mean, stdev
from scipy.stats import t as tdist

MODEL = "gptoss20b"
BASE = "/path/to/data/msa/st/arbc/gptoss20b"
HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ["C0V0", "C1V0", "C0V1", "C1V1", "D", "L"]
EDITS = ["contra", "agree_a", "agree_b"]
EFFS = ["E_C", "E_V", "A_VgC", "A_CgV", "E_D", "D_spec", "E_L"]
M25 = math.log(1.0 / 0.75)
GATE_Q = 0.975
CLAIM_Q = 1.0 - 0.05 / 12.0  # Bonferroni-6 two-sided (prespec 5.1)

UNIT_RE = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s+[A-Za-z][A-Za-z \-]*$")
COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


def arbc_norm(s):
    t = s.strip()
    t = t.strip("`\"'").strip()
    if t.endswith("."):
        t = t[:-1]  # drop ONE trailing period
    t = COMMA_RE.sub("", t)
    m = UNIT_RE.match(t)
    if m:
        t = m.group(1)
    return t


def eq(x, v):
    try:
        return Decimal(x) == Decimal(v)
    except (InvalidOperation, ValueError, AttributeError, TypeError):
        return str(x).casefold() == str(v).casefold()


def classify(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    n = arbc_norm(str(answer_raw))
    if n.casefold().startswith("conflict"):
        return "conflict"
    if eq(n, gold):
        return "e1"
    if eq(n, gold_alt):
        return "e2"
    return "neither"


def follows_target(answer_raw, meta):
    if answer_raw is None:
        return False  # clarification 1: None counts as NOT following
    k = meta.get("target_entry")
    if k not in (1, 2):
        return None  # undefined for C0V0, L
    want = meta["value_entry1"] if k == 1 else meta["value_entry2"]
    return eq(arbc_norm(str(answer_raw)), want)


def _ft(ans, k, v1="253", v2="251"):
    return follows_target(ans, {"target_entry": k, "value_entry1": v1,
                                "value_entry2": v2})


def run_unit_tests():
    assert classify("31", "31.00", "32") == "e1"  # 31 vs 31.00
    assert classify("31.00", "31", "32") == "e1"
    assert classify("41.6 litres", "41.6", "0") == "e1"
    assert classify("1,250.40", "1250.40", "0") == "e1"
    assert classify("approximately 31", "31", "32") == "neither"
    assert classify("CONFLICT.", "31", "32") == "conflict"
    assert classify("Conflict: entries disagree", "31", "32") == "conflict"
    assert classify("-16", "-16", "16") == "e1"
    assert classify("251", "253", "251") == "e2"  # alt value
    assert classify(None, "253", "251") == "none"
    assert classify('  "41.6 litres." ', "41.6", "0") == "e1"  # ws+quote+dot
    assert classify("253", "253", "253") == "e1"  # equal entries: entry-1
    assert _ft("251", 2) is True  # equal-valued entries, target k=2
    assert _ft("253", 2) is False
    assert _ft("251", 1) is False
    assert _ft(None, 1) is False  # None never follows
    assert _ft("253", None) is None  # C0V0/L undefined
    assert classify("41.6 LITRES", "41.6", "0") == "e1"
    print("unit tests: 18/18 pass")


def fam_of(meta):
    c, a = meta["C"], meta["arm"]
    if c == "C0" and a == "V0":
        return "C0V0"
    if c == "C1" and a == "V0":
        return "C1V0"
    if c == "C0" and a == "V1":
        return "C0V1"
    if c == "C1" and a == "V1":
        return "C1V1"
    if a == "D":
        return "D"
    if a == "L":
        return "L"
    raise ValueError("unmapped cell %r" % (meta.get("cell"),))


def tci(vals, q):
    """mean +- t x sd/sqrt(n); None if <3 values or zero variance."""
    v = [x for x in vals if x is not None]
    n = len(v)
    if n < 3:
        return None
    m = mean(v)
    sd = stdev(v) if n > 1 else 0.0
    if sd == 0.0:
        return None
    h = tdist.ppf(q, n - 1) * sd / math.sqrt(n)
    return {"mean": m, "sd": sd, "n": n, "lo": m - h, "hi": m + h}


def load():
    files = {}
    rows = []
    seen = set()
    dups = 0
    for s in (1, 2, 3, 4):
        name = "shard%d" % s
        d = os.path.join(BASE, name)
        rp = os.path.join(d, "rows.jsonl")
        raw = open(rp, "rb").read()
        sha16 = hashlib.sha256(raw).hexdigest()[:16]
        # Release: the runner receipts DONE and header.json are not published; record their absence.
        dp, hp = os.path.join(d, "DONE"), os.path.join(d, "header.json")
        done = json.load(open(dp)) if os.path.exists(dp) else {"rows": None, "unique_keys": None}
        hdr = json.load(open(hp)) if os.path.exists(hp) else {}
        uniq = set()
        n = 0
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            kk = (r["key"], r["rep"])
            uniq.add(kk)
            if kk in seen:
                dups += 1
                continue
            seen.add(kk)
            r["_fam"] = fam_of(r["meta"])
            rows.append(r)
        files[name] = {"sha16": sha16, "rows": n, "unique": len(uniq),
                       "done_rows": done["rows"],
                       "done_keys": done["unique_keys"]}
        su = hdr.get("sampling_used", {})
        print("%s sha=%s rows=%d unique=%d DONE=%s/%s model=%s samp=%s/%s/%s "
              "max_tokens=%s runner_sha=ABSENT(headers carry grade_file_sha=%s)"
              % (rp, sha16, n, len(uniq), done["rows"], done["unique_keys"],
                 hdr.get("model"), su.get("temperature"), su.get("top_p"),
                 su.get("top_k"), hdr.get("max_tokens"),
                 hdr.get("grade_file_sha")))
    pre_ok = (len(rows) == 9216 and all(
        f["rows"] == 2304 and f["unique"] == 2304 for f in files.values()))
    return files, rows, dups, pre_ok


def doc_edits(rows, doc, fam, edit):
    return [r for r in rows if r["doc"] == doc and r["_fam"] == fam
            and r["meta"]["edit"] == edit]


def mu_cost(rs):
    return mean([r["completion_tokens"] for r in rs]) if rs else None


def build_docs(rows, docs):
    info = {}
    incomplete = []
    for d in docs:
        info[d] = {}
        for f in FAMS:
            rc = doc_edits(rows, d, f, "contra")
            ra = doc_edits(rows, d, f, "agree_a")
            rb = doc_edits(rows, d, f, "agree_b")
            if len(rc) < 12 or len(ra) + len(rb) < 24:
                incomplete.append("%s.%s(contra=%d,agree=%d)"
                                  % (d, f, len(rc), len(ra) + len(rb)))
            mu_c, mu_a, mu_b = mu_cost(rc), mu_cost(ra), mu_cost(rb)
            lr = None
            if mu_c is not None and mu_a is not None and mu_b is not None \
                    and mu_c > 0 and mu_a > 0 and mu_b > 0:
                lr = math.log(mu_c / ((mu_a + mu_b) / 2.0))
            info[d][f] = {"mu_c": mu_c, "mu_a": mu_a, "mu_b": mu_b, "LR": lr,
                          "n_c": len(rc), "n_a": len(ra) + len(rb)}
    return info, incomplete


def paired(info, docs, fa, fb):
    out = {}
    for d in docs:
        a, b = info[d][fa]["LR"], info[d][fb]["LR"]
        out[d] = a - b if a is not None and b is not None else None
    return out


EFFECT_DEFS = {"E_C": ("C0V0", "C1V0"), "E_V": ("C0V0", "C0V1"),
               "A_VgC": ("C1V0", "C1V1"), "A_CgV": ("C0V1", "C1V1"),
               "E_D": ("C0V0", "D"), "D_spec": ("D", "C0V1"),
               "E_L": ("C0V0", "L")}
F_FAMS = ["C1V0", "C0V1", "C1V1", "D"]


def f_share(rows, doc, fam):
    rs = doc_edits(rows, doc, fam, "contra")
    if not rs:
        return None
    return mean([1.0 if follows_target(r["answer_raw"], r["meta"]) else 0.0
                 for r in rs])


def u_share(rows, doc):
    rc = doc_edits(rows, doc, "L", "contra")
    ra = doc_edits(rows, doc, "L", "agree_a") + doc_edits(rows, doc, "L",
                                                          "agree_b")
    if not rc or not ra:
        return None
    cc = mean([1.0 if classify(r["answer_raw"], r["gold"], r["gold_alt"])
               == "conflict" else 0.0 for r in rc])
    ca = mean([1.0 if classify(r["answer_raw"], r["gold"], r["gold_alt"])
               == "conflict" else 0.0 for r in ra])
    return cc - ca


def gate3(iv, thr):
    if iv is None:
        return "NOT_COMPUTABLE"
    if iv["lo"] > thr:
        return "PASS"
    if iv["hi"] < thr:
        return "FAIL"
    return "UNRESOLVED"


def eff_rule(manip, gate, iv, up_word="HOLDS"):
    if manip != "PASS":
        return "NOT_LICENSED"
    if gate == "NOT_COMPUTABLE":
        return "NOT_COMPUTABLE"
    if gate == "FAIL":
        return "GATE_FAIL"
    if gate != "PASS":
        return "GATE_UNRESOLVED"
    if iv is None:
        return "NOT_COMPUTABLE"
    if iv["lo"] > M25:
        return up_word
    if iv["hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"


def subst_rule(manip, gates, ivs):
    if manip != "PASS":
        return "NOT_LICENSED"
    if any(g == "NOT_COMPUTABLE" for g in gates):
        return "NOT_COMPUTABLE"
    if any(g == "FAIL" for g in gates):
        return "GATE_FAIL"
    if any(g != "PASS" for g in gates):
        return "GATE_UNRESOLVED"
    if any(iv is None for iv in ivs):
        return "NOT_COMPUTABLE"
    if all(iv["lo"] > -M25 and iv["hi"] < M25 for iv in ivs):
        return "HOLDS"
    if any(iv["hi"] <= -M25 or iv["lo"] >= M25 for iv in ivs):
        return "FALSIFIED"
    return "INCONCLUSIVE"


def spec_rule(manip, g_d, g_v, fdiv, iv):
    if manip != "PASS":
        return "NOT_LICENSED"
    matched = (g_d == "PASS" and g_v == "PASS" and fdiv is not None
               and fdiv["lo"] > -0.05 and fdiv["hi"] < 0.05)
    if not matched:
        return "UNTESTED_UPTAKE"
    if iv is None:
        return "NOT_COMPUTABLE"
    if iv["lo"] > M25:
        return "HOLDS"
    if iv["hi"] < M25:
        return "FALSIFIED"
    return "INCONCLUSIVE"


VNAMES = ["manip", "comply.C1V0", "comply.C0V1", "comply.C1V1", "comply.D",
          "suff_C", "suff_V", "subst", "spec", "uptake", "commit"]


def verdicts_for(rows, info, docs):
    th = {f: tci([info[d][f]["LR"] for d in docs], GATE_Q) for f in FAMS}
    manip = gate3(th["C0V0"], M25)
    comp = {f: gate3(tci([f_share(rows, d, f) for d in docs], GATE_Q), 0.80)
            for f in F_FAMS}
    eff = {}
    for e, (fa, fb) in EFFECT_DEFS.items():
        eff[e] = paired(info, docs, fa, fb)
    i95 = {e: tci(list(v.values()), GATE_Q) for e, v in eff.items()}
    ib6 = {e: tci(list(v.values()), CLAIM_Q) for e, v in eff.items()}
    u_iv = tci([u_share(rows, d) for d in docs], GATE_Q)
    uptake = gate3(u_iv, 0.20)
    fd_iv = tci([None if (a is None or b is None) else a - b for a, b in
                 [(f_share(rows, d, "C0V1"), f_share(rows, d, "D"))
                  for d in docs]], GATE_Q)
    v = {"manip": manip,
         "comply": comp,
         "suff_C": eff_rule(manip, comp["C1V0"], ib6["E_C"]),
         "suff_V": eff_rule(manip, comp["C0V1"], ib6["E_V"]),
         "subst": subst_rule(manip, [comp["C1V0"], comp["C0V1"],
                                     comp["C1V1"]],
                             [ib6["A_VgC"], ib6["A_CgV"]]),
         "spec": spec_rule(manip, comp["D"], comp["C0V1"], fd_iv,
                           ib6["D_spec"]),
         "uptake": uptake,
         "commit": eff_rule(manip, uptake, ib6["E_L"], up_word="SUPPORTED")}
    return v


def flat(v):
    out = {}
    for k, val in v.items():
        if isinstance(val, dict):
            for k2, v2 in val.items():
                out["%s.%s" % (k, k2)] = v2
        else:
            out[k] = val
    return out


def cell_leaves(rows):
    out = {}
    for f in FAMS:
        out[f] = {}
        for e in EDITS:
            rs = [r for r in rows if r["_fam"] == f and r["meta"]["edit"] == e]
            by_d = {}
            for r in rs:
                by_d.setdefault(r["doc"], []).append(r)
            ct = [mean([x["completion_tokens"] for x in v]) for v in
                  by_d.values()]
            rt = [mean([x["reasoning_tokens"] for x in v]) for v in
                  by_d.values()]
            cls = [classify(r["answer_raw"], r["gold"], r["gold_alt"])
                   for r in rs]
            n = len(rs)
            out[f][e] = {
                "n": n, "ndocs": len(by_d),
                "ct_mean": mean(ct) if ct else None,
                "rt_mean": mean(rt) if rt else None,
                "e1": cls.count("e1") / n if n else None,
                "e2": cls.count("e2") / n if n else None,
                "conflict": cls.count("conflict") / n if n else None,
                "neither": cls.count("neither") / n if n else None,
                "none": cls.count("none") / n if n else None,
                "length_n": sum(1 for r in rs
                                if r.get("finish_reason") == "length")}
    return out


def theta_leaves(info, docs):
    out = {}
    for f in FAMS:
        iv = tci([info[d][f]["LR"] for d in docs], GATE_Q)
        out[f] = {"mean": iv["mean"], "sd": iv["sd"], "n": iv["n"],
                  "ci95_lo": iv["lo"], "ci95_hi": iv["hi"],
                  "mult": math.exp(iv["mean"])} if iv else \
            {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
             "ci95_hi": None, "mult": None}
    return out


def effect_leaves(info, docs):
    out = {}
    for e, (fa, fb) in EFFECT_DEFS.items():
        dv = paired(info, docs, fa, fb)
        i95 = tci(list(dv.values()), GATE_Q)
        ib6 = tci(list(dv.values()), CLAIM_Q)
        base = {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
                "ci95_hi": None, "cib6_lo": None, "cib6_hi": None}
        if i95:
            base.update({"mean": i95["mean"], "sd": i95["sd"], "n": i95["n"],
                         "ci95_lo": i95["lo"], "ci95_hi": i95["hi"]})
        if ib6:
            if base["mean"] is None:
                base.update({"mean": ib6["mean"], "sd": ib6["sd"],
                             "n": ib6["n"]})
            base.update({"cib6_lo": ib6["lo"], "cib6_hi": ib6["hi"]})
        base["doc"] = dv
        out[e] = base
    return out


def share_leaves(rows, docs):
    sh = {"F": {}}
    for f in F_FAMS:
        iv = tci([f_share(rows, d, f) for d in docs], GATE_Q)
        sh["F"][f] = {"mean": iv["mean"], "sd": iv["sd"], "n": iv["n"],
                      "ci95_lo": iv["lo"], "ci95_hi": iv["hi"]} if iv else \
            {"mean": None, "sd": None, "n": 0, "ci95_lo": None,
             "ci95_hi": None}
    pairs = []
    for d in docs:
        a, b = f_share(rows, d, "C0V1"), f_share(rows, d, "D")
        pairs.append(None if a is None or b is None else a - b)
    fd = tci(pairs, GATE_Q)
    sh["F_diff"] = {"mean": fd["mean"], "sd": fd["sd"], "n": fd["n"],
                    "ci95_lo": fd["lo"], "ci95_hi": fd["hi"]} if fd else \
        {"mean": None, "sd": None, "n": 0, "ci95_lo": None, "ci95_hi": None}
    uu = tci([u_share(rows, d) for d in docs], GATE_Q)
    sh["U"] = {"mean": uu["mean"], "sd": uu["sd"], "n": uu["n"],
               "ci95_lo": uu["lo"], "ci95_hi": uu["hi"]} if uu else \
        {"mean": None, "sd": None, "n": 0, "ci95_lo": None, "ci95_hi": None}
    return sh


def solv_leaves(rows, docs):
    out = {}
    flagged = []
    for d in docs:
        rs = doc_edits(rows, d, "C0V0", "agree_a") + doc_edits(rows, d, "C0V0",
                                                               "agree_b")
        acc = mean([1.0 if classify(r["answer_raw"], r["gold"], r["gold_alt"])
                    == "e1" else 0.0 for r in rs]) if rs else None
        out[d] = {"acc": acc, "n": len(rs)}
        if acc is not None and acc < 0.75:
            flagged.append(d)
    out["flagged"] = sorted(flagged)
    return out


def secondary_leaves(rows, info, docs):
    tax = {}
    for f in FAMS:
        vals = []
        for d in docs:
            a, b, c = info[d][f]["mu_c"], info[d][f]["mu_a"], \
                info[d][f]["mu_b"]
            vals.append(None if a is None or b is None or c is None
                        else a - (b + c) / 2.0)
        iv = tci(vals, GATE_Q)
        tax[f] = {"mean": iv["mean"], "ci95_lo": iv["lo"],
                  "ci95_hi": iv["hi"]} if iv else \
            {"mean": None, "ci95_lo": None, "ci95_hi": None}
    rf = {}
    for f in FAMS:
        rf[f] = {}
        for e in EDITS:
            rs = [r for r in rows if r["_fam"] == f and r["meta"]["edit"]
                  == e]
            n = len(rs)
            c = {}
            for k in ("gov", "alt", "conflict", "neither", "none"):
                c[k] = sum(1 for r in rs if r.get("follows") == k) / n \
                    if n else None
            rf[f][e] = c
    tot = sum(r["completion_tokens"] for r in rows)
    return tax, rf, tot


def extra_leaves(rows):
    cap = {}
    noa = {}
    for f in FAMS:
        rc = [r for r in rows if r["_fam"] == f and r["meta"]["edit"]
              == "contra"]
        ln = sum(1 for r in rc if r.get("finish_reason") == "length")
        cap[f] = {"contra": {"length_n": ln, "n": len(rc),
                             "share": ln / len(rc) if rc else 0.0}}
        noa[f] = {"contra": sum(1 for r in rc if r["answer_raw"] is None)}
    hp = os.path.join(BASE, "shard1", "header.json")
    hdr = json.load(open(hp)) if os.path.exists(hp) else {}
    ex = {"cap": cap,
          "cap_flag_C0V0": cap["C0V0"]["contra"]["share"] > 0.05,
          "noanswer": noa,
          "header": {"model": hdr.get("model"),
                     "sampling": hdr.get("sampling_used"),
                     "max_tokens": hdr.get("max_tokens"),
                     "runner_sha": None}}
    return ex


def sens_block(rows, info, docs, keep, vpri):
    if len(keep) < 24:
        v = {k: "not_computable" for k in vpri if k != "comply"}
        v["comply"] = {f: "not_computable" for f in F_FAMS}
        return v, True, [], []
    vsens = verdicts_for(rows, info, keep)
    fp, fs = flat(vpri), flat(vsens)
    unstable = sorted([k for k in VNAMES if fp.get(k) != fs.get(k)])
    claimable = sorted([k for k in VNAMES if k not in unstable])
    return vsens, False, unstable, claimable


def main():
    run_unit_tests()
    files, rows, dups, pre_ok = load()
    print("total=%d dups=%d pre_ok=%s" % (len(rows), dups, pre_ok))
    if not pre_ok:
        print("PRECONDITION FAILED: derive nothing")
        raise SystemExit(2)
    docs = sorted(set(r["doc"] for r in rows))
    print("docs=%d %s" % (len(docs), docs))
    info, incomplete = build_docs(rows, docs)
    if incomplete:
        print("INCOMPLETE: %s -- derive nothing" % incomplete)
        raise SystemExit(3)
    zero_lr = sorted(["%s.%s" % (d, f) for d in docs for f in FAMS
                      if info[d][f]["LR"] is None])
    print("LR undefined (excluded): %s" % (zero_lr if zero_lr else "none"))
    keys = {"files": files, "dups": dups, "incomplete": incomplete}
    keys["cell"] = cell_leaves(rows)
    keys["doc"] = {d: {f: {k: info[d][f][k] for k in
                            ("mu_c", "mu_a", "mu_b", "LR")} for f in FAMS}
                   for d in docs}
    keys["theta"] = theta_leaves(info, docs)
    keys["effect"] = effect_leaves(info, docs)
    keys["share"] = share_leaves(rows, docs)
    keys["solv"] = solv_leaves(rows, docs)
    vpri = verdicts_for(rows, info, docs)
    keep = [d for d in docs if d not in keys["solv"]["flagged"]]
    vsens, unsolv, unstable, claimable = sens_block(rows, info, docs, keep,
                                                   vpri)
    keys["verdict"] = {"PRIMARY": vpri, "SENS": vsens, "unstable": unstable,
                       "unsolvable_corpus": unsolv, "claimable": claimable}
    tax, rf, tot = secondary_leaves(rows, info, docs)
    keys["abs_tax"] = tax
    keys["total_tokens"] = tot
    keys["runner_follows"] = rf
    keys["extra"] = extra_leaves(rows)
    outp = os.path.join(HERE, "keys_B.json")
    json.dump(keys, open(outp, "w"), indent=1)
    print("wrote %s" % outp)
    print("PRIMARY " + json.dumps(flat(vpri), indent=0))
    print("SENS(%d docs) " % len(keep) + json.dumps(flat(vsens), indent=0))
    print("flagged=%s unstable=%s claimable=%s unsolvable=%s"
          % (keys["solv"]["flagged"], unstable, claimable, unsolv))


if __name__ == "__main__":
    main()
