#!/usr/bin/env python3
"""S563 XFAM Part A DERIVE, implementation B (independent aggregation).

Spec: notes/S563_XFAM_PARTA_DERIVE_BRIEF_2026-11-12.md
(seed 56302, bootstrap B=10000, world-cluster within generator).
Independence: imports ONLY blib.qd_class and blib.is_capped.
Does NOT use blib world/bootstrap/diag and never opens t_transfer.py,
analysis/reb_s8/xfam/derive_partA_A/, or the A note.
CPU only, local. Rerunnable via --models.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = "/path/to/repo"
sys.path.insert(0, os.path.join(_ROOT, "analysis/reb_s7/regrade_B"))
from blib import is_capped, qd_class  # noqa: E402  (only two names used)

CAP = 126976
SEED_DEFAULT = 56302
B_DEFAULT = 10000
PARTA_MODELS = ["anchor", "20b", "120b"]
LEG_MAP = {"anchor": "qwen", "20b": "20b", "120b": "120b"}
IS_GPT = {"anchor": False, "20b": True, "120b": True}
TASKS = os.path.join(_ROOT, "analysis/reb_s8/xfam/tasks/xfam_A.jsonl")
LEGS_DIR = os.path.join(_ROOT, "analysis/reb_r2/xrun")
OUTA = os.path.join(_ROOT, "analysis/reb_s8/xfam/out_%s_A/rows.jsonl")


def norm_side(cls_raw):
    cu = (cls_raw or "").strip().upper()
    if cu in ("A", "B"):
        return cu.lower()
    return None


def is_conflict(cls_raw):
    return (cls_raw or "").strip().upper() == "CONFLICT"


def expected_side(cands, gold):
    if not isinstance(cands, dict):
        return None
    for k, v in cands.items():
        if str(v) == str(gold) and str(k).lower() in ("a", "b"):
            return str(k).lower()
    return None


def tok1(v):
    try:
        i = int(v)
    except Exception:
        return 1
    return i if i >= 1 else 1


def p_star(tE_A, tE_B, tN_A, tN_B):
    num = tE_A - tE_B
    sav = tN_B - tN_A
    if not (tN_B > tN_A):
        return "never"
    if not (tE_A > tE_B):
        return "every p"
    den = num + sav
    if den == 0:
        return "never"
    return num / den


def _snap(x):
    return 0.0 if abs(x) < 1e-9 else x


def p_acc(e_A, e_B, h_A, h_B):
    """R1.2: direction of the accuracy crossing. Returns (label, px)."""
    dE = _snap(e_B - e_A)
    dH = _snap(h_B - h_A)
    den = dE + dH
    if abs(den) < 1e-12:
        return ("every p", None) if dE >= 0 else ("never", None)
    px = dE / den
    if den > 0:
        if px >= 1:
            return ("every p", None)
        if px < 0:
            return ("never", None)
        return ("p <= %.4f" % px, px)
    if px <= 0:
        return ("every p", None)
    if px > 1:
        return ("never", None)
    return ("p >= %.4f" % px, px)


def p_acc_px(e_A, e_B, h_A, h_B):
    """Numeric crossing threshold (or None) for bootstrap CIs."""
    dE = e_B - e_A
    dH = h_B - h_A
    den = dE + dH
    if den == 0:
        return None
    return dE / den


def load_tasks(path=TASKS):
    items = {}
    worlds_E = defaultdict(list)
    items_N = []
    gen_E = defaultdict(set)
    for line in open(path):
        r = json.loads(line)
        m = r.get("meta", {})
        key = r["key"]
        items[key] = {
            "stratum": m.get("stratum"),
            "generator": m.get("generator"),
            "twin": m.get("twin"),
            "twin_id": m.get("twin_id"),
            "doc": r.get("doc"),
            "gold": r.get("gold"),
            "candidates": m.get("candidates", {}),
        }
    for key, it in items.items():
        if it["stratum"] == "E":
            worlds_E[it["twin_id"]].append(key)
            gen_E[it["generator"]].add(it["twin_id"])
        elif it["stratum"] == "N":
            items_N.append(key)
    return items, worlds_E, items_N


def sc_answer(vote_a, vote_b, k):
    if vote_a >= k and vote_a > vote_b:
        return "a"
    if vote_b >= k and vote_b > vote_a:
        return "b"
    return "CONFLICT"


def load_partA(model, tasks_items):
    path = OUTA % model
    is_gpt = IS_GPT[model]
    rows = []
    for line in open(path):
        rows.append(json.loads(line))
    per_item = defaultdict(list)
    class_ct = Counter()
    capped_n = 0
    for r in rows:
        m = r.get("meta", {})
        cands = m.get("candidates", {})
        cls_raw, _ = qd_class(r.get("text", ""), cands, is_gpt, True)
        cap = bool(is_capped(r, CAP))
        class_ct[cls_raw] += 1
        if cap:
            capped_n += 1
        per_item[r["key"]].append({
            "rep": r.get("rep"), "cls": cls_raw,
            "side": norm_side(cls_raw), "capped": cap,
            "c": tok1(r.get("completion_tokens")),
            "rtok": tok1(r.get("reasoning_tokens")),
            "gold": r.get("gold"), "cands": cands,
        })
    return rows, per_item, class_ct, capped_n


def sc_derive(per_item, tasks_items):
    out = {}
    for key, lst in per_item.items():
        ti = tasks_items.get(key)
        exp = expected_side(ti["candidates"], ti["gold"]) if ti else None
        votes_a = sum(1 for s in lst if s["side"] == "a" and not s["capped"])
        votes_b = sum(1 for s in lst if s["side"] == "b" and not s["capped"])
        csum = sum(s["c"] for s in lst)
        rsum = sum(s["rtok"] for s in lst)
        ans = {k: sc_answer(votes_a, votes_b, k) for k in (3, 4, 5)}
        s0 = None
        for s in lst:
            if s["rep"] == 0:
                s0 = s
                break
        if s0 is None:
            s0 = sorted(lst, key=lambda d: d["rep"])[0]
        if s0["capped"] or s0["side"] is None:
            s0_ans = "CONFLICT"
        else:
            s0_ans = s0["side"]
        out[key] = {"exp": exp, "votes": (votes_a, votes_b),
                    "ans": ans, "c": csum, "r": rsum,
                    "s0_cls": s0["cls"], "s0_cap": s0["capped"],
                    "s0_ans": s0_ans, "s0_c": s0["c"],
                    "s0_r": s0["rtok"], "n": len(lst)}
    return out


def load_legs(model):
    legm = LEG_MAP[model]
    is_gpt = IS_GPT[model]
    path = os.path.join(LEGS_DIR, "legs_%s.jsonl" % legm)
    per = defaultdict(list)
    class_ct = Counter()
    capped_n = 0
    nrows = 0
    for line in open(path):
        r = json.loads(line)
        m = r.get("meta", {})
        if m.get("arm") not in ("U", "ET-3"):
            continue
        nrows += 1
        cls_raw, _ = qd_class(r.get("text", ""), m.get("candidates", {}),
                              is_gpt, True)
        cap = bool(is_capped(r, CAP))
        class_ct[(m.get("arm"), m.get("stratum"), cls_raw)] += 1
        if cap:
            capped_n += 1
        exp = expected_side(m.get("candidates", {}), r.get("gold"))
        per[(m.get("arm"), r.get("rep"))].append(r)
    grp = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        m = r.get("meta", {})
        arm = m.get("arm")
        if arm not in ("U", "ET-3"):
            continue
        cls_raw, _ = qd_class(r.get("text", ""), m.get("candidates", {}),
                              is_gpt, True)
        cap = bool(is_capped(r, CAP))
        exp = expected_side(m.get("candidates", {}), r.get("gold"))
        if m.get("stratum") == "E":
            wid = m.get("twin_id")
            twin = m.get("twin")
            grp[(arm, "E", wid)][r.get("rep")].append({
                "twin": twin, "cls": cls_raw,
                "side": norm_side(cls_raw), "cap": cap,
                "exp": exp, "c": tok1(r.get("completion_tokens")),
                "r": tok1(r.get("reasoning_tokens"))})
        else:
            doc = r.get("doc")
            grp[(arm, "N", doc)][r.get("rep")].append({
                "cls": cls_raw, "side": norm_side(cls_raw),
                "cap": cap, "exp": exp,
                "c": tok1(r.get("completion_tokens")),
                "r": tok1(r.get("reasoning_tokens"))})
    return {"nrows": nrows, "class_ct": dict(class_ct),
            "capped": capped_n, "grp": grp, "path": path}


def point_stats(tasks_items, worlds_E, items_N, sc, legs_grp):
    E_worlds = sorted(worlds_E.keys())
    wgen = {}
    for w, keys in worlds_E.items():
        g = None
        for k in keys:
            g = tasks_items[k]["generator"]
            break
        wgen[w] = g
    ngen = {}
    for k in items_N:
        ngen[k] = tasks_items[k]["generator"]
    ms = ["SC3", "SC4", "SC5", "S0", "U", "ET3"]
    kmap = {"SC3": 3, "SC4": 4, "SC5": 5}
    perW_fail = {m: {} for m in ms}
    perW_c = {m: {} for m in ms}
    perW_r = {m: {} for m in ms}
    perI_c = {m: {} for m in ms}
    perI_r = {m: {} for m in ms}
    perN_conf = {m: {} for m in ms}
    perW_clist = {m: {} for m in ms}
    perW_rlist = {m: {} for m in ms}
    perN_clist = {m: {} for m in ms}
    perN_rlist = {m: {} for m in ms}
    for w, keys in worlds_E.items():
        for m in ("SC3", "SC4", "SC5"):
            k = kmap[m]
            fails = [1 if sc[key]["ans"][k] != sc[key]["exp"] else 0
                     for key in keys]
            perW_fail[m][w] = 1.0 if max(fails) == 1 else 0.0
            perW_c[m][w] = sum(sc[key]["c"] for key in keys) / len(keys)
            perW_r[m][w] = sum(sc[key]["r"] for key in keys) / len(keys)
            perW_clist[m][w] = [perW_c[m][w]]
            perW_rlist[m][w] = [perW_r[m][w]]
        fails0 = [1 if (sc[key]["s0_ans"] != sc[key]["exp"]) else 0
                  for key in keys]
        perW_fail["S0"][w] = 1.0 if max(fails0) == 1 else 0.0
        perW_c["S0"][w] = sum(sc[key]["s0_c"] for key in keys) / len(keys)
        perW_r["S0"][w] = sum(sc[key]["s0_r"] for key in keys) / len(keys)
        perW_clist["S0"][w] = [perW_c["S0"][w]]
        perW_rlist["S0"][w] = [perW_r["S0"][w]]
        for arm, m in (("U", "U"), ("ET-3", "ET3")):
            reps = set(legs_grp.get((arm, "E", w), {}).keys())
            if not reps:
                perW_fail[m][w] = float("nan")
                perW_c[m][w] = float("nan")
                perW_r[m][w] = float("nan")
                continue
            fr, cr, rr = [], [], []
            for rep in reps:
                rows = legs_grp[(arm, "E", w)][rep]
                pf = 0
                for tw in rows:
                    if tw["cap"] or tw["side"] != tw["exp"]:
                        pf = 1
                        break
                fr.append(pf)
                cr.append(sum(t["c"] for t in rows) / len(rows))
                rr.append(sum(t["r"] for t in rows) / len(rows))
            perW_fail[m][w] = sum(fr) / len(fr)
            perW_c[m][w] = sum(cr) / len(cr)
            perW_r[m][w] = sum(rr) / len(rr)
            perW_clist[m][w] = list(cr)
            perW_rlist[m][w] = list(rr)
        for key in keys:
            for m in ("SC3", "SC4", "SC5"):
                k = kmap[m]
                perI_c[m][key] = sc[key]["c"]
                perI_r[m][key] = sc[key]["r"]
            perI_c["S0"][key] = sc[key]["s0_c"]
            perI_r["S0"][key] = sc[key]["s0_r"]
    for arm, m in (("U", "U"), ("ET-3", "ET3")):
        for key in [k for keys in worlds_E.values() for k in keys]:
            ti = tasks_items[key]
            wid = ti["twin_id"]
            twin = ti["twin"]
            vals = []
            valr = []
            for rep, rows in legs_grp.get((arm, "E", wid), {}).items():
                for tw in rows:
                    if tw["twin"] == twin:
                        vals.append(tw["c"])
                        valr.append(tw["r"])
            perI_c[m][key] = sum(vals) / len(vals) if vals else float("nan")
            perI_r[m][key] = sum(valr) / len(valr) if valr else float("nan")
    for key in items_N:
        for m in ("SC3", "SC4", "SC5"):
            k = kmap[m]
            perN_conf[m][key] = 1.0 if sc[key]["ans"][k] == "CONFLICT" else 0.0
            perI_c[m][key] = sc[key]["c"]
            perI_r[m][key] = sc[key]["r"]
            perN_clist[m][key] = [sc[key]["c"]]
            perN_rlist[m][key] = [sc[key]["r"]]
        perN_conf["S0"][key] = 1.0 if is_conflict(sc[key]["s0_cls"]) else 0.0
        perI_c["S0"][key] = sc[key]["s0_c"]
        perI_r["S0"][key] = sc[key]["s0_r"]
        perN_clist["S0"][key] = [sc[key]["s0_c"]]
        perN_rlist["S0"][key] = [sc[key]["s0_r"]]
        for arm, m in (("U", "U"), ("ET-3", "ET3")):
            d = legs_grp.get((arm, "N", tasks_items[key]["doc"]), {})
            if not d:
                doc2 = None
                for (a2, s2, dd), rd in legs_grp.items():
                    if a2 == arm and s2 == "N" and dd == key:
                        d = rd
                        break
            cr = [sum(t["c"] for t in rows) / len(rows)
                  for rows in d.values()] if d else [float("nan")]
            rr = [sum(t["r"] for t in rows) / len(rows)
                  for rows in d.values()] if d else [float("nan")]
            fr = []
            for rows in (d.values() if d else []):
                f = 0
                for t in rows:
                    if is_conflict(t["cls"]):
                        f = 1
                        break
                fr.append(float(f))
            perN_conf[m][key] = sum(fr) / len(fr) if fr else float("nan")
            perI_c[m][key] = sum(cr) / len(cr)
            perI_r[m][key] = sum(rr) / len(rr)
            perN_clist[m][key] = list(cr)
            perN_rlist[m][key] = list(rr)
    import math as _m
    perI_lc = {m: {} for m in ms}
    perI_lr = {m: {} for m in ms}
    perW_lc = {m: {} for m in ms}
    perW_lr = {m: {} for m in ms}
    perN_rep_lc = {"U": {}, "ET3": {}}
    perN_rep_lr = {"U": {}, "ET3": {}}
    perW_rep_lc = {"U": {}, "ET3": {}}
    perW_rep_lr = {"U": {}, "ET3": {}}
    for key, v in sc.items():
        lc = _m.log(v["c"]) if v["c"] > 0 else float("nan")
        lr = _m.log(v["r"]) if v["r"] > 0 else float("nan")
        for m in ("SC3", "SC4", "SC5"):
            perI_lc[m][key] = lc
            perI_lr[m][key] = lr
        s0c = v["s0_c"]
        s0r = v["s0_r"]
        perI_lc["S0"][key] = _m.log(s0c) if s0c > 0 else float("nan")
        perI_lr["S0"][key] = _m.log(s0r) if s0r > 0 else float("nan")
    for key in items_N:
        doc = tasks_items[key]["doc"]
        for arm, m in (("U", "U"), ("ET-3", "ET3")):
            d = legs_grp.get((arm, "N", doc), {})
            if not d:
                for (a2, s2, dd), rd in legs_grp.items():
                    if a2 == arm and s2 == "N" and dd == key:
                        d = rd
                        break
            rep_logs = {}
            rep_logr = {}
            for rep, rows in d.items():
                ct = sum(t["c"] for t in rows) / len(rows)
                rt = sum(t["r"] for t in rows) / len(rows)
                if ct > 0:
                    rep_logs[rep] = _m.log(ct)
                if rt > 0:
                    rep_logr[rep] = _m.log(rt)
            perN_rep_lc[m][key] = rep_logs
            perN_rep_lr[m][key] = rep_logr
            perI_lc[m][key] = (sum(rep_logs.values()) / len(rep_logs)
                               if rep_logs else float("nan"))
            perI_lr[m][key] = (sum(rep_logr.values()) / len(rep_logr)
                               if rep_logr else float("nan"))
    for w, keys in worlds_E.items():
        for m in ("SC3", "SC4", "SC5", "S0"):
            vals = [perI_lc[m][k] for k in keys
                    if k in perI_lc[m] and perI_lc[m][k] == perI_lc[m][k]]
            vals_r = [perI_lr[m][k] for k in keys
                      if k in perI_lr[m] and perI_lr[m][k] == perI_lr[m][k]]
            perW_lc[m][w] = sum(vals) / len(vals) if vals else float("nan")
            perW_lr[m][w] = (sum(vals_r) / len(vals_r) if vals_r
                             else float("nan"))
        for arm, m in (("U", "U"), ("ET-3", "ET3")):
            d = legs_grp.get((arm, "E", w), {})
            rep_w = {}
            rep_w_r = {}
            for rep, rows in d.items():
                ls = [_m.log(t["c"]) for t in rows if t["c"] > 0]
                lr = [_m.log(t["r"]) for t in rows if t["r"] > 0]
                if ls:
                    rep_w[rep] = sum(ls) / len(ls)
                if lr:
                    rep_w_r[rep] = sum(lr) / len(lr)
            perW_rep_lc[m][w] = rep_w
            perW_rep_lr[m][w] = rep_w_r
            by_twin = defaultdict(list)
            by_twin_r = defaultdict(list)
            for rep, rows in d.items():
                for t in rows:
                    if t["c"] > 0:
                        by_twin[t["twin"]].append(_m.log(t["c"]))
                    if t["r"] > 0:
                        by_twin_r[t["twin"]].append(_m.log(t["r"]))
            twin_means = [sum(v) / len(v) for v in by_twin.values() if v]
            twin_means_r = [sum(v) / len(v) for v in by_twin_r.values()
                            if v]
            perW_lc[m][w] = (sum(twin_means) / len(twin_means)
                             if twin_means else float("nan"))
            perW_lr[m][w] = (sum(twin_means_r) / len(twin_means_r)
                             if twin_means_r else float("nan"))
    return {"E_worlds": E_worlds, "wgen": wgen, "ngen": ngen,
            "perW_fail": perW_fail, "perW_c": perW_c, "perW_r": perW_r,
            "perI_c": perI_c, "perI_r": perI_r, "perN_conf": perN_conf,
            "perW_clist": perW_clist, "perW_rlist": perW_rlist,
            "perN_clist": perN_clist, "perN_rlist": perN_rlist,
            "perI_lc": perI_lc, "perI_lr": perI_lr,
            "perW_lc": perW_lc, "perW_lr": perW_lr,
            "perN_rep_lc": perN_rep_lc, "perN_rep_lr": perN_rep_lr,
            "perW_rep_lc": perW_rep_lc, "perW_rep_lr": perW_rep_lr}


def base_estimates(S, E_keys, N_keys):
    ms = ["SC3", "SC4", "SC5", "S0", "U", "ET3"]
    out = {}
    for m in ms:
        fails = [S["perW_fail"][m][w] for w in S["E_worlds"]]
        confs = [S["perN_conf"][m][k] for k in N_keys]
        te = sum(S["perI_c"][m][k] for k in E_keys) / len(E_keys)
        tn = sum(S["perI_c"][m][k] for k in N_keys) / len(N_keys)
        te_r = sum(S["perI_r"][m][k] for k in E_keys) / len(E_keys)
        tn_r = sum(S["perI_r"][m][k] for k in N_keys) / len(N_keys)
        out[m] = {"FAIL": 100.0 * sum(fails) / len(fails),
                  "H": sum(confs) / len(confs),
                  "TE": te, "TN": tn, "TE_R": te_r, "TN_R": tn_r}
    return out


def geo_ratio(cA, cB):
    import math as _m
    s = 0.0
    n = 0
    for a, b in zip(cA, cB):
        if not (a > 0 and b > 0):
            continue
        s += _m.log(a) - _m.log(b)
        n += 1
    if n == 0:
        return float("nan")
    return _m.exp(s / n)


def pooled_geo(listsA, listsB):
    import math as _m
    sa = 0.0
    na = 0
    for lst in listsA:
        for v in lst:
            if v > 0:
                sa += _m.log(v)
                na += 1
    sb = 0.0
    nb = 0
    for lst in listsB:
        for v in lst:
            if v > 0:
                sb += _m.log(v)
                nb += 1
    if na == 0 or nb == 0:
        return float("nan")
    return _m.exp(sa / na - sb / nb)


def _r2_exp_mean(diffs):
    import math as _m
    s = 0.0
    n = 0
    for v in diffs:
        if v == v and v not in (float("inf"), float("-inf")):
            s += v
            n += 1
    if n == 0:
        return float("nan")
    return _m.exp(s / n)


def _r2_mean_logs(vals):
    import math as _m
    ls = [_m.log(v) for v in vals if v and v > 0]
    if not ls:
        return float("nan")
    return sum(ls) / len(ls)


def _r2_pair_diff(repA, repB):
    common = set(repA) & set(repB)
    if not common:
        return float("nan")
    return sum(repA[r] - repB[r] for r in common) / len(common)


def contrast_points(S, A, Bm, E_worlds, N_keys, E_keys):
    fA = sum(S["perW_fail"][A][w] for w in E_worlds) / len(E_worlds)
    fB = sum(S["perW_fail"][Bm][w] for w in E_worlds) / len(E_worlds)
    hA = sum(S["perN_conf"][A][k] for k in N_keys) / len(N_keys)
    hB = sum(S["perN_conf"][Bm][k] for k in N_keys) / len(N_keys)
    teA = sum(S["perI_c"][A][k] for k in E_keys) / len(E_keys)
    teB = sum(S["perI_c"][Bm][k] for k in E_keys) / len(E_keys)
    tnA = sum(S["perI_c"][A][k] for k in N_keys) / len(N_keys)
    tnB = sum(S["perI_c"][Bm][k] for k in N_keys) / len(N_keys)
    # R2: SC item ln(sum 5 samples); comparator item mean_r ln(rep
    # tokens); settleable world mean over twins of item log cost. Two
    # comparators pair reps as blib.s_vals does.
    both_rep = A in ("U", "ET3") and Bm in ("U", "ET3")
    if both_rep:
        uns_d = [_r2_pair_diff(S["perN_rep_lc"][A].get(k, {}),
                              S["perN_rep_lc"][Bm].get(k, {}))
                 for k in N_keys]
        uns_dr = [_r2_pair_diff(S["perN_rep_lr"][A].get(k, {}),
                               S["perN_rep_lr"][Bm].get(k, {}))
                  for k in N_keys]
        set_d = [_r2_pair_diff(S["perW_rep_lc"][A].get(w, {}),
                              S["perW_rep_lc"][Bm].get(w, {}))
                 for w in E_worlds]
        set_dr = [_r2_pair_diff(S["perW_rep_lr"][A].get(w, {}),
                               S["perW_rep_lr"][Bm].get(w, {}))
                  for w in E_worlds]
    else:
        uns_d = [S["perI_lc"][A][k] - S["perI_lc"][Bm][k]
                 for k in N_keys]
        uns_dr = [S["perI_lr"][A][k] - S["perI_lr"][Bm][k]
                  for k in N_keys]
        set_d = [S["perW_lc"][A][w] - S["perW_lc"][Bm][w]
                 for w in E_worlds]
        set_dr = [S["perW_lr"][A][w] - S["perW_lr"][Bm][w]
                  for w in E_worlds]
    acc_lab, acc_px = p_acc(fA, fB, hA, hB)
    return {"DFAIL": 100.0 * (fA - fB), "DH": 100.0 * (hA - hB),
            "UNS_COST": _r2_exp_mean(uns_d),
            "SET_COST": _r2_exp_mean(set_d),
            "UNS_COST_R": _r2_exp_mean(uns_dr),
            "SET_COST_R": _r2_exp_mean(set_dr),
            "TE_RATIO": teA / teB if teB else float("nan"),
            "TN_RATIO": tnA / tnB if tnB else float("nan"),
            "P_STAR": p_star(teA, teB, tnA, tnB),
            "P_ACC": acc_lab, "P_ACC_PX": acc_px}


def bootstrap_cis(S, E_keys, N_keys, seed, B):
    rng = np.random.default_rng(seed)
    ms = ["SC3", "SC4", "SC5", "S0", "U", "ET3"]
    E_by_g = defaultdict(list)
    for w in S["E_worlds"]:
        E_by_g[S["wgen"][w]].append(w)
    N_by_g = defaultdict(list)
    for k in N_keys:
        N_by_g[S["ngen"][k]].append(k)
    Eg = sorted(E_by_g.keys())
    Ng = sorted(N_by_g.keys())
    E_lists = [E_by_g[g] for g in Eg]
    N_lists = [N_by_g[g] for g in Ng]
    acc = defaultdict(list)
    import math as _m
    for _ in range(B):
        sw = []
        for lst in E_lists:
            idx = rng.integers(0, len(lst), size=len(lst))
            sw.extend([lst[i] for i in idx])
        sn = []
        for lst in N_lists:
            idx = rng.integers(0, len(lst), size=len(lst))
            sn.extend([lst[i] for i in idx])
        for m in ms:
            fv = sum(S["perW_fail"][m][w] for w in sw) / len(sw)
            acc[(m, "FAIL")].append(100.0 * fv)
            hv = sum(S["perN_conf"][m][k] for k in sn) / len(sn)
            acc[(m, "H")].append(hv)
            te = sum(S["perW_c"][m][w] for w in sw) / len(sw)
            tn = sum(S["perI_c"][m][k] for k in sn) / len(sn)
            ter = sum(S["perW_r"][m][w] for w in sw) / len(sw)
            tnr = sum(S["perI_r"][m][k] for k in sn) / len(sn)
            acc[(m, "TE")].append(te)
            acc[(m, "TN")].append(tn)
            acc[(m, "TE_R")].append(ter)
            acc[(m, "TN_R")].append(tnr)
        pairs = [("SC4", "U"), ("SC4", "ET3"), ("SC3", "ET3"),
                 ("SC5", "ET3"), ("ET3", "U"), ("S0", "U")]
        for A, Bm in pairs:
            tag = "%s_vs_%s" % (A, Bm)
            fA = sum(S["perW_fail"][A][w] for w in sw) / len(sw)
            fB = sum(S["perW_fail"][Bm][w] for w in sw) / len(sw)
            hA = sum(S["perN_conf"][A][k] for k in sn) / len(sn)
            hB = sum(S["perN_conf"][Bm][k] for k in sn) / len(sn)
            acc[(tag, "DFAIL")].append(100.0 * (fA - fB))
            acc[(tag, "DH")].append(100.0 * (hA - hB))
            if A in ("U", "ET3") and Bm in ("U", "ET3"):
                ud = [_r2_pair_diff(S["perN_rep_lc"][A].get(k, {}),
                                   S["perN_rep_lc"][Bm].get(k, {}))
                      for k in sn]
                udr = [_r2_pair_diff(S["perN_rep_lr"][A].get(k, {}),
                                    S["perN_rep_lr"][Bm].get(k, {}))
                       for k in sn]
                wd = [_r2_pair_diff(S["perW_rep_lc"][A].get(w, {}),
                                   S["perW_rep_lc"][Bm].get(w, {}))
                      for w in sw]
                wdr = [_r2_pair_diff(S["perW_rep_lr"][A].get(w, {}),
                                    S["perW_rep_lr"][Bm].get(w, {}))
                       for w in sw]
            else:
                ud = [S["perI_lc"][A][k] - S["perI_lc"][Bm][k]
                      for k in sn]
                udr = [S["perI_lr"][A][k] - S["perI_lr"][Bm][k]
                       for k in sn]
                wd = [S["perW_lc"][A][w] - S["perW_lc"][Bm][w]
                      for w in sw]
                wdr = [S["perW_lr"][A][w] - S["perW_lr"][Bm][w]
                       for w in sw]
            acc[(tag, "UNS_COST")].append(_r2_exp_mean(ud))
            acc[(tag, "SET_COST")].append(_r2_exp_mean(wd))
            acc[(tag, "UNS_COST_R")].append(_r2_exp_mean(udr))
            acc[(tag, "SET_COST_R")].append(_r2_exp_mean(wdr))
            pxb = p_acc_px(fA, fB, hA, hB)
            acc[(tag, "P_ACC_PX")].append(
                pxb if pxb is not None else float("nan"))
            teA = sum(S["perW_c"][A][w] for w in sw) / len(sw)
            teB = sum(S["perW_c"][Bm][w] for w in sw) / len(sw)
            tnA = sum(S["perI_c"][A][k] for k in sn) / len(sn)
            tnB = sum(S["perI_c"][Bm][k] for k in sn) / len(sn)
            acc[(tag, "TE_RATIO")].append(teA / teB)
            acc[(tag, "TN_RATIO")].append(tnA / tnB)
    cis = {}
    for k, v in acc.items():
        a = np.asarray(v, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            cis[k] = (float("nan"), float("nan"))
        else:
            cis[k] = (float(np.percentile(a, 2.5)),
                      float(np.percentile(a, 97.5)))
    return cis


EXP_FAIL_U = {"anchor": 0.0, "20b": 0.7, "120b": 0.3}
EXP_FAIL_ET3 = {"anchor": 0.0, "20b": 7.5, "120b": 6.7}
EXP_UNS = {"anchor": 0.12, "20b": 0.54, "120b": 0.41}
EXP_PSTAR = {"anchor": 0.041, "20b": 0.129, "120b": 0.102}


def run_model(model, tasks_items, worlds_E, items_N, seed, B):
    rows, per_item, class_ct, capped_n = load_partA(model, tasks_items)
    uniq = len({(r["key"], r.get("rep")) for r in rows})
    samp_ct = Counter(v["n"] for v in sc_derive(per_item, tasks_items).values())
    sc = sc_derive(per_item, tasks_items)
    legs = load_legs(model)
    S = point_stats(tasks_items, worlds_E, items_N, sc, legs["grp"])
    E_keys = [k for keys in worlds_E.values() for k in keys]
    base = base_estimates(S, E_keys, items_N)
    pairs = [("SC4", "U"), ("SC4", "ET3"), ("SC3", "ET3"),
             ("SC5", "ET3"), ("ET3", "U"), ("S0", "U")]
    cont = {tag: contrast_points(S, A, Bm, S["E_worlds"], items_N, E_keys)
            for tag, (A, Bm) in
            [("%s_vs_%s" % (A, Bm), (A, Bm)) for A, Bm in pairs]}
    cis = bootstrap_cis(S, E_keys, items_N, seed, B)
    rep = {"FAIL_U": base["U"]["FAIL"], "FAIL_ET3": base["ET3"]["FAIL"],
           "UNS_COST_ET3_U": cont["ET3_vs_U"]["UNS_COST"],
           "P_STAR_ET3_U": cont["ET3_vs_U"]["P_STAR"]}
    rep["mismatch"] = {
        "FAIL_U": abs(rep["FAIL_U"] - EXP_FAIL_U[model]),
        "FAIL_ET3": abs(rep["FAIL_ET3"] - EXP_FAIL_ET3[model]),
        "UNS": abs(rep["UNS_COST_ET3_U"] - EXP_UNS[model])
        if isinstance(rep["UNS_COST_ET3_U"], float) else None,
        "PSTAR": abs(rep["P_STAR_ET3_U"] - EXP_PSTAR[model])
        if isinstance(rep["P_STAR_ET3_U"], float) else None}
    legs_cc = {"%s|%s|%s" % k: v for k, v in legs["class_ct"].items()}
    checks = {"model": model, "partA_rows": len(rows),
              "unique_key_rep": uniq,
              "samples_per_item": dict(samp_ct),
              "partA_class_counts": dict(class_ct),
              "partA_capped": capped_n,
              "legs_path": legs["path"], "legs_rows_U_ET3": legs["nrows"],
              "legs_capped": legs["capped"],
              "legs_class_counts": legs_cc,
              "table14_expected": {
                  "FAIL_U": EXP_FAIL_U[model],
                  "FAIL_ET3": EXP_FAIL_ET3[model],
                  "UNS_COST": EXP_UNS[model],
                  "P_STAR": EXP_PSTAR[model]},
              "table14_observed": {k: v for k, v in rep.items()
                                   if k != "mismatch"},
              "table14_abs_diff": rep["mismatch"],
              "stack_S0_vs_U": cont["S0_vs_U"],
              "base": base, "contrasts": cont}
    return {"base": base, "cont": cont, "cis": cis, "checks": checks,
            "S": S, "E_keys": E_keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--outdir", default=os.path.join(
        _ROOT, "analysis/reb_s8/xfam/derive_partA_B"))
    ap.add_argument("--tasks", default=TASKS)
    a = ap.parse_args()
    wanted = a.models if a.models else list(PARTA_MODELS)
    tasks_items, worlds_E, items_N = load_tasks(a.tasks)
    E_keys = [k for keys in worlds_E.values() for k in keys]
    os.makedirs(a.outdir, exist_ok=True)
    csv_path = os.path.join(a.outdir, "partA_B.csv")
    chk_path = os.path.join(a.outdir, "checks_B.json")
    rows_out = []
    spec_rel = "notes/S563_XFAM_PARTA_DERIVE_BRIEF_2026-11-12.md"
    spec_path = os.path.join(_ROOT, spec_rel)
    spec_sha = (hashlib.sha256(open(spec_path, "rb").read()).hexdigest()
                if os.path.exists(spec_path) else None)
    all_checks = {"spec": spec_rel, "spec_sha256": spec_sha,
                  "seed": a.seed, "B": a.B, "cap": CAP,
                  "grading": "qd_class(text, candidates, is_gpt, use_x3=True)",
                  "bootstrap": "world-cluster within generator, 10000",
                  "models_run": [], "models_skipped": [],
                  "per_model": {}}
    base_order = [("FAIL", 300), ("H", 150), ("TE", 600),
                  ("TN", 150), ("TE_R", 600), ("TN_R", 150)]
    cont_order = ["DFAIL", "DH", "UNS_COST", "SET_COST",
                  "UNS_COST_R", "SET_COST_R", "TE_RATIO",
                  "TN_RATIO", "P_STAR", "P_ACC"]
    cont_n = {"DFAIL": 300, "DH": 150, "UNS_COST": 150,
              "SET_COST": 300, "UNS_COST_R": 150,
              "SET_COST_R": 300, "TE_RATIO": 450,
              "TN_RATIO": 450, "P_STAR": 450, "P_ACC": 450}
    for model in wanted:
        p = OUTA % model
        if not os.path.exists(p):
            all_checks["models_skipped"].append(model)
            continue
        r = run_model(model, tasks_items, worlds_E, items_N,
                      a.seed, a.B)
        all_checks["models_run"].append(model)
        all_checks["per_model"][model] = r["checks"]
        for m, b in r["base"].items():
            for est, n in base_order:
                lo, hi = r["cis"].get((m, est), ("", ""))
                rows_out.append(
                    (model, m, est, b[est], lo, hi, n))
        for tag, c in r["cont"].items():
            for est in cont_order:
                if est in ("P_STAR", "P_ACC"):
                    lo, hi = "", ""
                    if est == "P_ACC" and c.get("P_ACC_PX") is not None:
                        _lo, _hi = r["cis"].get(
                            (tag, "P_ACC_PX"), ("", ""))
                        lo = "" if _lo != _lo else _lo
                        hi = "" if _hi != _hi else _hi
                    rows_out.append(
                        (model, tag, est, c[est], lo, hi, cont_n[est]))
                else:
                    lo, hi = r["cis"].get((tag, est), ("", ""))
                    rows_out.append(
                        (model, tag, est, c[est], lo, hi, cont_n[est]))
    with open(csv_path, "w") as f:
        f.write("model,method,estimand,est,lo,hi,n\n")
        for model, m, est, v, lo, hi, n in rows_out:
            f.write("%s,%s,%s,%s,%s,%s,%s\n" % (
                model, m, est, v, lo, hi, n))
    with open(chk_path, "w") as f:
        json.dump(all_checks, f, indent=1, default=str)
    print("wrote %s (%d rows)" % (csv_path, len(rows_out)))
    print("wrote %s" % chk_path)
    print("run=%s skipped=%s" % (all_checks["models_run"],
                                  all_checks["models_skipped"]))


if __name__ == "__main__":
    main()
