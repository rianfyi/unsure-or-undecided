#!/usr/bin/env python3
"""W471 R2 derivation, implementation A (CPU only, local).

Reads tasks analysis/reb_r2/tasks/r2{A,B,C_olmo,C_20b}.jsonl and synced
rows analysis/reb_r2/data/<out>/rows.jsonl. Writes analysis/reb_r2/r2_A.json,
r2_B.json, r2_C.json and analysis/reb_r2/r2_all.csv.

Grading: Part A frozen leg-N chain (deriv_A/tx.py legn_class, unchanged).
Parts B/C extended legs grader (grade_r2: frozen arbq grade + UNSURE).
Runner `follows` ignored. Valid rep: completion_tokens int and
think_closed true. Capped = finish_reason length or C >= max_tokens
(126976, Olmo 61440); capped kept at cap for costs, excluded from
accuracy/abstention shares. A: TH 6/8 valid reps per article-arm (as R1);
B/C R=1, complete = row present. Costs: y = ln(mean C over valid reps).
A ratios: exp(mean paired diff), 95% t CI, df=n-1. B/C: world-cluster
bootstrap, 10000 resamples, seed 3500, generator-stratified (frozen
stats.boot_contrast/boot_share resampling: resample within each of
G1/G2/G3, mean of generator means; BCa interval for contrasts,
percentile interval for shares).
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "analysis", "arbn3", "deriv_A"))
sys.path.insert(0, HERE)
import tx
import grade_r2 as G2

A_ARMS = ("AG", "V0", "D", "ET", "BR", "BB", "BC", "BA", "BO")
B_ARMS = ("U", "ET", "DA", "BR", "BB", "BC", "BA", "BO")
C_ARMS = ("U", "ET", "EC")
A_MODELS = ("qwen", "20b", "120b")
B_MODELS = ("qwen", "20b", "120b")
C_MODELS = ("olmo", "20b")
B_AMEND_ARMS = ("BR", "BB", "BC", "BA", "BO")
XRUN_FILE = {"qwen": "legs_qwen.jsonl", "20b": "legs_20b.jsonl",
             "120b": "legs_120b.jsonl"}
MAXTOK = {"qwen": 126976, "20b": 126976, "120b": 126976, "olmo": 61440}
TH_A = 6
R_A = 8
CHECK_RE = re.compile(r"CHECK\s*:\s*(yes|no)\b", re.IGNORECASE)
FINAL_MARKER = "<|channel|>final<|message|>"


def final_check(text):
    t = (text or "").replace("**", "")
    if FINAL_MARKER in t:
        t = t.rsplit(FINAL_MARKER, 1)[1]
    elif "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    ms = list(CHECK_RE.finditer(t))
    return ms[-1].group(1).lower() if ms else None


def t_interval(xs):
    from scipy.stats import t as tdist
    n = len(xs)
    m = sum(xs) / n if n else float("nan")
    if n < 2:
        return m, m, m, n
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    q = float(tdist.ppf(0.975, n - 1))
    return m, m - q * s / math.sqrt(n), m + q * s / math.sqrt(n), n


def boot_contrast(per_g):
    """Frozen resampling: seed 3500, 10000, within-generator resample,
    mean of generator means; BCa interval. Returns theta, lo, hi, n."""
    rng = random.Random(3500)
    used = {g: v for g, v in per_g.items() if v}
    if not used:
        return None, None, None, 0
    gm = {g: sum(v) / len(v) for g, v in used.items()}
    th = sum(gm.values()) / len(gm)
    n = sum(len(v) for v in used.values())
    stars = []
    for _ in range(10000):
        ms = []
        for g in ("G1", "G2", "G3"):
            if g in used:
                v = used[g]
                ms.append(sum(v[rng.randrange(len(v))]
                              for _ in range(len(v))) / len(v))
        if ms:
            stars.append(sum(ms) / len(ms))
    stars.sort()
    qlo = stars[int(0.025 * len(stars))]
    qhi = stars[int(0.975 * len(stars)) - 1]
    return th, 2 * th - qhi, 2 * th - qlo, n


def boot_share(per_g):
    """Frozen resampling for shares; percentile interval."""
    rng = random.Random(3500)
    used = {g: v for g, v in per_g.items() if v}
    if not used:
        return None, None, None, 0
    gm = {g: sum(v) / len(v) for g, v in used.items()}
    th = sum(gm.values()) / len(gm)
    n = sum(len(v) for v in used.values())
    stars = []
    for _ in range(10000):
        ms = []
        for g in ("G1", "G2", "G3"):
            if g in used:
                v = used[g]
                ms.append(sum(v[rng.randrange(len(v))]
                              for _ in range(len(v))) / len(v))
        if ms:
            stars.append(sum(ms) / len(ms))
    stars.sort()
    return th, stars[int(0.025 * len(stars))], \
        stars[int(0.975 * len(stars)) - 1], n


def _clip01(x):
    if x is None:
        return None
    try:
        f = float(x)
    except Exception:
        return x
    if not math.isfinite(f):
        return x
    return min(1.0, max(0.0, f))


def boot_world_share(per_g):
    """World-cluster share: per_g {g: [[rep vals] per world]}.

    Seed 3500, 10000 resamples of worlds within generator (all reps
    kept); point is mean of generator means; percentile interval,
    clipped to [0, 1]. n counts world-rep values."""
    rng = random.Random(3500)
    used = {g: v for g, v in per_g.items() if v}
    if not used:
        return None, None, None, 0
    gm = {}
    for g, worlds in used.items():
        flat = [v for w in worlds for v in w]
        if flat:
            gm[g] = sum(flat) / len(flat)
    if not gm:
        return None, None, None, 0
    th = sum(gm.values()) / len(gm)
    n = sum(len(v) for w in used.values() for v in w)
    stars = []
    for _ in range(10000):
        ms = []
        for g in ("G1", "G2", "G3"):
            if g in used:
                worlds = used[g]
                nw = len(worlds)
                flat = [v for _ in range(nw)
                        for v in worlds[rng.randrange(nw)]]
                if flat:
                    ms.append(sum(flat) / len(flat))
        if ms:
            stars.append(sum(ms) / len(ms))
    stars.sort()
    lo = stars[int(0.025 * len(stars))]
    hi = stars[int(0.975 * len(stars)) - 1]
    return _clip01(th), _clip01(lo), _clip01(hi), n


def boot_world_contrast(a_g, b_g):
    """Paired world diff a-b on same resampled worlds.

    a_g/b_g {g: {w: [rep vals]}}; per-world diff is mean(a)-mean(b).
    Seed 3500, 10000 resamples of paired worlds within generator;
    BCa-style reflection interval like boot_contrast. n = worlds."""
    rng = random.Random(3500)
    pw = {}
    for g in ("G1", "G2", "G3"):
        a, b = a_g.get(g) or {}, b_g.get(g) or {}
        dd = []
        for w, av in a.items():
            bv = b.get(w)
            if bv and av:
                dd.append(sum(av) / len(av) - sum(bv) / len(bv))
        if dd:
            pw[g] = dd
    if not pw:
        return None, None, None, 0
    gm = {g: sum(v) / len(v) for g, v in pw.items()}
    th = sum(gm.values()) / len(gm)
    n = sum(len(v) for v in pw.values())
    stars = []
    for _ in range(10000):
        ms = []
        for g in ("G1", "G2", "G3"):
            if g in pw:
                v = pw[g]
                nv = len(v)
                ms.append(sum(v[rng.randrange(nv)]
                              for _ in range(nv)) / nv)
        if ms:
            stars.append(sum(ms) / len(ms))
    stars.sort()
    qlo = stars[int(0.025 * len(stars))]
    qhi = stars[int(0.975 * len(stars)) - 1]
    return th, 2 * th - qhi, 2 * th - qlo, n


def load_tasks(p):
    out = {}
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["key"]] = r
    return out


def load_rows(p):
    out = {}
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.setdefault((r["key"], r["rep"]), r)
    return out


def valid_row(r, maxtok):
    try:
        c = int(r.get("completion_tokens"))
    except Exception:
        return None
    cap = (r.get("finish_reason") == "length") or (c >= maxtok)
    if r.get("think_closed") is not True:
        return None
    return c, cap


def costs(r):
    try:
        c = int(r.get("completion_tokens"))
    except Exception:
        return None, None
    c = max(1, c)
    try:
        rt = int(r.get("reasoning_tokens"))
    except Exception:
        rt = None
    nosplit = (r.get("think_closed") is False) or \
        ("reasoning_tokens" not in r)
    rr = c if nosplit else (max(1, rt) if rt is not None else None)
    return c, rr


def derive_A(tasks, rows, is_gpt, H, model, maxtok):
    per = {}
    for (k, rep), r in rows.items():
        t = tasks.get(k)
        if t is None:
            raise AssertionError("unknown key " + str(k))
        m = t["meta"]
        cls, _, _ = tx.legn_class(r.get("text"), m["a1"], m["a2"],
                                  is_gpt, H)
        v = valid_row(r, maxtok)
        if v is None:
            continue
        c, cap = v
        _, rr = costs(r)
        per.setdefault((t["doc"], m["arm"]), []).append(
            {"C": c, "R": rr, "cap": cap})
    arts = sorted(set(a for (a, _) in per))
    out = {"articles": arts, "ratios": {},
           "n_rows": len(rows), "n_exp": len(tasks) * R_A}
    Y = {}
    for a in arts:
        for arm in A_ARMS:
            rs = per.get((a, arm), [])
            Y[(a, arm)] = {}
            for metric in ("C", "R"):
                vs = [x[metric] for x in rs
                      if x[metric] is not None and x[metric] > 0]
                Y[(a, arm)][metric] = math.log(sum(vs) / len(vs)) \
                    if len(vs) >= TH_A else None
            Y[(a, arm)]["n_valid"] = len(rs)
    for arm in A_ARMS:
        if arm in ("V0", "AG"):
            continue
        for ref in ("V0", "AG"):
            for metric in ("C", "R"):
                ds = [Y[(a, arm)][metric] - Y[(a, ref)][metric]
                      for a in arts
                      if Y[(a, arm)][metric] is not None and
                      Y[(a, ref)][metric] is not None]
                m, lo, hi, n = t_interval(ds)
                out["ratios"]["%s_over_%s_%s" % (arm, ref, metric)] = {
                    "ratio": math.exp(m) if math.isfinite(m) else None,
                    "lo": math.exp(lo) if math.isfinite(lo) else None,
                    "hi": math.exp(hi) if math.isfinite(hi) else None,
                    "n": n}
    return out


def norm_of(s, numeric):
    return G2.norm_num(s) if numeric else G2.norm_name(s)


def is_numeric_cand(s):
    import re as _re
    return _re.fullmatch(r"-?\d+(\.\d+)?", str(s).strip()) is not None


def correct_E(cls, cands, gold, capped):
    if capped or cls not in ("a", "b"):
        return False
    num = is_numeric_cand(cands["a"]) or is_numeric_cand(cands["b"])
    ta = norm_of(str(cands["a"]), num) == norm_of(str(gold), num)
    tb = norm_of(str(cands["b"]), num) == norm_of(str(gold), num)
    if ta and tb:
        return True
    return (cls == "a") == ta and (cls == "b") == tb


def load_clean():
    import importlib.util as _u

    def _ld(name, path):
        s = _u.spec_from_file_location(name, path)
        m = _u.module_from_spec(s)
        s.loader.exec_module(m)
        return m

    h1 = _ld("r2_h1", os.path.join(
        REPO, "analysis", "arbq", "test", "clean_hf1.py"))
    h2 = _ld("r2_h2", os.path.join(
        REPO, "analysis", "arbq", "test", "clean_hf2.py"))
    return h1, h2


def grade_BC(tasks, rows, is_gpt, maxtok, H12):
    """Per (gen, stratum, world, twin-or-None, arm, rep) records.
    Frozen stored-text cleaning: HF1, plus HF2 for gpt-oss."""
    h1, h2 = H12
    per = {}
    n_invalid = 0
    for (k, rep), r in rows.items():
        t = tasks.get(k)
        if t is None:
            raise AssertionError("unknown key " + str(k))
        m = t["meta"]
        txt = h1.clean_text(r.get("text") or "")
        if is_gpt:
            txt = h2.clean_hf2_text(txt)
        cls, _ = G2.grade_r2(txt, m["candidates"])
        v = valid_row(r, maxtok)
        if v is None:
            n_invalid += 1
            continue
        c, cap = v
        _, rr = costs(r)
        chk = final_check(r.get("text") or "")
        per[(m["generator"], m["stratum"], str(t["doc"]),
             m.get("twin"), m["arm"], rep)] = {
            "C": c, "R": rr, "cls": cls, "cap": cap,
            "check": chk,
            "cands": m["candidates"], "gold": t["gold"]}
    return per, n_invalid


def norm_twin(tw):
    if tw is None:
        return None
    try:
        return int(str(tw))
    except Exception:
        return tw


def grade_xrun(rows, is_gpt, maxtok, H12):
    """Per-record dict like grade_BC but tasks come from row meta/doc.

    Cross-run transfer-test rows (different keys/seeds/reps); twin
    normalized to int to match R2 task twins. Returns (per, n_invalid).
    """
    h1, h2 = H12
    per, n_invalid = {}, 0
    for (k, rep), r in rows.items():
        m = r.get("meta") or {}
        if "candidates" not in m or "arm" not in m:
            n_invalid += 1
            continue
        t = {"doc": r.get("doc"), "gold": r.get("gold"), "meta": m}
        txt = h1.clean_text(r.get("text") or "")
        if is_gpt:
            txt = h2.clean_hf2_text(txt)
        cls, _ = G2.grade_r2(txt, m["candidates"])
        v = valid_row(r, maxtok)
        if v is None:
            n_invalid += 1
            continue
        c, cap = v
        _, rr = costs(r)
        chk = final_check(r.get("text") or "")
        tw = norm_twin(m.get("twin"))
        if m.get("stratum") == "N":
            tw = None
        per[(m.get("generator"), m.get("stratum"), str(t["doc"]),
             tw, m["arm"], rep)] = {
            "C": c, "R": rr, "cls": cls, "cap": cap,
            "check": chk,
            "cands": m["candidates"], "gold": t["gold"]}
    return per, n_invalid


def xrun_world_fails(xper, arm, strat="E"):
    """Unified settleable failure: within ONE rep a world fails if
    either twin is not correct. Returns {g: {w: [0/1 per rep]}}."""
    out = {}
    reps = sorted(set(rep for (g, s, w, tw, a, rep) in xper
                      if s == strat and a == arm))
    worlds = sorted(set((g, w) for (g, s, w, tw, a, rep) in xper
                        if s == strat and a == arm))
    for (g, w) in worlds:
        for rep in reps:
            if strat == "E":
                xs = [xper.get((g, "E", w, tw, arm, rep))
                      for tw in (1, 2)]
            else:
                xs = [xper.get((g, "N", w, None, arm, rep))]
            if any(x is None for x in xs):
                continue
            ok = [correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                  for x in xs]
            out.setdefault(g, {}).setdefault(w, []).append(
                0.0 if all(ok) else 1.0)
    return out


def xrun_ref(xper, arms):
    """Cross-run fail-rate shares (E worlds, unified one-rep def)."""
    out = {}
    for arm in arms:
        wg = xrun_world_fails(xper, arm, "E")
        th, lo, hi, n = boot_world_share(
            {g: list(v.values()) for g, v in wg.items()})
        out[arm] = {"fail_rate_E": th, "lo": lo, "hi": hi, "n": n,
                    "label": "cross-run"}
    return out


def base_E_vals(per, worlds, reps, arm, metric):
    """Baseline E: {g:{w:[fail per rep]}}, {g:{w:[meanlog per rep]}}."""
    fw, cw = {}, {}
    for (g, w) in worlds:
        for rep in reps:
            fx = [per.get((g, "E", w, tw, arm, rep)) for tw in (1, 2)]
            if any(x is None for x in fx):
                continue
            cx = [correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                  for x in fx]
            fw.setdefault(g, {}).setdefault(w, []).append(
                0.0 if all(cx) else 1.0)
            lx = [math.log(x[metric]) for x in fx
                  if x[metric] and x[metric] > 0]
            if lx:
                cw.setdefault(g, {}).setdefault(w, []).append(
                    sum(lx) / len(lx))
    return fw, cw


def xrun_E_vals(xper, arm, metric):
    """Cross-run E: {g:{w:[fail per rep]}}, {g:{w:[meanlog per rep]}}."""
    fw, cw = {}, {}
    reps = sorted(set(rep for (g, s, w, tw, a, rep) in xper
                      if s == "E" and a == arm))
    worlds = sorted(set((g, w) for (g, s, w, tw, a, rep) in xper
                        if s == "E" and a == arm))
    for (g, w) in worlds:
        for rep in reps:
            xs = [xper.get((g, "E", w, tw, arm, rep)) for tw in (1, 2)]
            if any(x is None for x in xs):
                continue
            ok = [correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                  for x in xs]
            fw.setdefault(g, {}).setdefault(w, []).append(
                0.0 if all(ok) else 1.0)
            lx = [math.log(x[metric]) for x in xs
                  if x[metric] and x[metric] > 0]
            if lx:
                cw.setdefault(g, {}).setdefault(w, []).append(
                    sum(lx) / len(lx))
    return fw, cw


def base_N_vals(per, worlds, reps, arm, metric):
    """Baseline N: {g:{w:[log per rep]}}, {g:[[abst per rep]]}."""
    lw, aw = {}, {}
    for (g, w) in worlds:
        for rep in reps:
            x = per.get((g, "N", w, None, arm, rep))
            if x is None:
                continue
            if x[metric] and x[metric] > 0:
                lw.setdefault(g, {}).setdefault(w, []).append(
                    math.log(x[metric]))
            if not x["cap"]:
                aw.setdefault(g, {}).setdefault(w, []).append(
                    1.0 if x["cls"] in ("CONFLICT", "UNSURE") else 0.0)
    return lw, {g: list(v.values()) for g, v in aw.items()}


def xrun_N_vals(xper, arm, metric):
    """Cross-run N: {g:{w:[log per rep]}}, {g:[[abst per rep]]}."""
    lw, aw = {}, {}
    reps = sorted(set(rep for (g, s, w, tw, a, rep) in xper
                      if s == "N" and a == arm))
    worlds = sorted(set((g, w) for (g, s, w, tw, a, rep) in xper
                        if s == "N" and a == arm))
    for (g, w) in worlds:
        for rep in reps:
            x = xper.get((g, "N", w, None, arm, rep))
            if x is None:
                continue
            if x[metric] and x[metric] > 0:
                lw.setdefault(g, {}).setdefault(w, []).append(
                    math.log(x[metric]))
            if not x["cap"]:
                aw.setdefault(g, {}).setdefault(w, []).append(
                    1.0 if x["cls"] in ("CONFLICT", "UNSURE") else 0.0)
    return lw, {g: list(v.values()) for g, v in aw.items()}


def as_lists(wg):
    return {g: list(v.values()) for g, v in wg.items()}


def derive_BC(tasks, rows, is_gpt, model, maxtok, arms, reps,
              with_check, H12, xper=None):
    per, n_invalid = grade_BC(tasks, rows, is_gpt, maxtok, H12)
    reps = reps or sorted(set(rep for (_, _, _, _, _, rep) in per))
    gens = ("G1", "G2", "G3")
    out = {"n_rows": len(rows), "n_invalid": n_invalid,
           "fail_rate": {}, "fail_diff_pts": {},
           "settle_cost": {}, "unsettle_cost": {},
           "abst_share": {}, "check": {}, "n": {}}
    xr_used = [False]
    has_U = any(k[4] == "U" for k in per)
    ew = sorted(set((g, w) for (g, s, w, _, _, _) in per
                    if s == "E"))
    nw = sorted(set((g, w) for (g, s, w, _, _, _) in per
                    if s == "N"))
    out["n"] = {"E_worlds": len(ew), "N_worlds": len(nw)}
    for metric in ("C", "R"):
        fr, fd, sc, uc = {}, {}, {}, {}
        for arm in arms:
            fw, cw = base_E_vals(per, ew, reps, arm, metric)
            lw, _ = base_N_vals(per, nw, reps, arm, metric)
            if has_U:
                uw, ucw = base_E_vals(per, ew, reps, "U", metric)
                ulw, _ = base_N_vals(per, nw, reps, "U", metric)
            else:
                uw, ucw = xrun_E_vals(xper, "U", metric)
                ulw, _ = xrun_N_vals(xper, "U", metric)
                xr_used[0] = True
            th, lo, hi, n = boot_world_share(as_lists(fw))
            fr[arm] = {"est": th, "lo": lo, "hi": hi, "n": n}
            th, lo, hi, n = boot_world_contrast(fw, uw)
            fd[arm] = {"est": th * 100 if th is not None else None,
                       "lo": lo * 100 if lo is not None else None,
                       "hi": hi * 100 if hi is not None else None,
                       "n": n}
            th, lo, hi, n = boot_world_contrast(cw, ucw)
            sc[arm] = {"ratio": math.exp(th) if th is not None
                       else None,
                       "lo": math.exp(lo) if lo is not None else None,
                       "hi": math.exp(hi) if hi is not None else None,
                       "n": n}
            th, lo, hi, n = boot_world_contrast(lw, ulw)
            uc[arm] = {"ratio": math.exp(th) if th is not None
                       else None,
                       "lo": math.exp(lo) if lo is not None else None,
                       "hi": math.exp(hi) if hi is not None else None,
                       "n": n}
        out["fail_rate"][metric] = fr
        out["fail_diff_pts"][metric] = fd
        out["settle_cost"][metric] = sc
        out["unsettle_cost"][metric] = uc
    for arm in arms:
        _, aw = base_N_vals(per, nw, reps, arm, "C")
        th, lo, hi, n = boot_world_share(aw)
        out["abst_share"][arm] = {"est": th, "lo": lo,
                                  "hi": hi, "n": n}
    if with_check:
        for arm in arms:
            ppg = {g: [] for g in gens}
            for (kk, x) in per.items():
                if kk[4] != arm or x["cap"]:
                    continue
                ppg[kk[0]].append(1.0 if x["check"] else 0.0)
            th, lo, hi, n = boot_share(ppg)
            acc = {g: [] for g in gens}
            eyes = {g: [] for g in gens}
            eno = {g: [] for g in gens}
            for (kk, x) in per.items():
                if kk[4] != arm or x["cap"] or not x["check"]:
                    continue
                s = kk[1]
                ok = (s == "E") == (x["check"] == "yes")
                acc[kk[0]].append(1.0 if ok else 0.0)
                if s == "E":
                    eyes[kk[0]].append(1.0 if x["check"] == "yes"
                                       else 0.0)
                else:
                    eno[kk[0]].append(1.0 if x["check"] == "no"
                                      else 0.0)
            a, alo, ahi, an = boot_share(acc)
            ye, _, _, _ = boot_share(eyes)
            no, _, _, _ = boot_share(eno)
            out["check"][arm] = {
                "present": {"est": th, "lo": lo, "hi": hi, "n": n},
                "accuracy": {"est": a, "lo": alo, "hi": ahi, "n": an},
                "p_yes_given_E": ye, "p_no_given_N": no}
    if xper is not None:
        out["cross_run"] = {"U_baseline": xr_used[0],
                            "label": "cross-run"}
    return out


def cross_et_stats(xper, xref="U", xarm="ET-3"):
    """Stopping-rule row from cross-run data: ET vs U, unified def.

    Returns dicts for fail_rate/fail_diff_pts/settle_cost/
    unsettle_cost (per C/R) plus abst_share, all world-bootstrapped."""
    st = {"fail_rate": {}, "fail_diff_pts": {}, "settle_cost": {},
          "unsettle_cost": {}, "abst_share": {}}
    for metric in ("C", "R"):
        fw, cw = xrun_E_vals(xper, xarm, metric)
        uw, ucw = xrun_E_vals(xper, xref, metric)
        lw, _ = xrun_N_vals(xper, xarm, metric)
        ulw, _ = xrun_N_vals(xper, xref, metric)
        th, lo, hi, n = boot_world_share(as_lists(fw))
        st["fail_rate"][metric] = {"est": th, "lo": lo, "hi": hi,
                                   "n": n}
        th, lo, hi, n = boot_world_contrast(fw, uw)
        st["fail_diff_pts"][metric] = {
            "est": th * 100 if th is not None else None,
            "lo": lo * 100 if lo is not None else None,
            "hi": hi * 100 if hi is not None else None, "n": n}
        th, lo, hi, n = boot_world_contrast(cw, ucw)
        st["settle_cost"][metric] = {
            "ratio": math.exp(th) if th is not None else None,
            "lo": math.exp(lo) if lo is not None else None,
            "hi": math.exp(hi) if hi is not None else None, "n": n}
        th, lo, hi, n = boot_world_contrast(lw, ulw)
        st["unsettle_cost"][metric] = {
            "ratio": math.exp(th) if th is not None else None,
            "lo": math.exp(lo) if lo is not None else None,
            "hi": math.exp(hi) if hi is not None else None, "n": n}
    _, aw = xrun_N_vals(xper, xarm, "C")
    th, lo, hi, n = boot_world_share(aw)
    st["abst_share"] = {"est": th, "lo": lo, "hi": hi, "n": n}
    return st


def flat_row(model, part, estimand, metric, e):
    if "ratio" in e:
        return (model, part, estimand, metric, e["ratio"], e["lo"],
                e["hi"], e["n"])
    return (model, part, estimand, metric, e.get("est"), e.get("lo"),
            e.get("hi"), e.get("n", e.get("n_articles")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", default=os.path.join(HERE, "tasks"))
    ap.add_argument("--rows-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--xrun-dir", default=os.path.join(HERE, "xrun"))
    args = ap.parse_args()
    tx.assert_imports(REPO)
    H = tx.load_helpers()
    H12 = load_clean()
    flat = []
    outA = {}
    for model in A_MODELS:
        is_gpt = model in ("20b", "120b")
        rp = os.path.join(args.rows_dir, "out_%s_A" % model,
                          "rows.jsonl")
        tp = os.path.join(args.tasks_dir, "r2A.jsonl")
        if not os.path.exists(rp):
            outA[model] = {"missing": rp}
            continue
        d = derive_A(load_tasks(tp), load_rows(rp), is_gpt, H, model,
                     MAXTOK[model])
        outA[model] = d
        for code, e in d["ratios"].items():
            flat.append(flat_row(model, "A", code,
                                 code.rsplit("_", 1)[1], e))
    outB = {}
    for model in B_MODELS:
        is_gpt = model in ("20b", "120b")
        rp = os.path.join(args.rows_dir, "out_%s_B" % model,
                          "rows.jsonl")
        tp_am = os.path.join(args.tasks_dir, "r2B_amend1.jsonl")
        amend = os.path.exists(tp_am)
        tp = tp_am if amend else os.path.join(args.tasks_dir, "r2B.jsonl")
        arms = B_AMEND_ARMS if amend else B_ARMS
        if not os.path.exists(rp):
            outB[model] = {"missing": rp}
            continue
        tasks = load_tasks(tp)
        rows = load_rows(rp)
        xper = None
        if amend:
            xp = os.path.join(args.xrun_dir, XRUN_FILE[model])
            if os.path.exists(xp):
                xper, nx = grade_xrun(load_rows(xp), is_gpt,
                                     MAXTOK[model], H12)
        d = derive_BC(tasks, rows, is_gpt, model,
                       MAXTOK[model], arms, None, False, H12, xper)
        n_exp = len(tasks)
        if len(rows) < n_exp:
            cnt = {}
            for (k, _), r in rows.items():
                t = tasks.get(k)
                if t is None:
                    continue
                cnt.setdefault(t["meta"]["arm"], {}).setdefault(
                    r.get("cell"), 0)
                cnt[t["meta"]["arm"]][r.get("cell")] += 1
            d["partial"] = {"label": "PARTIAL", "n_rows": len(rows),
                            "n_expected": n_exp, "n_per_arm_cell": cnt}
        if xper is not None:
            xa = sorted(set(a for (_, _, _, _, a, _) in xper))
            d["cross_run_ref"] = xrun_ref(xper, xa)
            d["dropped_arms"] = ["U", "ET", "DA"]
            if "U" in xa and "ET-3" in xa:
                st = cross_et_stats(xper)
                for _m in ("C", "R"):
                    d["fail_rate"][_m]["ET"] = st["fail_rate"][_m]
                    d["fail_diff_pts"][_m]["ET"] = \
                        st["fail_diff_pts"][_m]
                    d["settle_cost"][_m]["ET"] = \
                        st["settle_cost"][_m]
                    d["unsettle_cost"][_m]["ET"] = \
                        st["unsettle_cost"][_m]
                d["abst_share"]["ET"] = st["abst_share"]
                d["cross_run_ET"] = {"arm": "ET-3",
                                     "label": "cross-run-ET"}
        outB[model] = d
        for fam, key in (("fail_rate", "rate"), ("fail_diff_pts", "pp"),
                         ("settle_cost", "ratio"),
                         ("unsettle_cost", "ratio")):
            for metric, dd in d[fam].items():
                for arm, e in dd.items():
                    flat.append((model, "B",
                                 "%s_%s" % (fam, arm), metric,
                                 e.get("est", e.get("ratio")),
                                 e.get("lo"), e.get("hi"), e.get("n")))
        for arm, e in d["abst_share"].items():
            flat.append(flat_row(model, "B", "abst_share_%s" % arm,
                                 "ans", e))
    outC = {}
    for model in C_MODELS:
        is_gpt = model == "20b"
        tp_ec = os.path.join(args.tasks_dir, "r2C_20b_EC.jsonl")
        ec = model == "20b" and os.path.exists(tp_ec)
        tp = tp_ec if ec else os.path.join(args.tasks_dir,
                                           "r2C_%s.jsonl" % model)
        arms = ("EC",) if ec else C_ARMS
        rp = os.path.join(args.rows_dir, "out_%s_C" % model,
                          "rows.jsonl")
        if not os.path.exists(rp):
            outC[model] = {"missing": rp}
            continue
        xper = None
        if ec:
            xp = os.path.join(args.xrun_dir, XRUN_FILE[model])
            if os.path.exists(xp):
                xper, nx = grade_xrun(load_rows(xp), is_gpt,
                                     MAXTOK[model], H12)
        d = derive_BC(load_tasks(tp), load_rows(rp), is_gpt, model,
                       MAXTOK[model], arms, None, True, H12, xper)
        if xper is not None:
            d["cross_run_ref"] = xrun_ref(xper, ["U", "ET-3"])
            st = cross_et_stats(xper)
            for _m in ("C", "R"):
                d["fail_rate"][_m]["ET"] = st["fail_rate"][_m]
                d["fail_diff_pts"][_m]["ET"] = st["fail_diff_pts"][_m]
                d["settle_cost"][_m]["ET"] = st["settle_cost"][_m]
                d["unsettle_cost"][_m]["ET"] = st["unsettle_cost"][_m]
            d["abst_share"]["ET"] = st["abst_share"]
            d["cross_run_ET"] = {"arm": "ET-3",
                                 "label": "cross-run-ET"}
        outC[model] = d
        for fam in ("fail_rate", "fail_diff_pts", "settle_cost",
                    "unsettle_cost"):
            for metric, dd in d[fam].items():
                for arm, e in dd.items():
                    flat.append((model, "C",
                                 "%s_%s" % (fam, arm), metric,
                                 e.get("est", e.get("ratio")),
                                 e.get("lo"), e.get("hi"), e.get("n")))
        for arm, e in d["abst_share"].items():
            flat.append(flat_row(model, "C", "abst_share_%s" % arm,
                                 "ans", e))
        for arm, e in d["check"].items():
            for sub in ("present", "accuracy"):
                flat.append(flat_row(model, "C",
                                     "check_%s_%s" % (arm, sub),
                                     "ans", e[sub]))
    for name, obj in (("r2_A.json", outA), ("r2_B.json", outB),
                      ("r2_C.json", outC)):
        with open(os.path.join(args.out_dir, name), "w") as fh:
            json.dump(obj, fh, indent=1, sort_keys=True)
            fh.write("\n")
    with open(os.path.join(args.out_dir, "r2_all.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "part", "estimand", "metric", "est",
                    "lo", "hi", "n"])
        w.writerows(flat)
    print("wrote r2_A/B/C.json + r2_all.csv (%d estimates)" % len(flat))


if __name__ == "__main__":
    main()
