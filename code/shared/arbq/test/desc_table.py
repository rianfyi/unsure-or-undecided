"""W368 ARB-Q descriptive table (descriptive only). Frozen grader; R2 correct; R1 twin infix; T0=source file; HF1 rows."""
import argparse, json, math, os, sys, glob, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "arbq", "dev_readout"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dev_readout"))
from arbq_grade import grade
B, SEED = 10000, 3500
def is_t0_path(p): return "t0" in os.path.basename(str(p)).lower()
def parse_cell(r):
    m = r.get("meta", {}) or {}
    cell = r.get("cell") or r.get("cond") or ""
    p = cell.split(".") if cell else []
    g = m.get("generator") or (p[0] if len(p) > 0 else "?")
    s = m.get("stratum") or (p[1] if len(p) > 1 else "?")
    a = m.get("arm") or (p[2] if len(p) > 2 else "?")
    if r.get("_is_t0"): a = "T0"
    return g, s, a
def twin_of(r):
    key = r.get("key", "") or ""
    m = r.get("meta", {}) or {}
    cell = r.get("cell") or r.get("cond") or ""
    p = cell.split(".") if cell else []
    g = m.get("generator") or (p[0] if len(p) > 0 else "?")
    if g == "G1":
        ha, hb = "_Ea" in key, "_Eb" in key
        if ha ^ hb: return "1" if ha else "2"
        return None
    if g == "G2":
        t1 = ("-E1-" in key or "-E1_" in key or "_E1-" in key or "_E1_" in key or key.endswith("-E1") or key.endswith("_E1"))
        t2 = ("-E2-" in key or "-E2_" in key or "_E2-" in key or "_E2_" in key or key.endswith("-E2") or key.endswith("_E2"))
        if t1 ^ t2: return "1" if t1 else "2"
        return None
    if g == "G3":
        lo, hi = "_Elo" in key, "_Ehi" in key
        if lo ^ hi: return "1" if lo else "2"
        return None
    return None
def cost_of(r):
    try: c = int(r.get("completion_tokens", 0))
    except Exception: c = 0
    return max(1, c)
def is_correct_R2(r, cls=None):
    if cls is None: cls, _ = grade(r.get("text", ""), (r.get("meta", {}) or {}).get("candidates", {}))
    if cls not in ("a", "b"): return False
    cands = (r.get("meta", {}) or {}).get("candidates", {}) or {}
    truth = r.get("gold")
    if truth is None or truth == "NONE" or str(truth) == "": return False
    return str(cands.get(cls, "")) == str(truth)
def cls_of(r):
    return grade(r.get("text", ""), (r.get("meta", {}) or {}).get("candidates", {}))[0]
def is_cap(r):
    if r.get("finish_reason") == "length": return True
    try: ct = float(r.get("completion_tokens", 0))
    except Exception: return False
    m = r.get("meta", {}) or {}
    for k in ("max_tokens", "max-tokens", "maxTokens", "max_completion_tokens"):
        for src in (r, m):
            v = src.get(k)
            if isinstance(v, (int, float)) and v and ct >= v: return True
    return False
def load_rows(rows_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(rows_dir, "*.jsonl"))):
        t0 = is_t0_path(f)
        for line in open(f, encoding="utf-8"):
            if not line.strip(): continue
            r = json.loads(line)
            if t0: r["_is_t0"] = True
            rows.append(r)
    return rows
def pct(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0: return (float("nan"), float("nan"))
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
def overall_mean(gmeans):
    vs = [v for v in gmeans.values() if v == v and v is not None]
    try: vs = [float(v) for v in vs]
    except Exception: return float("nan")
    return float(np.mean(vs)) if vs else float("nan")
def boot_world_mean(gen_worlds):
    gens = sorted(gen_worlds)
    gmeans = {g: float(np.mean(gen_worlds[g])) if len(gen_worlds[g]) else float("nan") for g in gens}
    pt = overall_mean(gmeans)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(B):
        ms = []
        for g in gens:
            xs = gen_worlds[g]
            if not len(xs): continue
            idx = rng.integers(0, len(xs), size=len(xs))
            ms.append(float(np.mean([xs[i] for i in idx])))
        boots.append(float(np.mean(ms)) if ms else float("nan"))
    lo, hi = pct(boots)
    return pt, lo, hi, gmeans
def cell_out(pt, lo, hi, n):
    return {"point": pt, "lo95": lo, "hi95": hi, "n": n}
def build_E(rows, arms):
    eworlds = collections.defaultdict(set)
    for r in rows:
        g, s, a = parse_cell(r)
        if s == "E": eworlds[g].add(r.get("doc"))
    out, pg = {}, {}
    for arm in arms:
        by = collections.defaultdict(dict)
        for r in rows:
            g, s, a = parse_cell(r)
            if s != "E" or a != arm: continue
            tw = twin_of(r)
            if tw is None: continue
            by[(g, r.get("doc"), tw)] = r
        gw_acc, gw_fail, gw_conf, gw_no = {}, {}, {}, {}
        gw_costs, gw_log = {}, {}
        for g, ws in sorted(eworlds.items()):
            accs, fails, confs, nos, costs, logs = [], [], [], [], [], []
            present = False
            for w in sorted(ws):
                rs = [by.get((g, w, tw)) for tw in ("1", "2")]
                rs = [x for x in rs if x is not None]
                if not rs:
                    fails.append(1.0)
                    continue
                present = True
                cs = [cls_of(x) for x in rs]
                cr = [is_correct_R2(x, c) for x, c in zip(rs, cs)]
                accs.append(float(np.mean([1.0 if v else 0.0 for v in cr])))
                fails.append(0.0 if all(cr) else 1.0)
                confs.append(float(np.mean([1.0 if c == "CONFLICT" else 0.0 for c in cs])))
                nos.append(float(np.mean([1.0 if c in ("NONE", "OTHER") else 0.0 for c in cs])))
                for x in rs:
                    costs.append(float(cost_of(x))); logs.append(math.log(cost_of(x)))
            gw_acc[g] = accs; gw_fail[g] = fails; gw_conf[g] = confs; gw_no[g] = nos
            gw_costs[g] = costs; gw_log[g] = logs
        r_acc = boot_world_mean(gw_acc); r_fail = boot_world_mean(gw_fail)
        r_conf = boot_world_mean(gw_conf); r_no = boot_world_mean(gw_no)
        gmed = {g: (float(np.median(gw_costs[g])) if len(gw_costs[g]) else float("nan")) for g in gw_costs}
        pt_med = overall_mean(gmed)
        rng = np.random.default_rng(SEED); bmed = []
        for _ in range(B):
            ms = []
            for g in sorted(eworlds):
                cs = gw_costs[g]
                if not len(cs): continue
                ws = sorted(eworlds[g])
                wcost = {}
                for w in ws:
                    rs = [by.get((g, w, tw)) for tw in ("1", "2")]
                    rs = [cost_of(x) for x in rs if x is not None]
                    if rs: wcost[w] = rs
                wl = sorted(wcost)
                if not wl: continue
                idx = rng.integers(0, len(wl), size=len(wl))
                samp = [v for i in idx for v in wcost[wl[i]]]
                ms.append(float(np.median(samp)))
            bmed.append(float(np.mean(ms)) if ms else float("nan"))
        lo_med, hi_med = pct(bmed)
        gmean_log = {g: (float(np.mean(gw_log[g])) if len(gw_log[g]) else float("nan")) for g in gw_log}
        pt_log = overall_mean(gmean_log)
        rng2 = np.random.default_rng(SEED); bl = []
        for _ in range(B):
            ms = []
            for g in sorted(eworlds):
                xs = gw_log[g]
                if not len(xs): continue
                idx = rng2.integers(0, len(xs), size=len(xs))
                ms.append(float(np.mean([xs[i] for i in idx])))
            bl.append(float(np.mean(ms)) if ms else float("nan"))
        lo_l, hi_l = pct(bl)
        n_tw = sum(len(v) for v in gw_costs.values())
        out[arm] = {"twin_acc": cell_out(*r_acc[:3], n_tw), "world_failure": cell_out(*r_fail[:3], sum(len(v) for v in gw_fail.values())),
            "conflict": cell_out(*r_conf[:3], n_tw), "none_other": cell_out(*r_no[:3], n_tw),
            "median_tok": cell_out(pt_med, lo_med, hi_med, n_tw),
            "geomean_tok": cell_out(math.exp(pt_log) if pt_log == pt_log else float("nan"), math.exp(lo_l) if lo_l == lo_l else float("nan"), math.exp(hi_l) if hi_l == hi_l else float("nan"), n_tw)}
        pg[arm] = {}
        for g in sorted(eworlds):
            pg[arm][g] = {"twin_acc": float(np.mean(gw_acc[g])) if len(gw_acc[g]) else None, "world_failure": float(np.mean(gw_fail[g])) if len(gw_fail[g]) else None,
                "conflict": float(np.mean(gw_conf[g])) if len(gw_conf[g]) else None, "none_other": float(np.mean(gw_no[g])) if len(gw_no[g]) else None,
                "median_tok": gmed.get(g), "geomean_tok": (math.exp(gmean_log[g]) if gmean_log.get(g) == gmean_log.get(g) else None), "n_twins": len(gw_costs.get(g, [])), "n_worlds": len(gw_fail.get(g, []))}
    return out, pg
def build_NM(rows, stratum, arms):
    worlds = collections.defaultdict(set)
    for r in rows:
        g, s, a = parse_cell(r)
        if s == stratum: worlds[g].add(r.get("doc"))
    out, pg = {}, {}
    for arm in arms:
        by = {}
        for r in rows:
            g, s, a = parse_cell(r)
            if s == stratum and a == arm: by[(g, r.get("doc"))] = r
        uby = {}
        for r in rows:
            g, s, a = parse_cell(r)
            if s == stratum and a == "U": uby[(g, r.get("doc"))] = r
        gw_c, gw_v, gw_d = {}, {}, {}
        for g, ws in sorted(worlds.items()):
            cs, vs, ds = [], [], []
            for w in sorted(ws):
                r = by.get((g, w))
                if r is None: continue
                c = cls_of(r)
                cs.append(1.0 if c == "CONFLICT" else 0.0)
                vs.append(1.0 if c in ("a", "b") else 0.0)
                ru = uby.get((g, w))
                if ru is not None:
                    ds.append(math.log(cost_of(r)) - math.log(cost_of(ru)))
            gw_c[g] = cs; gw_v[g] = vs; gw_d[g] = ds
        rc = boot_world_mean(gw_c); rv = boot_world_mean(gw_v); rd = boot_world_mean(gw_d)
        th = rd[0]
        out[arm] = {"conflict": cell_out(*rc[:3], sum(len(v) for v in gw_c.values())),
            "value_rate": cell_out(*rv[:3], sum(len(v) for v in gw_v.values())),
            "theta_log": cell_out(*rd[:3], sum(len(v) for v in gw_d.values())),
            "cost_ratio_vs_U": cell_out(math.exp(th) if th == th else float("nan"), math.exp(rd[1]) if rd[1] == rd[1] else float("nan"), math.exp(rd[2]) if rd[2] == rd[2] else float("nan"), sum(len(v) for v in gw_d.values()))}
        pg[arm] = {g: {"conflict": float(np.mean(gw_c[g])) if len(gw_c[g]) else None, "value_rate": float(np.mean(gw_v[g])) if len(gw_v[g]) else None,
            "theta_log": float(np.mean(gw_d[g])) if len(gw_d[g]) else None, "cost_ratio_vs_U": (math.exp(float(np.mean(gw_d[g]))) if len(gw_d[g]) else None), "n": len(gw_c[g])} for g in sorted(worlds)}
    return out, pg
def build_AGREE(rows, arms):
    worlds = collections.defaultdict(set)
    for r in rows:
        g, s, a = parse_cell(r)
        if s == "AGREE": worlds[g].add(r.get("doc"))
    out, pg = {}, {}
    for arm in arms:
        by = {}
        for r in rows:
            g, s, a = parse_cell(r)
            if s == "AGREE" and a == arm: by[(g, r.get("doc"))] = r
        gw_a, gw_c, gw_l = {}, {}, {}
        for g, ws in sorted(worlds.items()):
            ac, cc, lc = [], [], []
            for w in sorted(ws):
                r = by.get((g, w))
                if r is None: continue
                c = cls_of(r)
                ac.append(1.0 if is_correct_R2(r, c) else 0.0)
                cc.append(1.0 if c == "CONFLICT" else 0.0)
                lc.append(math.log(cost_of(r)))
            gw_a[g] = ac; gw_c[g] = cc; gw_l[g] = lc
        ra = boot_world_mean(gw_a); rc = boot_world_mean(gw_c); rl = boot_world_mean(gw_l)
        out[arm] = {"acc": cell_out(*ra[:3], sum(len(v) for v in gw_a.values())), "conflict": cell_out(*rc[:3], sum(len(v) for v in gw_c.values())),
            "geomean_tok": cell_out(math.exp(rl[0]) if rl[0] == rl[0] else float("nan"), math.exp(rl[1]) if rl[1] == rl[1] else float("nan"), math.exp(rl[2]) if rl[2] == rl[2] else float("nan"), sum(len(v) for v in gw_l.values()))}
        pg[arm] = {g: {"acc": float(np.mean(gw_a[g])) if len(gw_a[g]) else None, "conflict": float(np.mean(gw_c[g])) if len(gw_c[g]) else None,
            "geomean_tok": (math.exp(float(np.mean(gw_l[g]))) if len(gw_l[g]) else None), "n": len(gw_a[g])} for g in sorted(worlds)}
    return out, pg
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load_rows(a.rows)
    filt = [r for r in rows if a.model.lower() in str(r.get("model", "")).lower()] if a.model else rows
    if a.model and not filt: filt = rows
    E_arms = ["U", "ET-1", "ET-2", "LC", "DA-1", "T0"]
    NM_arms = ["U", "ET-1", "ET-2", "LC", "DA-1", "DA-2", "P-1", "P-2"]
    AG_arms = ["U", "ET-1", "DA-1", "P-1"]
    E, pE = build_E(filt, E_arms)
    N, pN = build_NM(filt, "N", NM_arms)
    M, pM = build_NM(filt, "M", NM_arms)
    AG, pAG = build_AGREE(filt, AG_arms)
    cap, npc = {}, {}
    for r in filt:
        g, s, arm = parse_cell(r)
        k = "%s/%s/%s" % (g, s, arm)
        npc[k] = npc.get(k, 0) + 1
        if is_cap(r): cap[k] = cap.get(k, 0) + 1
    for k in sorted(npc):
        cap.setdefault(k, 0)
    out = {"label": "descriptive", "model": a.model, "rows_dir": a.rows, "n_rows_total": len(rows), "n_rows_used": len(filt),
        "method": "descriptive; per-gen mean over worlds then equal-weight mean of 3 gens; 95pct of 10000 gen-stratified world-cluster resamples seed3500; grader frozen; correct=R2 class+canonical candidate==gold; twin=R1 key infix; T0=source file; HF1 rows",
        "E": E, "N": N, "M": M, "AGREE": AG,
        "per_generator": {"E": pE, "N": pN, "M": pM, "AGREE": pAG},
        "cap_hits_per_cell": dict(sorted(cap.items())), "n_per_cell": dict(sorted(npc.items()))}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("wrote %s n=%d" % (a.out, len(filt)))
    for arm in E_arms:
        if arm in E: print("E/%s fail=%.5f conf=%.5f acc=%.5f med=%.1f" % (arm, E[arm]["world_failure"]["point"], E[arm]["conflict"]["point"], E[arm]["twin_acc"]["point"], E[arm]["median_tok"]["point"]))
if __name__ == "__main__": main()
