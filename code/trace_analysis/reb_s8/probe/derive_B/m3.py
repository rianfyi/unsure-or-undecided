#!/usr/bin/env python3
"""S561-B M3: textual length control, local CPU (binding: S561 brief)."""
import csv
import hashlib
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SPEC = os.path.join(ROOT, "notes/S561_PROBE_DERIVE_BRIEF_2026-11-12.md")
ROWF = {
    "anchor": os.path.join(ROOT, "analysis/reb_s6/xf/derive_A/rows_anchor/rows.jsonl"),
    "20b": os.path.join(ROOT, "analysis/reb_s6/xf/derive_A/rows_20b/rows.jsonl"),
    "120b": os.path.join(ROOT, "analysis/reb_s6/xf/derive_A/rows_120b/rows.jsonl"),
}
TF = os.path.join(ROOT, "analysis/reb_tr/trace_features.py")

def _load_tf(path):
    spec = importlib.util.spec_from_file_location("btf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tf = _load_tf(TF)

CELLS = ["U", "N1", "N2", "C10", "C01", "C11"]
CONTRASTS = ["C10-N1", "C01-C10", "C10-U", "C11-N2"]
ESTS = ["S_TXT", "R_TXT", "E_TXT", "NTOK"]
N_BOOT = 2000

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def article_of(r):
    m = r.get("meta") or {}
    return str(r.get("doc", m.get("cluster", m.get("pageid", "?"))))

def boot_ci(vals):
    rng = random.Random(5551)
    n = len(vals)
    boots = []
    for _ in range(N_BOOT):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return boots[50], boots[1949]

def trace_est(r, goss):
    m = r.get("meta") or {}
    rea = tf.extract_reasoning(r.get("text") or "", goss)
    ments = tf.value_mentions(rea, m.get("a1", ""), m.get("a2", ""))
    sides = [s for _, _, s in ments]
    sw = [j for j in range(1, len(sides)) if sides[j] != sides[j - 1]]
    ntok = r.get("reasoning_tokens") or 0
    s = float(len(sw))
    rtxt = (s / ntok * 1000.0) if ntok > 0 else 0.0
    cut = len(rea) * min(1.0, 1024.0 / ntok) if ntok > 0 else float(len(rea))
    e = float(sum(1 for j in sw if ments[j][0] < cut))
    return {"S_TXT": s, "R_TXT": rtxt, "E_TXT": e, "NTOK": float(ntok)}, rea == ""

def load_model(model, goss):
    per = {c: {} for c in CELLS}
    kept = 0
    excl = {}
    empty = 0
    with open(ROWF[model], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            if not (m.get("edit") == "contra" or str(r.get("cond", "")).startswith("contra.")):
                continue
            if r.get("cell") not in CELLS:
                continue
            if not (r.get("think_closed") is True and r.get("finish_reason") == "stop"):
                k = (r.get("think_closed"), r.get("finish_reason"))
                excl[k] = excl.get(k, 0) + 1
                continue
            est, is_empty = trace_est(r, goss)
            empty += 1 if is_empty else 0
            a = article_of(r)
            per[r["cell"]].setdefault(a, []).append(est)
            kept += 1
    return per, kept, excl, empty

def cell_stats(per, cell, est):
    arts = sorted((a for a, vs in per[cell].items() if vs), key=int)
    avals = [sum(v[est] for v in per[cell][a]) / len(per[cell][a]) for a in arts]
    ntr = sum(len(per[cell][a]) for a in arts)
    if not arts:
        return None
    m = sum(avals) / len(avals)
    lo, hi = boot_ci(avals)
    return m, lo, hi, ntr, len(arts), dict(zip(arts, avals))

def con_stats(per, name, est, cache):
    a, b = name.split("-")
    da, db = cache[a], cache[b]
    arts = sorted(set(da) & set(db), key=int)
    diffs = [da[x] - db[x] for x in arts]
    ntr = sum(len(per[a][x]) + len(per[b][x]) for x in arts)
    if not arts:
        return None
    m = sum(diffs) / len(diffs)
    lo, hi = boot_ci(diffs)
    return m, lo, hi, ntr, len(arts)

def run_model(model, goss):
    per, kept, excl, empty = load_model(model, goss)
    cache = {}
    rows = []
    for est in ESTS:
        for c in CELLS:
            s = cell_stats(per, c, est)
            if s is None:
                continue
            m, lo, hi, ntr, na, am = s
            cache.setdefault(c, {})[est] = am
            rows.append(("M3", "text", "-", model, c, est, "-", m, lo, hi, ntr, na))
    for est in ESTS:
        am = {c: cache[c][est] for c in CELLS if est in cache.get(c, {})}
        for name in CONTRASTS:
            a, b = name.split("-")
            if a not in am or b not in am:
                continue
            s = con_stats(per, name, est, {a: am[a], b: am[b]})
            if s is None:
                continue
            m, lo, hi, ntr, na = s
            rows.append(("M3", "text", "-", model, name, est, "-", m, lo, hi, ntr, na))
    return rows, kept, excl, empty

def main():
    out_csv = os.path.join(HERE, "probe_B.csv")
    out_js = os.path.join(HERE, "integrity_B.json")
    all_rows = []
    info = {"part": "M3", "spec_sha256": "8cfce7acfde6b2df30955b9727f7ced868dbd3183a3525ae0fa05313c8cb0cab", "models": {}}
    for model, goss in (("anchor", ""), ("20b", "gpt-oss"), ("120b", "gpt-oss")):
        rows, kept, excl, empty = run_model(model, goss)
        all_rows.extend(rows)
        info["models"][model] = {
            "rows_sha256": sha256(ROWF[model]),
            "kept": kept,
            "excluded": {str(k): v for k, v in excl.items()},
            "empty_reasoning": empty,
            "csv_rows": len(rows),
        }
        tab = {}
        for (an, la, lb, mo, ce, es, bi, e, lo, hi, nt, na) in rows:
            tab.setdefault((mo, es), {})[ce] = (e, lo, hi)
        print("== %s kept=%d excl=%s empty=%d" % (model, kept, excl, empty))
        for es in ESTS:
            line = " ".join("%s=%.3f" % (c, tab[(model, es)][c][0]) for c in CELLS)
            print("  %s %s" % (es, line))
        for name in CONTRASTS:
            line = " ".join("%s=%.3f" % (es, tab[(model, es)][name][0]) for es in ESTS)
            print("  %s %s" % (name, line))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["analysis", "layer", "label", "model", "cell", "estimand",
                    "bin", "est", "lo", "hi", "n_traces", "n_articles"])
        for r in all_rows:
            a, la, lb, mo, ce, es, bi, e, lo, hi, nt, na = r
            w.writerow([a, la, lb, mo, ce, es, bi, repr(float(e)),
                        repr(float(lo)), repr(float(hi)), nt, na])
    info["probe_rows"] = len(all_rows)
    with open(out_js, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print("wrote %s rows=%d + %s" % (out_csv, len(all_rows), out_js))

if __name__ == "__main__":
    main()
