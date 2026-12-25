#!/usr/bin/env python3
"""M3 textual length-normalised switching, implementation A (extracted)."""
import argparse, csv, json, math, os, random, sys
from analysis.reb_tr.trace_features import extract_reasoning, value_mentions, featurize
CELLS = ["U", "N1", "N2", "C10", "C01", "C11"]
CONTRASTS_M3 = ["C10-N1", "C01-C10", "C10-U", "C11-N2"]
N_BOOT = 2000
BOOT_SEED = 5551
def article_mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


def boot_ci(article_vals):
    """Mean over articles with article bootstrap CI (pinned RNG per call).

    article_vals: list of floats (one per contributing article, sorted).
    Returns (est, lo, hi). Fresh Random(5551) each call per spec.
    """
    n = len(article_vals)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(BOOT_SEED)
    est = sum(article_vals) / n
    boots = []
    for _ in range(N_BOOT):
        s = 0.0
        for _ in range(n):
            s += article_vals[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return (est, boots[50], boots[1949])


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return repr(float(x))


def m3_model_arg(model):
    return "gpt-oss" if model in ("20b", "120b") else ""


def m3_per_trace(reasoning, a1, a2, reasoning_tokens):
    ments = value_mentions(reasoning or "", a1 or "", a2 or "")
    seq = [s for _, _, s in ments]
    sw = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    rtok = reasoning_tokens or 0
    r = sw / rtok * 1000.0 if rtok else 0.0
    if rtok and reasoning:
        cut = len(reasoning) * min(1.0, 1024.0 / rtok)
    else:
        cut = 0.0
    e = 0
    for j in range(1, len(ments)):
        if seq[j] != seq[j - 1] and ments[j][0] < cut:
            e += 1
    return sw, r, e


def run_m3(repo, out_csv, out_json):
    models = ["anchor", "20b", "120b"]
    est_names = ["S_TXT", "R_TXT", "E_TXT", "reasoning_tokens"]
    # per model -> cell -> article -> list of (S,R,E,TOK)
    data = {}
    excl = {}
    for model in models:
        p = os.path.join(repo, "analysis", "reb_s6", "xf", "derive_A",
                         "rows_%s" % model, "rows.jsonl")
        per = {c: {} for c in CELLS}
        n_excl_closed = 0
        n_excl_fin = 0
        n_tot = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                meta = r.get("meta") or {}
                if meta.get("edit") != "contra":
                    continue
                cell = r.get("cell")
                if cell not in CELLS:
                    continue
                n_tot += 1
                if not r.get("think_closed"):
                    n_excl_closed += 1
                    continue
                if r.get("finish_reason") != "stop":
                    n_excl_fin += 1
                    continue
                art = str(r.get("doc"))
                rea = extract_reasoning(r.get("text") or "",
                                        m3_model_arg(model))
                sw, rv, ev = m3_per_trace(rea, meta.get("a1", ""),
                                          meta.get("a2", ""),
                                          r.get("reasoning_tokens") or 0)
                tok = float(r.get("reasoning_tokens") or 0)
                per[cell].setdefault(art, []).append((sw, rv, ev, tok))
        data[model] = per
        excl[model] = {"contra_total": n_tot, "excl_think_open": n_excl_closed,
                       "excl_finish": n_excl_fin}
    rows = []
    for model in models:
        per = data[model]
        for cell in CELLS:
            arts = sorted(per[cell].keys(), key=lambda a: int(a))
            n_tr = sum(len(per[cell][a]) for a in arts)
            for ei, en in enumerate(est_names):
                avec = [sum(v[ei] for v in per[cell][a]) / len(per[cell][a])
                        for a in arts]
                est, lo, hi = boot_ci(avec)
                rows.append(["M3", "text", "-", model, cell, en, "-",
                             fmt(est), fmt(lo), fmt(hi), n_tr, len(arts)])
        for con in CONTRASTS_M3:
            a, b = con.split("-")
            arts = sorted(set(per[a].keys()) & set(per[b].keys()),
                          key=lambda x: int(x))
            n_tr = (sum(len(per[a][x]) for x in arts),
                    sum(len(per[b][x]) for x in arts))
            for ei, en in enumerate(est_names):
                avec = []
                for x in arts:
                    ma = sum(v[ei] for v in per[a][x]) / len(per[a][x])
                    mb = sum(v[ei] for v in per[b][x]) / len(per[b][x])
                    avec.append(ma - mb)
                est, lo, hi = boot_ci(avec)
                rows.append(["M3", "text", "-", model, con, en, "-",
                             fmt(est), fmt(lo), fmt(hi),
                             "%d+%d" % n_tr, len(arts)])
    return rows, excl


HEADER = ["analysis", "layer", "label", "model", "cell", "estimand",
          "bin", "est", "lo", "hi", "n_traces", "n_articles"]

def write_probe_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--out-dir", required=True)
    a=p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows, exclusions=run_m3(a.repo, None, None)
    write_probe_csv(os.path.join(a.out_dir,"probe_A_m3.csv"),rows)
    with open(os.path.join(a.out_dir,"integrity_A_m3.json"),"w") as f: json.dump(exclusions,f,indent=2)
if __name__=="__main__": main()
