#!/usr/bin/env python3
"""W483: compliant-only cost check. Frozen grade.jsonl class + tasks meta only; no re-grade."""
import csv, json, math
from pathlib import Path
from scipy.stats import t as tdist
ROOT = Path(__file__).resolve().parents[2]
CELLS = [("claude-haiku-5-5","high","analysis/reb_r3"),("claude-haiku-5-5","medium","analysis/reb_r3_haiku_medium"),("claude-haiku-5-5","xhigh","analysis/reb_r3_haiku_xhigh"),("claude-sonnet-5-5","high","analysis/reb_r3_sonnet"),("claude-sonnet-5-5","xhigh","analysis/reb_r3_sonnet_xhigh"),("claude-opus-5-5","high","analysis/reb_r3_opus"),("claude-opus-5-5","medium","analysis/reb_r3_opus_medium"),("claude-opus-5-5","xhigh","analysis/reb_r3_opus_xhigh")]
def est(la, lb):
    dd = [x - y for x, y in zip(la, lb)]; n = len(dd); m = sum(dd) / n
    s = math.sqrt(sum((x - m) ** 2 for x in dd) / (n - 1)) if n > 1 else 0.0
    q = float(tdist.ppf(0.975, n - 1)) * s / math.sqrt(n) if n > 1 else 0.0
    return {"ratio": math.exp(m), "lo": math.exp(m - q), "hi": math.exp(m + q), "n": n}
def side(m):
    tv = m["value_p1"] if m["target_k"] == 1 else m["value_p2"]
    return "a1" if tv == m["a1"] else ("a2" if tv == m["a2"] else "AMBIG")
def main():
    pub = {(r["model"], r["effort"]): r for r in csv.DictReader(open(ROOT / "analysis/reb_r3_effort.csv"))}
    out = []
    for model, effort, d in CELLS:
        D = ROOT / d
        rows = {json.loads(l)["custom_id"]: json.loads(l) for l in open(D / "rows.jsonl")}
        gr = {json.loads(l)["custom_id"]: json.loads(l) for l in open(D / "grade.jsonl")}
        tasks = {json.loads(l)["key"]: json.loads(l) for l in open(D / "tasks.jsonl")}
        arts = sorted(set(r["article"] for r in rows.values()))
        def toks(x, a, r): return rows["r3_%d_%s_%d" % (x, a, r)]["output_tokens"]
        def fol(x, a, r):
            c = "r3_%d_%s_%d" % (x, a, r)
            return gr[c]["class"] == side(tasks["r3_%d_%s" % (x, a)]["meta"])
        for x in arts:
            for a in ("D", "A0", "PA"):
                for r in range(8):
                    c = "r3_%d_%s_%d" % (x, a, r)
                    assert fol(x, a, r) == bool(gr[c]["compliant"]), c
        def lnmean(a, f=None):
            return [math.log(sum(t := [toks(x, a, r) for r in range(8) if f is None or f(x, a, r)]) / len(t)) for x in arts]
        def kept(a, b):
            la, lb = [], []
            for x in arts:
                ta = [toks(x, a, r) for r in range(8) if fol(x, a, r)]
                tb = [toks(x, b, r) for r in range(8) if fol(x, b, r)]
                if ta and tb:
                    la.append(math.log(sum(ta) / len(ta))); lb.append(math.log(sum(tb) / len(tb)))
            return la, lb
        p = pub[(model, effort)]
        r1 = {"PA/A0": est(lnmean("PA"), lnmean("A0")), "P/D": est(lnmean("P"), lnmean("D"))}
        ka, kb = kept("PA", "A0"); kp, kd = kept("P", "D")
        r2 = {"PA/A0": est(ka, kb), "P/D": est(kp, kd)}
        match = all(round(r1[k]["ratio"], 2) == round(float(p["out_" + k]), 2) for k in ("PA/A0", "P/D"))
        on = [toks(x, "PA", r) for x in arts for r in range(8) if fol(x, "PA", r)]
        off = [toks(x, "PA", r) for x in arts for r in range(8) if not fol(x, "PA", r)]
        out.append({"cell": "%s/%s" % (model, effort), "published": {"PA/A0": float(p["out_PA/A0"]), "P/D": float(p["out_P/D"])}, "reproduced": {k: {j: round(v, 4) if isinstance(v, float) else v for j, v in r1[k].items()} for k in r1}, "match_2dec": match, "compliant_only": {k: {j: round(v, 4) if isinstance(v, float) else v for j, v in r2[k].items()} | {"dropped": 47 - r2[k]["n"]} for k in r2}, "pa_split": {"mean_follow": round(sum(on) / len(on), 1), "n_follow": len(on), "mean_off": round(sum(off) / len(off), 1) if off else None, "n_off": len(off)}})
    json.dump(out, open(ROOT / "analysis/reb_r3_compliant/compliant_only.json", "w"), indent=1)
    print(json.dumps([{k: c[k] for k in ("cell", "match_2dec", "compliant_only", "pa_split")} for c in out], indent=1))
if __name__ == "__main__": main()
