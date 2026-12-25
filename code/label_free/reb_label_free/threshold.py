#!/usr/bin/env python3
"""W491: p* from v19e curve points; d/f = ET-3 CONFLICT shares on xrun
legs rows (derive_r2.grade_xrun; item level, capped excluded) with 95%
world-cluster bootstrap (10000, seed 3500, generator-stratified);
s*=p*d+(1-p*)f propagates paired draws, p* fixed. Writes threshold.json.
Run from repo root."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "analysis", "reb_r2"))
import derive_r2 as D

CURVE = {"qwen": "qwen", "20b": "gptoss20b", "120b": "gptoss120b"}
LABEL = {"qwen": "Qwen3.8-27B", "20b": "gpt-oss-20b",
         "120b": "gpt-oss-120b"}
GRID = {"qwen": 0.05, "20b": 0.15, "120b": 0.15}


def stars_of(W):
    u = {g: v for g, v in W.items() if v}
    rng = random.Random(3500)
    out = []
    for _ in range(10000):
        ms = []
        for g in ("G1", "G2", "G3"):
            if g in u:
                ws, n = u[g], len(u[g])
                f = [v for _ in range(n)
                     for v in ws[rng.randrange(n)]]
                ms.append(sum(f) / len(f))
        out.append(sum(ms) / len(ms))
    return sorted(out)


def gmean(W):
    gm = {g: sum(v for w in W[g] for v in w) /
          sum(len(w) for w in W[g]) for g in W}
    return sum(gm.values()) / len(gm)


def main():
    H12 = D.load_clean()
    out = {}
    for m in ("qwen", "20b", "120b"):
        pt = json.load(open(os.path.join(
            REPO, "analysis", "v19e", "diag",
            "%s_curve.json" % CURVE[m])))["point"]
        U, E = pt["U"], pt["ET-3"]
        dE, dN = E["mE"] - U["mE"], U["mN"] - E["mN"]
        ps = dE / (dE + dN)
        rows = D.load_rows(os.path.join(
            REPO, "analysis", "reb_r2", "xrun", "legs_%s.jsonl" % m))
        per, _ = D.grade_xrun(rows, m != "qwen", D.MAXTOK[m], H12)
        Wd, Wf, nu = {}, {}, 0
        for k, x in per.items():
            g, s, w, tw, a, r = k
            if a != "ET-3" or x["cap"]:
                continue
            nu += x["cls"] == "UNSURE"
            v = 1.0 if x["cls"] == "CONFLICT" else 0.0
            dd = Wd if s == "N" else Wf
            dd.setdefault(g, {}).setdefault(w, []).append(v)
        Wd = {g: list(v.values()) for g, v in Wd.items()}
        Wf = {g: list(v.values()) for g, v in Wf.items()}
        dh, fh = gmean(Wd), gmean(Wf)
        sd, sf = stars_of(Wd), stars_of(Wf)

        def mix(p):
            ss = sorted(p * a + (1 - p) * b
                        for a, b in zip(sd, sf))
            return (p * dh + (1 - p) * fh, ss[250], ss[9749])

        d = (dh, sd[250], sd[9749],
             sum(len(w) for v in Wd.values() for w in v))
        f = (fh, sf[250], sf[9749],
             sum(len(w) for v in Wf.values() for w in v))
        A = json.load(open(os.path.join(
            REPO, "analysis", "reb_r2", "r2_A.json"))
            )[m]["ratios"]["ET_over_V0_C"]
        out[m] = {"label": LABEL[m], "p_star": ps,
                  "p_star_grid": GRID[m], "d": d, "f": f,
                  "s_star": mix(ps), "s_25": mix(0.25),
                  "s_50": mix(0.5),
                  "partA_ET_V0": (A["ratio"], A["lo"],
                                   A["hi"], A["n"]),
                  "n_unsure_ET3": nu}
        print("%s p*=%.4f d=%.4f[%.4f,%.4f]n=%d "
              "f=%.4f[%.4f,%.4f]n=%d s*=%.4f[%.4f,%.4f] "
              "s25=%.4f[%.4f,%.4f] s50=%.4f[%.4f,%.4f] "
              "A=%.3f unsure=%d" % ((m, ps) + d + f +
              out[m]["s_star"] + out[m]["s_25"] +
              out[m]["s_50"] + (A["ratio"], nu)))
    json.dump(out, open(os.path.join(HERE, "threshold.json"),
                        "w"), indent=1)
    print("wrote threshold.json")


if __name__ == "__main__":
    main()
