"""S545-B transfer test regrade (T5/T14/F7/DIAG + T24 stopping-rule row).

Stored: frozen QD grading (HF1 [+HF2 for gpt-oss], no x3).
Regraded: + x3_normalize after HF1/HF2.
Compares stored recomputation against A_r2 keys + v29 diag JSONs.
Usage: rtk python3 analysis/reb_s7/regrade_B/t_transfer.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blib as B

ROOT = B.ROOT
OUT = os.path.join(ROOT, "analysis/reb_s7/regrade_B")
MODELS = {"qwen": ("legs_qwen", False), "gptoss20b": ("legs_20b", True), "gptoss120b": ("legs_120b", True)}
CAP = 126976
ARMS = {"qwen": ["U", "ET-3"], "gptoss20b": ["U", "ET-1", "ET-3"], "gptoss120b": ["U", "ET-1", "ET-3"]}


def load_xrun(model):
    path = os.path.join(ROOT, "analysis/reb_r2/xrun/%s.jsonl" % MODELS[model][0])
    E, N = {}, {}
    n = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            p = str(r.get("cond", "")).split(".")
            if len(p) != 3:
                continue
            G, s, arm = p
            D = E if s == "E" else N
            D.setdefault((G, str(r.get("doc")), arm), []).append(r)
    return E, N, n


def run_model(model, use_x3):
    fname, is_gpt = MODELS[model]
    E, N, n = load_xrun(model)
    prepped = []
    for D in (E, N):
        for rs in D.values():
            for r in rs:
                q = B.prep_row(r, use_x3, CAP, is_gpt)
                assert q is not None, r.get("key")
                prepped.append(q)
    Ew, Nw = B.build_worlds(prepped)
    S = B.sz_run(Ew, Nw)
    curve = B.diag_curve(E, N, model, ARMS[model], use_x3)
    fc = B.diag_failclasses(E, model, use_x3)
    return {"n_rows": n, "S": S, "curve": curve, "fc": fc,
            "nE": len(E), "nN": len(N)}


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    for model in MODELS:
        for tag, use_x3 in (("stored", False), ("x3", True)):
            r = run_model(model, use_x3)
            S = r["S"]
            # JSON-safe dump of S leaves
            dump = {}
            for (b, k), (leaf, miss) in S.items():
                dump["%s.%s" % (k, b)] = dict(leaf, miss=miss)
            out.setdefault(model, {})[tag] = {
                "n_rows": r["n_rows"], "nE": r["nE"], "nN": r["nN"],
                "S": dump, "curve_point": r["curve"]["point"],
                "grid": r["curve"]["grid"],
                "p_star": r["curve"]["p_star"], "both_range": r["curve"]["both_range"],
                "fc": r["fc"]}
            print("done %s %s" % (model, tag), flush=True)
    json.dump(out, open(os.path.join(OUT, "transfer_B.json"), "w"), indent=1, default=float)
    print("wrote transfer_B.json")


if __name__ == "__main__":
    main()
