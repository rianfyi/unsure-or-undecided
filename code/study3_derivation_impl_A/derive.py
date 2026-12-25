"""Deriver A CLI (spec v3.3)."""
import argparse
import json
import os
import sys
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(D)))
os.chdir(ROOT)
import rio as _io
import mk
import mh
import mq
import ml
import ms
import pn
from tx import assert_imports, load_helpers
BASES = {"legN": 3700, "c23": 3700, "qd": 3800, "legq": 3900, "legs": 4000}
def tasks_for(files, want):
    idx, order = {}, []
    for fn, sha in zip(files, want):
        p = _io.resolve_task(ROOT, fn)
        assert _io.sha256(p) == sha, "task sha " + fn
        i, o = _io.task_index([p])
        idx.update(i)
        order += o
    return idx, order
def main():
    ap = argparse.ArgumentParser()
    for k in ("registry", "runs", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    for k in ("registry", "runs", "out"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    assert_imports(ROOT)
    H = load_helpers()
    reg = _io.load_json(a.registry)
    runs = _io.load_json(a.runs)
    os.makedirs(a.out, exist_ok=True)
    # The original run (2026-09-26) found this generated-rows file, so rdiv_na was False.
    # Generated rows are not released; record that state instead of checking for the file.
    rdiv_na = False
    models = {}
    for M in ("qwen", "gptoss20b", "olmo7t", "gptoss120b"):
        rm = reg["models"][M]
        tasks, sj = {}, {}
        for tag, ti in rm["tags"].items():
            if ti.get("status") == "run" and ti.get("task_files"):
                idx, order = tasks_for(ti["task_files"], ti["task_sha256"])
                tasks[tag] = idx
                sj[tag] = (order, ti["R"])
        L, hs, F, recs, meta = mk.model(M, reg, runs, tasks, H, ROOT, a.out)
        if recs.get("legN"):
            st, R_, aria, cu = mk.legn(M, L, hs, F, recs, meta, tasks, H, reg,
                                      rdiv_na)
            Hh, Ff = mh.legn_hf(st, R_, aria, cu, rdiv_na, True, False)
            hs.update({h: {"rule": Hh[h]["rule"], "p": Hh[h]["p"],
                           "hold": Hh[h]["hold"], "rev": Hh[h]["rev"]}
                       for h in mh.HYS})
            L.update({"H.%s" % h: Hh[h] for h in mh.HYS})
            L.update({"F.%s" % f: Ff[f] for f in Ff})
            F.update(Ff)
            mh.post(M, L, hs)
            i1 = R_[("all", "prim", "C")][0]["I1"]
            L["N.I1"] = {"a": {"rule": i1[0], "p": i1[1]},
                         "b": {"rule": i1[0], "p": i1[1]}}
        if recs.get("qd"):
            mq.qd(M, L, hs, F, recs, tasks, H, reg, rdiv_na)
        if recs.get("legq"):
            ml.legq(M, L, hs, F, recs, tasks, H, reg, ROOT,
                    os.path.abspath(a.out), rdiv_na)
        if recs.get("legs"):
            ms.legs(M, L, hs, F, recs, tasks, H, reg, rdiv_na)
        om = [h for h in pn.ORDER if h not in hs]
        rej = pn.holm9({h: hs.get(h, {}) for h in pn.ORDER}, om)
        for h in pn.ORDER:
            k = "H.%s" % h
            if k in L:
                L[k]["holm"] = None if h in om else bool(rej[h])
                L[k]["quoted"] = None if h in om else bool(rej[h] and L[k]["hold"])
        for tag, (order, R) in sj.items():
            info = _io.s0_job(order, BASES.get(tag, 4000), R)
            L["S0.%s.%s" % (M, tag)] = {"n_pairs": info["n_pairs"],
                                        "n_recur": 0, "recur": []}
        with open(os.path.join(a.out, "keys_A_%s.json" % M), "w") as f:
            json.dump(L, f, indent=1, default=str)
        ff = any(F.get(x, {}).get("fires") for x in ("F5a", "F5b"))
        models[M] = {"hs": hs, "F": F, "f5fire": ff}
    fams, stmt, count, nop = pn.panel(models)
    panel = {"fam": fams, "stmt": stmt, "count": count,
             "count.nopremium": nop, "head": pn.head(models, fams),
             "S.panel": {"qualified_safe": False, "sentences": ""}}
    with open(os.path.join(a.out, "keys_A_panel.json"), "w") as f:
        json.dump(panel, f, indent=1, default=str)
    print(a.out)
if __name__ == "__main__":
    main()
