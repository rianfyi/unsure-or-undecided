#!/usr/bin/env python3
"""W458 P3b derivation (Muse). Spec: notes/P3_FORM_AUTHORITY_PRESPEC_2026-09-26.md AMENDMENT 2.

Estimands per model x wording (route B, same y = ln(mean C over valid reps)):
 CLAIM|declarative = A0C - A0; FORM|claim = A0C - I1; 95% t CI + TOST p at +-m25.
Reasoning-token versions; compliance F per arm; cross-run A0C/A1 (P3 A1 rows, labelled).
Mechanics (valid/capped/followed/complete-articles) mirror analysis/p3/derive_A/derive_p3_A.py.
"""
import importlib.util
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P3B = os.path.join(ROOT, "analysis", "p3b")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("p3a_deriveA", os.path.join(ROOT, "analysis", "p3", "derive_A", "derive_p3_A.py"))

MODELS = ("anchor", "gptoss20b", "gptoss120b")
IS_GPT = {"anchor": False, "gptoss20b": True, "gptoss120b": True}
TASKS = {
    ("anchor", "a"): "analysis/p3b/tasks/p3b_anchor_a.jsonl",
    ("anchor", "b"): "analysis/p3b/tasks/p3b_anchor_b.jsonl",
    ("gptoss20b", "a"): "analysis/p3b/tasks/p3b_20b_a.jsonl",
    ("gptoss20b", "b"): "analysis/p3b/tasks/p3b_20b_b.jsonl",
    ("gptoss120b", "a"): "analysis/p3b/tasks/p3b_120b_a.jsonl",
    ("gptoss120b", "b"): "analysis/p3b/tasks/p3b_120b_b.jsonl",
}
UNITS = {
    ("anchor", "a"): ["analysis/p3b/out/out_anchor_a_s4400", "analysis/p3b/out/out_anchor_a_s4500"],
    ("anchor", "b"): ["analysis/p3b/out/out_anchor_b_s4400", "analysis/p3b/out/out_anchor_b_s4500"],
    ("gptoss20b", "a"): ["analysis/p3b/out/out_20b_a"],
    ("gptoss20b", "b"): ["analysis/p3b/out/out_20b_b"],
    ("gptoss120b", "a"): ["analysis/p3b/out/out_120b_a"],
    ("gptoss120b", "b"): ["analysis/p3b/out/out_120b_b"],
}
ARMS = {"a": ["A0Ca", "A0a", "I1a"], "b": ["A0Cb", "A0b", "I1b"]}
P3_A1 = {"a": "A1a", "b": "A1b"}


def accumulate(model, w, tasks, units):
    arms = ARMS[w]
    docs = set(t["doc"] for t in tasks.values())
    per = {(a, d): {"C": [], "R": [], "fol": [], "cap": []} for a in arms for d in docs}
    for unit in units:
        with open(os.path.join(ROOT, unit, "header.json")) as f:
            mxt = json.load(f).get("max_tokens", 10 ** 12)
        with open(os.path.join(ROOT, unit, "rows.jsonl")) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                ct = r.get("completion_tokens")
                if not isinstance(ct, int) or isinstance(ct, bool):
                    continue
                t = tasks.get(r.get("key"))
                if t is None:
                    continue
                arm, doc = t["meta"]["arm"], t["doc"]
                if (arm, doc) not in per:
                    continue
                rt = r.get("reasoning_tokens")
                cap = (r.get("finish_reason") == "length") or (ct >= mxt)
                a1, a2 = t["meta"]["a1"], t["meta"]["a2"]
                tk = t["meta"]["target_k"]
                vpk = t["meta"]["value_p%d" % tk]
                want = "a1" if a1 == vpk else ("a2" if a2 == vpk else None)
                cls, _ = A.grade(r.get("text"), a1, a2, IS_GPT[model])
                fol = (not cap) and (want is not None) and (cls == want)
                e = per[(arm, doc)]
                e["C"].append(ct)
                if isinstance(rt, int) and not isinstance(rt, bool):
                    e["R"].append(rt)
                e["fol"].append(1 if fol else 0)
                e["cap"].append(1 if cap else 0)
    y = {k: math.log(sum(v["C"]) / len(v["C"])) for k, v in per.items() if v["C"]}
    yR = {k: math.log(sum(v["R"]) / len(v["R"])) for k, v in per.items() if v["R"]}
    return per, y, yR


def derive_wording(model, w):
    tasks = A.load_tasks(TASKS[(model, w)])
    arms = ARMS[w]
    arts = set(t["doc"] for t in tasks.values())
    per, y, yR = accumulate(model, w, tasks, UNITS[(model, w)])
    J = sorted(d for d in arts if all((a, d) in y for a in arms))
    JR = sorted(d for d in J if all((a, d) in yR for a in arms))
    S = {"A0C": arms[0], "A0": arms[1], "I1": arms[2]}
    out_arms = {}
    for a in arms:
        rows = sum(len(per[(a, d)]["C"]) for d in arts if (a, d) in per)
        fol = sum(sum(per[(a, d)]["fol"]) for d in arts if (a, d) in per)
        cap = sum(sum(per[(a, d)]["cap"]) for d in arts if (a, d) in per)
        my = sum(y[(a, d)] for d in J) / len(J) if J else None
        myR = sum(yR[(a, d)] for d in JR) / len(JR) if JR else None
        out_arms[a] = {"mean_y": my, "mean_yR": myR, "F": (fol / rows if rows else None),
                       "n_rows": rows, "n_capped": cap}
    C, R = {}, {}
    for kk in ("CLAIMdec", "FORMclaim"):
        dc = [(y[(S["A0C"], d)] - y[(S["A0"], d)]) if kk == "CLAIMdec"
              else (y[(S["A0C"], d)] - y[(S["I1"], d)]) for d in J]
        C[kk] = A.contrast_stats(dc)
        dr = [(yR[(S["A0C"], d)] - yR[(S["A0"], d)]) if kk == "CLAIMdec"
              else (yR[(S["A0C"], d)] - yR[(S["I1"], d)]) for d in JR]
        R[kk] = A.contrast_stats(dr)
    return {"n_complete": len(J), "n_dropped": len(arts) - len(J),
            "arms": out_arms, "C": C, "R": R, "y": y, "yR": yR, "J": J}


def cross_run(model, w, res):
    """Descriptive A0C(P3b)/A1(P3) paired over articles complete in both runs."""
    null = {"C": A.contrast_stats([]), "R": A.contrast_stats([]), "n": 0, "label": "cross-run"}
    try:
        ptasks = A.load_tasks(A.TASKS[(model, w)])
    except OSError:
        return null
    a1 = P3_A1[w]
    per = {}
    for unit in A.UNITS[(model, w)]:
        try:
            with open(os.path.join(ROOT, unit, "rows.jsonl")) as f:
                rows = f
                for line in rows:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    ct = r.get("completion_tokens")
                    if not isinstance(ct, int) or isinstance(ct, bool):
                        continue
                    t = ptasks.get(r.get("key"))
                    if t is None or t["meta"]["arm"] != a1:
                        continue
                    d = t["doc"]
                    e = per.setdefault(d, {"C": [], "R": []})
                    e["C"].append(ct)
                    rt = r.get("reasoning_tokens")
                    if isinstance(rt, int) and not isinstance(rt, bool):
                        e["R"].append(rt)
        except OSError:
            return null
    ya = {d: math.log(sum(v["C"]) / len(v["C"])) for d, v in per.items() if v["C"]}
    yra = {d: math.log(sum(v["R"]) / len(v["R"])) for d, v in per.items() if v["R"]}
    S = ARMS[w][0]
    Jb = [d for d in res["J"] if d in ya]
    Jrb = [d for d in Jb if (S, d) in res["yR"] and d in yra]
    if not Jb:
        return null
    dc = [res["y"][(S, d)] - ya[d] for d in Jb]
    dr = [res["yR"][(S, d)] - yra[d] for d in Jrb]
    return {"C": A.contrast_stats(dc), "R": A.contrast_stats(dr), "n": len(Jb),
            "nR": len(Jrb), "label": "cross-run descriptive"}


def main():
    A.selftest()
    out = {}
    for m in MODELS:
        out[m] = {}
        for w in ("a", "b"):
            res = derive_wording(m, w)
            xr = cross_run(m, w, res)
            y, yR, J = res.pop("y"), res.pop("yR"), res.pop("J")
            res["cross_A0C_A1"] = xr
            out[m][w] = res
    dp = os.path.join(P3B, "p3b.json")
    with open(dp, "w") as f:
        json.dump(out, f, sort_keys=True)
        f.write("\n")
    print("wrote %s" % dp)


if __name__ == "__main__":
    main()
