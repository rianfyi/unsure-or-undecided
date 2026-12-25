#!/usr/bin/env python3
"""S562 Part B DERIVE, implementation A (model: nemo; --model for olmo later).

Spec: notes/S562_XFAM_PARTB_DERIVE_BRIEF_2026-11-12.md (sha256 recorded in
checks output). Frozen prediction: analysis/reb_s8/xfam/prediction.json.
Grading: blib.qd_class(use_x3=True, is_gpt=False); capped: blib.is_capped
with the run cap from header.json. Stage-1 recomputation imports the frozen
predict_xfam.one_model. CPU only, local.

Usage: derive_partB_A.py --model nemo [--model olmo]
Writes under analysis/reb_s8/xfam/derive_partB_A/:
  partB_A.csv, checks_A.json
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "analysis" / "reb_s7" / "regrade_B"))
sys.path.insert(0, str(REPO / "analysis" / "reb_s8" / "xfam"))
import blib  # noqa: E402
import predict_xfam as px  # noqa: E402

BOOT_SEED_A = 562001
BOOT_B = 10000
SPEC_SHA = "6db3d8274cd53bb937f65df8a088641077bce0abb30afe6156d218e55ce89985"
PRED_FILES = {
    "nemo": "prediction.json",
    "olmo": "prediction_olmo.json",
}

PATHS = {
    "nemo": {
        "stage1dir": REPO / "analysis/reb_s8/xfam/sup/pulled/nemo/main",
        "taskU1": REPO / "analysis/reb_s8/xfam/tasks/xfam_calib_U.jsonl",
        "taskEC1": REPO / "analysis/reb_s8/xfam/tasks/xfam_calib_EC.jsonl",
        "outdir": REPO / "analysis/reb_s8/xfam/out_nemo",
    },
    "olmo": {
        "stage1dir": REPO / "analysis/reb_s8/xfam/sup/pulled/olmo/main",
        "taskU1": REPO / "analysis/reb_s8/xfam/tasks/xfam_calib_U.jsonl",
        "taskEC1": REPO / "analysis/reb_s8/xfam/tasks/xfam_calib_EC.jsonl",
        "outdir": REPO / "analysis/reb_s8/xfam/out_olmo",
    },
}


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def exp_side_of(row):
    c = (row.get("meta") or {}).get("candidates", {}) or {}
    g = str(row.get("gold", "NONE"))
    if g == str(c.get("a", "")):
        return "a"
    if g == str(c.get("b", "")):
        return "b"
    return None
def run_checks(model, P, rows, cap, tasks_held, tasks_calib, splits):
    c = {}
    c["prediction_sha256"] = sha256_file(P["pred_path"])
    c["prediction_sha256_match"] = (c["prediction_sha256"] == P["pred_sha_file"].split()[0])
    c["prediction_utc"] = P["pred"]["utc"]
    c["frozen_verdict"] = P["pred"]["models"][model]["verdict"]
    c["spec_sha256"] = SPEC_SHA
    spec = REPO / "notes/S562_XFAM_PARTB_DERIVE_BRIEF_2026-11-12.md"
    c["spec_sha256_match"] = (sha256_file(spec) == SPEC_SHA if spec.exists()
                              else "spec excluded from anonymous release")
    c["operational_timing_records"] = "excluded from anonymous release"
    # Held vs calib ids.
    hkeys = [t["key"] for t in tasks_held]
    ckeys = [t["key"] for t in tasks_calib]
    c["held_tasks"] = len(hkeys)
    c["calib_tasks"] = len(ckeys)
    c["task_keys_disjoint"] = bool(set(hkeys).isdisjoint(ckeys))
    hsd = {(t["meta"]["stratum"], t["doc"]) for t in tasks_held}
    csd = {(t["meta"]["stratum"], t["doc"]) for t in tasks_calib}
    c["stratum_doc_disjoint"] = bool(hsd.isdisjoint(csd))
    hw = sorted({f'{t["meta"]["generator"]}:{t["doc"]}' for t in tasks_held if t["meta"]["stratum"] == "E"})
    hn = sorted({f'{t["meta"]["generator"]}:{t["doc"]}' for t in tasks_held if t["meta"]["stratum"] == "N"})
    cw = sorted({f'{t["meta"]["generator"]}:{t["doc"]}' for t in tasks_calib if t["meta"]["stratum"] == "E"})
    cn = sorted({f'{t["meta"]["generator"]}:{t["doc"]}' for t in tasks_calib if t["meta"]["stratum"] == "N"})
    c["held_worlds_match_splits"] = (hw == sorted(splits["held_worlds"]))
    c["held_N_match_splits"] = (hn == sorted(splits["held_N"]))
    c["calib_worlds_match_splits"] = (cw == sorted(splits["calib_worlds"]))
    c["calib_N_match_splits"] = (cn == sorted(splits["calib_N"]))
    # Unique (key, rep); arm x stratum x rep counts.
    pairs = [(r["key"], str(r.get("rep"))) for r in rows]
    c["rows"] = len(rows)
    c["unique_key_rep"] = len(set(pairs))
    from collections import Counter
    c["arm_stratum_rep"] = {f"{a}/{s}/r{r}": n for (a, s, r), n in sorted(
        Counter((r["meta"]["arm"], r["meta"]["stratum"], str(r.get("rep"))) for r in rows).items())}
    return c
def grade_rows(rows, cap):
    """Grade all rows frozen-style; returns (classes, capped_flags, C, R)."""
    from collections import Counter
    cls, capf, CC, RR = {}, {}, {}, {}
    cc = Counter()
    for r in rows:
        m = r.get("meta") or {}
        cands = m.get("candidates", {}) or {}
        k, _ = blib.qd_class(r.get("text"), cands, False, True)
        cp = blib.is_capped(r, cap)
        key = (r["key"], str(r.get("rep")))
        cls[key] = k
        capf[key] = cp
        C, R, _, _ = blib.costs(r)
        CC[key] = C
        RR[key] = R
        cc[(m.get("arm"), m.get("stratum"), k)] += 1
        if cp:
            cc[(m.get("arm"), m.get("stratum"), "CAPPED")] += 1
    return cls, capf, CC, RR, {f"{a}/{s}/{k}": n for (a, s, k), n in sorted(cc.items())}


def stage1_recompute(model):
    got = px.one_model(str(PATHS[model]["stage1dir"]), str(PATHS[model]["taskU1"]),
                       str(PATHS[model]["taskEC1"]))
    want = json.load(open(REPO / "analysis/reb_s8/xfam" / PRED_FILES[model]))["models"][model]
    eq = {k: (got.get(k) == want.get(k)) for k in
          ("check_acc_settleable", "check_acc_unsettleable", "cost_ratio_N_over_E", "verdict")}
    return got, want, eq
def assemble(rows, cls, capf, CC, RR):
    E, N = {}, {}
    for r in rows:
        m = r.get("meta") or {}
        key = (r["key"], str(r.get("rep")))
        e = {"arm": m.get("arm"), "rep": str(r.get("rep")),
             "cls": cls[key], "cap": capf[key], "C": CC[key], "R": RR[key],
             "exp": exp_side_of(r), "g": m.get("generator")}
        if m.get("stratum") == "E":
            E.setdefault((m.get("generator"), str(r.get("doc"))), {}).setdefault(
                m.get("arm"), []).append(e)
        elif m.get("stratum") == "N":
            N.setdefault((m.get("generator"), str(r.get("doc"))), {}).setdefault(
                m.get("arm"), []).append(e)
    return E, N


def world_stats(E, N):
    EW, NW = [], []
    for (g, w), d in E.items():
        xu, uu = d.get("ET-3", []), d.get("U", [])
        if not xu or not uu:
            continue
        reps = sorted(set([e["rep"] for e in xu + uu]))
        f = {}
        for arm, rs in (("U", uu), ("ET-3", xu)):
            f[arm] = float(np.mean([1.0 if any(x["cap"] or x["cls"] != x["exp"] for x in
                                               [y for y in rs if y["rep"] == rp]) else 0.0 for rp in reps]))
        t = {a: float(np.mean([x["C"] for x in (uu if a == "U" else xu)])) for a in ("U", "ET-3")}
        tR = {a: float(np.mean([x["R"] for x in (uu if a == "U" else xu)])) for a in ("U", "ET-3")}
        EW.append({"g": g, "w": w, "fU": f["U"], "fX": f["ET-3"], "tU": t["U"],
                   "tX": t["ET-3"], "tUR": tR["U"], "tXR": tR["ET-3"]})
    for (g, w), d in N.items():
        xu, uu = d.get("ET-3", []), d.get("U", [])
        if not xu or not uu:
            continue
        reps = sorted(set([e["rep"] for e in xu + uu]))
        h = {}
        for arm, rs in (("U", uu), ("ET-3", xu)):
            h[arm] = float(np.mean([1.0 if any(y["cls"] == "CONFLICT" for y in
                                               [x for x in rs if x["rep"] == rp]) else 0.0 for rp in reps]))
        t = {a: float(np.mean([x["C"] for x in (uu if a == "U" else xu)])) for a in ("U", "ET-3")}
        tR = {a: float(np.mean([x["R"] for x in (uu if a == "U" else xu)])) for a in ("U", "ET-3")}
        NW.append({"g": g, "w": w, "hU": h["U"], "hX": h["ET-3"], "tU": t["U"],
                   "tX": t["ET-3"], "tUR": tR["U"], "tXR": tR["ET-3"]})
    return EW, NW


def point_estimands(EW, NW, rows, cls):
    P = {}
    nE, nN = len(EW), len(NW)
    P["FAIL_U"] = (100 * float(np.mean([w["fU"] for w in EW])), nE)
    P["FAIL_ET3"] = (100 * float(np.mean([w["fX"] for w in EW])), nE)
    P["FAIL_DIFF"] = (P["FAIL_ET3"][0] - P["FAIL_U"][0], nE)
    P["CONF_N_U"] = (float(np.mean([w["hU"] for w in NW])), nN)
    P["CONF_N_ET3"] = (float(np.mean([w["hX"] for w in NW])), nN)
    erows = [r for r in rows if (r.get("meta") or {}).get("stratum") == "E"
             and (r.get("meta") or {}).get("arm") == "ET-3"]
    P["CONF_E_ET3"] = (float(np.mean([1.0 if cls[(r["key"], str(r.get("rep")))] == "CONFLICT"
                                      else 0.0 for r in erows])), len(erows))
    P["tE_U"] = (float(np.mean([w["tU"] for w in EW])), nE)
    P["tE_ET3"] = (float(np.mean([w["tX"] for w in EW])), nE)
    P["tN_U"] = (float(np.mean([w["tU"] for w in NW])), nN)
    P["tN_ET3"] = (float(np.mean([w["tX"] for w in NW])), nN)
    P["UNS_COST"] = (math.exp(float(np.mean([math.log(w["tX"]) - math.log(w["tU"]) for w in NW]))), nN)
    P["SET_COST"] = (math.exp(float(np.mean([math.log(w["tX"]) - math.log(w["tU"]) for w in EW]))), nE)
    P["UNS_COST_R"] = (math.exp(float(np.mean([math.log(w["tXR"]) - math.log(w["tUR"]) for w in NW]))), nN)
    P["SET_COST_R"] = (math.exp(float(np.mean([math.log(w["tXR"]) - math.log(w["tUR"]) for w in EW]))), nE)
    tEU, tEX, tNU, tNX = P["tE_U"][0], P["tE_ET3"][0], P["tN_U"][0], P["tN_ET3"][0]
    if tNU <= tNX:
        P["P_STAR"] = ("never", nE + nN)
    elif tEX <= tEU:
        P["P_STAR"] = ("every p", nE + nN)
    else:
        P["P_STAR"] = ((tEX - tEU) / ((tEX - tEU) + (tNU - tNX)), nE + nN)
    eU, eX = P["FAIL_U"][0] / 100, P["FAIL_ET3"][0] / 100
    hU, hX = P["CONF_N_U"][0], P["CONF_N_ET3"][0]
    if hX <= hU:
        P["P_ACC"] = ("never", nE + nN)
    elif eX <= eU:
        P["P_ACC"] = ("every p", nE + nN)
    else:
        P["P_ACC"] = ((eX - eU) / ((eX - eU) + (hX - hU)), nE + nN)
    P["OBS"] = ("PAYS" if (P["UNS_COST"][0] < 0.8 and P["FAIL_DIFF"][0] <= 5.0)
                else "DOES NOT PAY", nE + nN)
    for g in ("G1", "G2", "G3"):
        nwe = [w for w in NW if w["g"] == g]
        ewe = [w for w in EW if w["g"] == g]
        P[f"UNS_COST_{g}"] = (math.exp(float(np.mean([math.log(w["tX"]) - math.log(w["tU"])
                                                        for w in nwe]))), len(nwe))
        P[f"FAIL_DIFF_{g}"] = (100 * (float(np.mean([w["fX"] for w in ewe]))
                                      - float(np.mean([w["fU"] for w in ewe]))), len(ewe))
    return P
def bootstrap(EW, NW, E, cls, seed=BOOT_SEED_A, B=BOOT_B):
    rng = np.random.default_rng(seed)
    eG = {g: [w for w in EW if w["g"] == g] for g in ("G1", "G2", "G3")}
    nG = {g: [w for w in NW if w["g"] == g] for g in ("G1", "G2", "G3")}
    S = {k: [] for k in ("FAIL_U", "FAIL_ET3", "FAIL_DIFF", "CONF_N_U", "CONF_N_ET3",
                         "tE_U", "tE_ET3", "tN_U", "tN_ET3", "UNS_COST", "SET_COST",
                         "UNS_COST_R", "SET_COST_R", "CONF_E_ET3")}
    for _ in range(B):
        eS = [w for g in eG for w in [eG[g][i] for i in
                                      rng.integers(0, len(eG[g]), len(eG[g]))]] if all(eG.values()) else []
        nS = [w for g in nG for w in [nG[g][i] for i in
                                      rng.integers(0, len(nG[g]), len(nG[g]))]] if all(nG.values()) else []
        fU = 100 * float(np.mean([w["fU"] for w in eS]))
        fX = 100 * float(np.mean([w["fX"] for w in eS]))
        S["FAIL_U"].append(fU)
        S["FAIL_ET3"].append(fX)
        S["FAIL_DIFF"].append(fX - fU)
        S["CONF_N_U"].append(float(np.mean([w["hU"] for w in nS])))
        S["CONF_N_ET3"].append(float(np.mean([w["hX"] for w in nS])))
        S["tE_U"].append(float(np.mean([w["tU"] for w in eS])))
        S["tE_ET3"].append(float(np.mean([w["tX"] for w in eS])))
        S["tN_U"].append(float(np.mean([w["tU"] for w in nS])))
        S["tN_ET3"].append(float(np.mean([w["tX"] for w in nS])))
        S["UNS_COST"].append(math.exp(float(np.mean([math.log(w["tX"]) - math.log(w["tU"]) for w in nS]))))
        S["SET_COST"].append(math.exp(float(np.mean([math.log(w["tX"]) - math.log(w["tU"]) for w in eS]))))
        S["UNS_COST_R"].append(math.exp(float(np.mean([math.log(w["tXR"]) - math.log(w["tUR"]) for w in nS]))))
        S["SET_COST_R"].append(math.exp(float(np.mean([math.log(w["tXR"]) - math.log(w["tUR"]) for w in eS]))))
        tot, cfl = 0, 0
        for w in eS:
            for r in E[(w["g"], w["w"])].get("ET-3", []):
                tot += 1
                if cls.get((r.get("rowkey"), r.get("repkey"))) == "CONFLICT":
                    cfl += 1
        S["CONF_E_ET3"].append(cfl / tot if tot else float("nan"))
    return {k: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for k, v in S.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemo", choices=["nemo", "olmo"])
    a = ap.parse_args()
    model = a.model
    outdir = REPO / "analysis" / "reb_s8" / "xfam" / "derive_partB_A"
    outdir.mkdir(parents=True, exist_ok=True)
    pred_path = REPO / "analysis/reb_s8/xfam" / PRED_FILES[model]
    pred = json.load(open(pred_path))
    P = {"pred": pred, "pred_path": pred_path,
         "pred_sha_file": open(str(pred_path) + ".sha256").read().strip()}
    if model not in pred["models"]:
        sys.exit(f"no frozen prediction for model {model}")
    rows = load_jsonl(PATHS[model]["outdir"] / "rows.jsonl")
    cap = json.load(open(PATHS[model]["outdir"] / "header.json"))["max_tokens"]
    tasks_held = load_jsonl(REPO / "analysis/reb_s8/xfam/tasks/xfam_held_all.jsonl")
    tasks_calib = load_jsonl(REPO / "analysis/reb_s8/xfam/tasks/xfam_calib_all.jsonl")
    splits = json.load(open(REPO / "analysis/reb_s8/xfam/tasks/splits.json"))
    checks = run_checks(model, P, rows, cap, tasks_held, tasks_calib, splits)
    cls, capf, CC, RR, ccnt = grade_rows(rows, cap)
    checks["class_counts_arm_stratum"] = ccnt
    checks["capped_rows"] = int(sum(1 for v in capf.values() if v))
    checks["cap_max_tokens"] = cap
    checks["missing_costs"] = int(sum(1 for k in cls if CC[k] is None or RR[k] is None))
    got, want, eq = stage1_recompute(model)
    checks["stage1_recomputed"] = got
    checks["stage1_frozen"] = {k: want[k] for k in
                               ("check_acc_settleable", "check_acc_unsettleable",
                                "cost_ratio_N_over_E", "verdict")}
    checks["stage1_equal"] = eq
    E, N = assemble(rows, cls, capf, CC, RR)
    checks["settleable_worlds"] = len(E)
    checks["unsettleable_items"] = len(N)
    # rowkey lookup for CONF_E_ET3 bootstrap: rebuild E with keys
    Eb = {}
    for r in rows:
        m = r.get("meta") or {}
        if m.get("stratum") == "E":
            Eb.setdefault((m.get("generator"), str(r.get("doc"))), {}).setdefault(
                m.get("arm"), []).append({"rowkey": r["key"], "repkey": str(r.get("rep"))})
    EW, NW = world_stats(E, N)
    pts = point_estimands(EW, NW, rows, cls)
    pts["PRED_CORRECT"] = (str(pts["OBS"][0] == pred["models"][model]["verdict"]), pts["OBS"][1])
    ci = bootstrap(EW, NW, Eb, cls)
    checks["bootstrap"] = {"method": "world-cluster stratified within generator, pooled overall-mean",
                           "B": BOOT_B, "seed": BOOT_SEED_A, "rng": "numpy default_rng"}
    order = ["FAIL_U", "FAIL_ET3", "FAIL_DIFF", "CONF_N_U", "CONF_N_ET3", "CONF_E_ET3",
             "tE_U", "tE_ET3", "tN_U", "tN_ET3", "UNS_COST", "SET_COST", "UNS_COST_R",
             "SET_COST_R", "P_STAR", "P_ACC", "OBS", "PRED_CORRECT",
             "UNS_COST_G1", "UNS_COST_G2", "UNS_COST_G3",
             "FAIL_DIFF_G1", "FAIL_DIFF_G2", "FAIL_DIFF_G3"]
    csv_name = "partB_A.csv" if model == "nemo" else f"partB_A_{model}.csv"
    with open(outdir / csv_name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "estimand", "est", "lo", "hi", "n"])
        for k in order:
            est, n = pts[k]
            lo, hi = ci.get(k, (None, None))
            w.writerow([model, k, est if isinstance(est, str) else repr(float(est)),
                        "" if lo is None else repr(lo), "" if hi is None else repr(hi), n])
    checks["estimands_point"] = {k: pts[k][0] for k in order}
    chk_name = "checks_A.json" if model == "nemo" else f"checks_A_{model}.json"
    with open(outdir / chk_name, "w") as f:
        json.dump(checks, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: pts[k][0] for k in order}, indent=1))
    print("OBS:", pts["OBS"][0], "frozen:", pred["models"][model]["verdict"],
          "correct:", pts["PRED_CORRECT"][0])


if __name__ == "__main__":
    main()

