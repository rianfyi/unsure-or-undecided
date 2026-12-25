#!/usr/bin/env python3
"""S562 Part B DERIVE, implementation B (model via --model; nemo done, olmo now).

Own aggregation code from notes/S562_XFAM_PARTB_DERIVE_BRIEF_2026-11-12.md.
Allowed imports only: blib.qd_class / blib.is_capped (frozen grader) and
the HF1/HF2/x3 cleaners. Stage 1 indicator re-implemented from reading
predict_xfam.py (never imported). No blib world/bootstrap/diag use.
CPU only, local. Writes only under derive_partB_B/ (+ note elsewhere).
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]  # derive_partB_B -> xfam -> reb_s8 -> analysis -> col
sys.path.insert(0, str(REPO / "analysis" / "reb_s7" / "regrade_B"))
sys.path.insert(0, str(REPO / "analysis" / "arbq" / "test"))
sys.path.insert(0, str(REPO / "analysis" / "arbq2"))
from blib import is_capped, qd_class  # noqa: E402  (frozen grader only)
import clean_hf1  # noqa: E402
import clean_hf2  # noqa: E402
import x3_normalize  # noqa: E402

CHECK_RE = re.compile(r"CHECK\s*:\s*(yes|no)", re.IGNORECASE)
BOOT_SEED = 56202
BOOT_B = 10000
SPEC_SHA256 = "6db3d8274cd53bb97ef65df8a088641077bce0abb30afe3156d218e55ce89985"

PREDS = {
    "nemo": ("prediction.json",
             "9456d817c9979fd0542b1af34a5f477dba6ee5b7b5984854e8c9db49b010ea1a"),
    "olmo": ("prediction_olmo.json",
             "046236261155597c1a661188ad8f98142d1dbeaa29c9bfe94546701888988a1c"),
}

XFAM = REPO / "analysis" / "reb_s8" / "xfam"
TASKS = XFAM / "tasks"


def clean_check_text(text, is_gpt):
    t = clean_hf1.clean_text(text or "")
    if is_gpt:
        t = clean_hf2.clean_hf2_text(t)
    return x3_normalize.x3_normalize(t)


def geomean(xs):
    return math.exp(sum(math.log(max(1, x)) for x in xs) / len(xs))


def stage1_recompute(stage1dir):
    """Re-implementation of predict_xfam.one_model (read, not imported)."""
    tasks = {}
    for line in open(TASKS / "xfam_calib_all.jsonl"):
        line = line.strip()
        if line:
            r = json.loads(line)
            tasks[r["key"]] = r
    hdr = json.load(open(Path(stage1dir) / "header.json"))
    is_gpt = (hdr.get("format") == "harmony")
    rows = [json.loads(l) for l in open(Path(stage1dir) / "rows.jsonl")
            if l.strip()]
    per_item, check = {}, {"E": [0, 0, 0], "N": [0, 0, 0]}
    for r in rows:
        t = tasks[r["key"]]
        s = t["meta"]["stratum"]
        if t["meta"]["arm"] == "U":
            per_item.setdefault((s, t["doc"]), []).append(
                r.get("completion_tokens", 0) or 0)
        elif t["meta"]["arm"] == "EC":
            m = CHECK_RE.search(clean_check_text(r.get("text"), is_gpt))
            want = "yes" if s == "E" else "no"
            check[s][1] += 1
            if m is None:
                check[s][2] += 1
            elif m.group(1).lower() == want:
                check[s][0] += 1
    stat = {}
    for s in ("E", "N"):
        means = [sum(v) / len(v) for (ss, _), v in per_item.items()
                 if ss == s]
        stat[s] = {
            "items": len(means),
            "geo": round(geomean(means), 1) if means else None,
            "correct": check[s][0], "n": check[s][1],
            "missing": check[s][2],
            "acc": round(check[s][0] / check[s][1], 4) if check[s][1]
            else None}
    ratio = (stat["N"]["geo"] / stat["E"]["geo"]
             if stat["N"]["geo"] and stat["E"]["geo"] else None)
    ok = (stat["E"]["acc"] is not None and stat["N"]["acc"] is not None
          and ratio is not None and stat["E"]["acc"] >= 0.70
          and stat["N"]["acc"] >= 0.70 and ratio >= 2.0)
    return {"check_acc_E": stat["E"]["acc"],
            "check_acc_N": stat["N"]["acc"],
            "n_E": stat["E"]["items"], "n_N": stat["N"]["items"],
            "missing_E": stat["E"]["missing"],
            "missing_N": stat["N"]["missing"],
            "geo_E": stat["E"]["geo"], "geo_N": stat["N"]["geo"],
            "ratio": round(ratio, 3) if ratio else None,
            "verdict": "PAYS" if ok else "DOES NOT PAY",
            "is_gpt": is_gpt, "cap": hdr.get("max_tokens")}


def exp_side(cands, gold):
    g = str(gold)
    if g == str(cands.get("a")):
        return "a"
    if g == str(cands.get("b")):
        return "b"
    return None


def grade_stage2(rows_path, header):
    """Grade every Stage 2 row with the frozen grader (HF1+x3)."""
    cap = header.get("max_tokens")
    is_gpt = (header.get("format") == "harmony")
    out = []
    for line in open(rows_path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        meta = r.get("meta") or {}
        cands = meta.get("candidates") or {}
        cls, _ = qd_class(r.get("text"), cands, is_gpt, True)
        out.append({
            "key": r.get("key"), "rep": r.get("rep", 0),
            "arm": meta.get("arm"), "stratum": meta.get("stratum"),
            "gen": meta.get("generator"), "doc": str(r.get("doc")),
            "twin": meta.get("twin"), "cls": cls,
            "cap": bool(is_capped(r, cap)),
            "exp": exp_side(cands, r.get("gold", "NONE")),
            "C": r.get("completion_tokens"), "R": r.get("reasoning_tokens"),
        })
    return out, cap, is_gpt


def row_fail(r):
    if r["cap"]:
        return 1.0
    if r["exp"] is None or r["cls"] != r["exp"]:
        return 1.0
    return 0.0


def assemble(prepped):
    """E: (gen,world)->arm->rows; N: (gen,item)->arm->rows."""
    Ew, Nw = {}, {}
    for r in prepped:
        key = (r["gen"], r["doc"])
        if r["stratum"] == "E" and r["twin"] is not None:
            Ew.setdefault(key, {}).setdefault(r["arm"], []).append(r)
        elif r["stratum"] == "N":
            Nw.setdefault(key, {}).setdefault(r["arm"], []).append(r)
    return Ew, Nw


def world_stats(Ew, Nw):
    """Per-world paired stats for both token types (C and R)."""
    E, N = [], []
    for (g, w), d in Ew.items():
        xu, uu = d.get("ET-3", []), d.get("U", [])
        if not xu or not uu:
            continue
        reps = sorted(set(r["rep"] for r in xu + uu))
        fE = sum(1.0 if any(row_fail(r) for r in
                             [x for x in xu if x["rep"] == rp]) else 0.0
                 for rp in reps) / len(reps)
        fU = sum(1.0 if any(row_fail(r) for r in
                             [x for x in uu if x["rep"] == rp]) else 0.0
                 for rp in reps) / len(reps)
        tE = sum(r["C"] for r in xu) / len(xu)
        tU = sum(r["C"] for r in uu) / len(uu)
        qE = sum(r["R"] for r in xu) / len(xu)
        qU = sum(r["R"] for r in uu) / len(uu)
        E.append({"g": g, "w": w, "fE": fE, "fU": fU, "tE": tE, "tU": tU,
                  "qE": qE, "qU": qU, "rowsE": list(xu)})
    for (g, w), d in Nw.items():
        xu, uu = d.get("ET-3", []), d.get("U", [])
        if not xu or not uu:
            continue
        reps = sorted(set(r["rep"] for r in xu + uu))
        hE = sum(1.0 if [x for x in xu if x["rep"] == rp][0]["cls"]
                 == "CONFLICT" else 0.0 for rp in reps) / len(reps)
        hU = sum(1.0 if [x for x in uu if x["rep"] == rp][0]["cls"]
                 == "CONFLICT" else 0.0 for rp in reps) / len(reps)
        tE = sum(r["C"] for r in xu) / len(xu)
        tU = sum(r["C"] for r in uu) / len(uu)
        qE = sum(r["R"] for r in xu) / len(xu)
        qU = sum(r["R"] for r in uu) / len(uu)
        N.append({"g": g, "w": w, "hE": hE, "hU": hU, "tE": tE, "tU": tU,
                  "qE": qE, "qU": qU})
    return E, N


def mean(xs):
    return sum(xs) / len(xs)


def points(E, N, prepped):
    eU = 100 * mean([w["fU"] for w in E])
    eE = 100 * mean([w["fE"] for w in E])
    hU = mean([w["hU"] for w in N])
    hE = mean([w["hE"] for w in N])
    e_rows = [r for r in prepped if r["stratum"] == "E"
              and r["arm"] == "ET-3"]
    confE = sum(1.0 for r in e_rows if r["cls"] == "CONFLICT") / len(e_rows)
    tEU = mean([w["tU"] for w in E])
    tEE = mean([w["tE"] for w in E])
    tNU = mean([w["tU"] for w in N])
    tNE = mean([w["tE"] for w in N])
    qEU = mean([w["qU"] for w in E])
    qEE = mean([w["qE"] for w in E])
    qNU = mean([w["qU"] for w in N])
    qNE = mean([w["qE"] for w in N])
    uns = math.exp(mean([math.log(w["tE"]) - math.log(w["tU"])
                         for w in N]))
    setc = math.exp(mean([math.log(w["tE"]) - math.log(w["tU"])
                          for w in E]))
    unsR = math.exp(mean([math.log(w["qE"]) - math.log(w["qU"])
                          for w in N]))
    setR = math.exp(mean([math.log(w["qE"]) - math.log(w["qU"])
                          for w in E]))
    if tNU <= tNE:
        pstar = "never"
    elif tEE <= tEU:
        pstar = "every p"
    else:
        pstar = (tEE - tEU) / ((tEE - tEU) + (tNU - tNE))
    e1, e2, h1, h2 = eE / 100, eU / 100, hE, hU
    if h1 <= h2:
        pacc = "never"
    elif e1 <= e2:
        pacc = "every p"
    else:
        den = (e1 - e2) + (h1 - h2)
        pacc = (e1 - e2) / den if den > 0 else "never"
        if isinstance(pacc, float) and not (0 <= pacc <= 1):
            pacc = "never"
    obs = "PAYS" if (uns < 0.8 and (eE - eU) <= 5.0) else "DOES NOT PAY"
    by_g = {}
    for g in ("G1", "G2", "G3"):
        Eg = [w for w in E if w["g"] == g]
        Ng = [w for w in N if w["g"] == g]
        by_g[g] = {
            "fail_diff": 100 * mean([w["fE"] - w["fU"] for w in Eg]),
            "uns": math.exp(mean([math.log(w["tE"]) - math.log(w["tU"])
                                  for w in Ng])),
            "nE": len(Eg), "nN": len(Ng)}
    return {"FAIL_U": eU, "FAIL_ET3": eE, "FAIL_DIFF": eE - eU,
            "CONF_N_U": hU, "CONF_N_ET3": hE, "CONF_E_ET3": confE,
            "T_E_U": tEU, "T_E_ET3": tEE, "T_N_U": tNU, "T_N_ET3": tNE,
            "Q_E_U": qEU, "Q_E_ET3": qEE, "Q_N_U": qNU, "Q_N_ET3": qNE,
            "UNS_COST": uns, "SET_COST": setc,
            "UNS_COST_R": unsR, "SET_COST_R": setR,
            "P_STAR": pstar, "P_ACC": pacc, "OBS": obs, "by_g": by_g,
            "nE_rows": len(e_rows)}


def bootstrap(E, N, seed=BOOT_SEED, B=BOOT_B):
    """Stratified world-cluster bootstrap: resample worlds with
    replacement within each generator, recompute each estimand on the
    resampled frame (simple mean over resampled worlds). Percentile
    2.5/97.5 CIs. Own seeded RNG (numpy default_rng)."""
    rng = np.random.default_rng(seed)
    Eg = {g: [w for w in E if w["g"] == g] for g in ("G1", "G2", "G3")}
    Ng = {g: [w for w in N if w["g"] == g] for g in ("G1", "G2", "G3")}
    keys = ("FAIL_U", "FAIL_ET3", "FAIL_DIFF", "CONF_N_U", "CONF_N_ET3",
            "T_E_U", "T_E_ET3", "T_N_U", "T_N_ET3",
            "UNS_COST", "SET_COST", "UNS_COST_R", "SET_COST_R",
            "CONF_E_ET3")
    stars = {k: np.empty(B) for k in keys}
    e_rows_by_w = {}
    for w in E:
        e_rows_by_w.setdefault((w["g"], w["w"]), []).extend(w["rowsE"])
    for b in range(B):
        Es = [w for g in ("G1", "G2", "G3") for w in
              [Eg[g][i] for i in rng.integers(0, len(Eg[g]), len(Eg[g]))]]
        Ns = [w for g in ("G1", "G2", "G3") for w in
              [Ng[g][i] for i in rng.integers(0, len(Ng[g]), len(Ng[g]))]]
        stars["FAIL_U"][b] = 100 * mean([w["fU"] for w in Es])
        stars["FAIL_ET3"][b] = 100 * mean([w["fE"] for w in Es])
        stars["FAIL_DIFF"][b] = stars["FAIL_ET3"][b] - stars["FAIL_U"][b]
        stars["CONF_N_U"][b] = mean([w["hU"] for w in Ns])
        stars["CONF_N_ET3"][b] = mean([w["hE"] for w in Ns])
        stars["T_E_U"][b] = mean([w["tU"] for w in Es])
        stars["T_E_ET3"][b] = mean([w["tE"] for w in Es])
        stars["T_N_U"][b] = mean([w["tU"] for w in Ns])
        stars["T_N_ET3"][b] = mean([w["tE"] for w in Ns])
        stars["UNS_COST"][b] = math.exp(mean(
            [math.log(w["tE"]) - math.log(w["tU"]) for w in Ns]))
        stars["SET_COST"][b] = math.exp(mean(
            [math.log(w["tE"]) - math.log(w["tU"]) for w in Es]))
        stars["UNS_COST_R"][b] = math.exp(mean(
            [math.log(w["qE"]) - math.log(w["qU"]) for w in Ns]))
        stars["SET_COST_R"][b] = math.exp(mean(
            [math.log(w["qE"]) - math.log(w["qU"]) for w in Es]))
        rs = [r for (g, w) in
              [(w["g"], w["w"]) for w in Es] for r in e_rows_by_w[(g, w)]]
        stars["CONF_E_ET3"][b] = (sum(1.0 for r in rs
                                      if r["cls"] == "CONFLICT") / len(rs))
    return {k: (float(np.quantile(v, 0.025)),
                float(np.quantile(v, 0.975))) for k, v in stars.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemo")
    a = ap.parse_args()
    model = a.model
    outdir = XFAM / "derive_partB_B"
    outdir.mkdir(parents=True, exist_ok=True)
    pred_file, pred_expected = PREDS[model]
    suffix = "" if model == "nemo" else "_" + model
    pred = json.load(open(XFAM / pred_file))
    pred_sha = hashlib.sha256(
        open(XFAM / pred_file, "rb").read()).hexdigest()
    s1 = stage1_recompute(XFAM / "sup" / "pulled" / model / "main")
    pm = pred["models"][model]
    s1_ok = (s1["check_acc_E"] == pm["check_acc_settleable"]
             and s1["check_acc_N"] == pm["check_acc_unsettleable"]
             and s1["ratio"] == pm["cost_ratio_N_over_E"]
             and s1["verdict"] == pm["verdict"])
    rows_path = XFAM / ("out_" + model) / "rows.jsonl"
    header = json.load(open(XFAM / ("out_" + model) / "header.json"))
    tasks = {}
    for line in open(TASKS / "xfam_held_all.jsonl"):
        line = line.strip()
        if line:
            r = json.loads(line)
            tasks[r["key"]] = r
    splits = json.load(open(TASKS / "splits.json"))
    prepped, cap, is_gpt = grade_stage2(rows_path, header)
    heldW = {g + ":" + tasks[k]["doc"] for k, r in tasks.items()
             for g in [r["meta"]["generator"]]
             if r["meta"]["stratum"] == "E"}
    heldN = {g + ":" + tasks[k]["doc"] for k, r in tasks.items()
             for g in [r["meta"]["generator"]]
             if r["meta"]["stratum"] == "N"}
    cal = {}
    for line in open(TASKS / "xfam_calib_all.jsonl"):
        r = json.loads(line)
        m = r["meta"]
        cal.setdefault(m["stratum"], set()).add(
            m["generator"] + ":" + r["doc"])
    Ew, Nw = assemble(prepped)
    E, N = world_stats(Ew, Nw)
    pt = points(E, N, prepped)
    ci = bootstrap(E, N)
    from collections import Counter
    armstrat = Counter((r["arm"], r["stratum"], r["rep"]) for r in prepped)
    capped = sum(1 for r in prepped if r["cap"])
    capped_es = sum(1 for r in prepped
                   if r["cap"] and (r["arm"], r["stratum"]) == ("ET-3", "E"))
    classes = Counter((r["arm"], r["stratum"], r["cls"]) for r in prepped)
    pred_correct = (pt["OBS"] == pm["verdict"])
    n_map = {"FAIL_U": len(E), "FAIL_ET3": len(E),
             "FAIL_DIFF": len(E), "CONF_N_U": len(N),
             "CONF_N_ET3": len(N), "CONF_E_ET3": pt["nE_rows"],
             "T_E_U": len(E), "T_E_ET3": len(E), "T_N_U": len(N),
             "T_N_ET3": len(N), "UNS_COST": len(N),
             "SET_COST": len(E), "UNS_COST_R": len(N),
             "SET_COST_R": len(E), "P_STAR": len(E) + len(N),
             "P_ACC": len(E) + len(N), "OBS": len(E) + len(N),
             "PRED_CORRECT": len(E) + len(N)}
    ordered = ["FAIL_U", "FAIL_ET3", "FAIL_DIFF", "CONF_N_U",
               "CONF_N_ET3", "CONF_E_ET3", "T_E_U", "T_E_ET3",
               "T_N_U", "T_N_ET3", "UNS_COST", "SET_COST",
               "UNS_COST_R", "SET_COST_R", "P_STAR", "P_ACC",
               "OBS", "PRED_CORRECT"]
    for g in ("G1", "G2", "G3"):
        ordered += ["UNS_COST_%s" % g, "FAIL_DIFF_%s" % g]
        n_map["UNS_COST_%s" % g] = pt["by_g"][g]["nN"]
        n_map["FAIL_DIFF_%s" % g] = pt["by_g"][g]["nE"]
    with open(outdir / ("partB_B%s.csv" % suffix), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "estimand", "est", "lo", "hi", "n"])
        for est in ordered:
            if est.startswith("UNS_COST_G") or est.startswith("FAIL_DIFF_G"):
                g = est.split("_")[-1]
                v = (pt["by_g"][g]["uns"] if est.startswith("UNS")
                     else pt["by_g"][g]["fail_diff"])
                w.writerow([model, est, repr(v), "", "", n_map[est]])
            elif est in ("OBS", "PRED_CORRECT", "P_STAR", "P_ACC"):
                if est == "OBS":
                    v = pt["OBS"]
                elif est == "PRED_CORRECT":
                    v = "TRUE" if pred_correct else "FALSE"
                else:
                    v = pt[est]
                w.writerow([model, est, v, "", "", n_map[est]])
            else:
                v = pt[est]
                if isinstance(v, str):
                    w.writerow([model, est, v, "", "", n_map[est]])
                else:
                    lo, hi = ci[est]
                    w.writerow([model, est, repr(v), repr(lo), repr(hi),
                                n_map[est]])
    s2_evidence = "Operational timing records excluded from anonymous release"
    s2_later = None
    segments = []
    checks = {
        "model": model,
        "spec": "notes/S562_XFAM_PARTB_DERIVE_BRIEF_2026-11-12.md",
        "spec_sha256": SPEC_SHA256,
        "prediction_file": pred_file,
        "prediction_sha256": pred_sha,
        "prediction_sha256_match": pred_sha == pred_expected,
        "prediction_utc": pred.get("utc"),
        "stage2_earliest_evidence_utc": s2_evidence,
        "stage2_later_than_prediction": s2_later,
        "stage2_segments": segments,
        "held_match_splits": (heldW == set(splits["held_worlds"])
                              and heldN == set(splits["held_N"])),
        "calib_disjoint_held": (
            len(cal.get("E", set()) & heldW) == 0
            and len(cal.get("N", set()) & heldN) == 0),
        "n_rows": len(prepped),
        "n_unique_key_rep": len(set((r["key"], r["rep"])
                                    for r in prepped)),
        "arm_stratum_rep": {"|".join(map(str, k)): v
                            for k, v in sorted(armstrat.items())},
        "capped_total": capped, "capped_ET3_E": capped_es, "cap": cap,
        "class_counts": {"|".join(map(str, k)): v
                         for k, v in sorted(classes.items())},
        "stage1_recompute": s1,
        "stage1_match_prediction": s1_ok,
        "bootstrap": {"method": "stratified world-cluster within "
                      "generator, simple mean over resampled worlds",
                      "B": BOOT_B, "seed": BOOT_SEED, "ci": "percentile "
                      "2.5/97.5"},
        "obs": pt["OBS"], "frozen_verdict": pm["verdict"],
        "pred_correct": pred_correct,
    }
    with open(outdir / ("checks_B%s.json" % suffix), "w") as f:
        json.dump(checks, f, indent=1)
        f.write("\n")
    print(json.dumps({"stage1": s1, "match": s1_ok, "obs": pt["OBS"],
                      "verdict": pm["verdict"]}, indent=1))


if __name__ == "__main__":
    main()
