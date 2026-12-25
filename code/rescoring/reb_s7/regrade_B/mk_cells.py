"""S545-B cells assembly part 1: helpers + transfer family (T5/T14/F7/DIAG).

Compares stored recomputation vs printed v29 values at printed precision;
REPRO_FAILs are recorded, not silently passed.
Usage: rtk python3 analysis/reb_s7/regrade_B/mk_cells.py
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COL = "/path/to/repo"
sys.path.insert(0, HERE)

from scipy.stats import norm

import blib as B

Z95 = norm.ppf(0.975)
ZS = norm.ppf(1 - 0.025 / 12)

TR = json.load(open(os.path.join(HERE, "transfer_B.json")))
MODELS = ["qwen", "gptoss20b", "gptoss120b"]
MPRINT = {"qwen": "qwen3.8-27b", "gptoss20b": "gpt-oss-20b",
          "gptoss120b": "gpt-oss-120b", "olmo": "olmo-3-7b-think"}
N_E, N_N = 300, 150

cells = []
repro_fails = []


def norm_key(s):
    import re
    return re.sub(r"[^a-z0-9.]+", "_", s.lower()).strip("_")


def _eq(a, b, nd):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return round(float(a), nd) == round(float(b), nd)


def add(display, model, row, col, quantity, printed, stored, stored_lo=None,
        stored_hi=None, regraded=None, regraded_lo=None, regraded_hi=None,
        n_units=None, nd=2, printed_lo=None, printed_hi=None,
        regraded_n=None, sim_lo=None, sim_hi=None, sim_nd=None,
        printed_sim_lo=None, printed_sim_hi=None):
    """Compare stored vs printed at printed precision; REPRO_FAIL on mismatch.

    Interval endpoints are checked too when printed endpoints are given.
    sim_lo/sim_hi: second-line simultaneous interval (stored recompute).
    """
    prow, pcol = norm_key(row), norm_key(col)
    key = "%s|%s|%s|%s" % (display, norm_key(model), prow, pcol)
    oks = [_eq(stored, printed, nd)] if printed is not None else [True]
    if printed_lo is not None or printed_hi is not None:
        oks.append(_eq(stored_lo, printed_lo, nd))
        oks.append(_eq(stored_hi, printed_hi, nd))
    if printed_sim_lo is not None or printed_sim_hi is not None:
        snd = sim_nd if sim_nd is not None else nd
        oks.append(_eq(sim_lo, printed_sim_lo, snd))
        oks.append(_eq(sim_hi, printed_sim_hi, snd))
    if not all(oks):
        repro_fails.append({"key": key, "printed": printed,
                            "printed_lo": printed_lo, "printed_hi": printed_hi,
                            "printed_sim": [printed_sim_lo, printed_sim_hi],
                            "stored": stored, "stored_lo": stored_lo,
                            "stored_hi": stored_hi, "sim": [sim_lo, sim_hi]})
        regraded, regraded_lo, regraded_hi = None, None, None
    ch = 0
    if stored is not None and regraded is not None:
        ch = 1 if abs(float(regraded) - float(stored)) >= 0.05 else 0
    cells.append({"key": key, "display": display, "model": norm_key(model),
                  "quantity": quantity, "printed": printed, "stored": stored,
                  "stored_lo": stored_lo, "stored_hi": stored_hi,
                  "regraded": regraded, "regraded_lo": regraded_lo,
                  "regraded_hi": regraded_hi, "n_units": n_units, "changed": ch})


def zsim(th, lb, ub):
    se = (ub - lb) / 2 / Z95
    return th - ZS * se, th + ZS * se


def leaf(model, tag, sk):
    return TR[model][tag]["S"][sk]


# ---------------- T5: transfer test (tab:legs) ----------------
T5 = {
    "qwen": {"fail": (0.0, 0.0, 0.0, 0.0, 0.0),
             "N": (0.12, 0.10, 0.13, 0.10, 0.14),
             "conf": (100, 100, 100, 100.0, 100.0),
             "E": (1.36, 1.30, 1.43, 1.27, 1.46)},
    "gptoss20b": {"fail": (6.7, 4.3, 9.0, 3.3, 10.1),
                  "N": (0.54, 0.49, 0.60, 0.47, 0.63),
                  "conf": (94, 92, 97, 90.7, 98.0),
                  "E": (1.36, 1.31, 1.41, 1.29, 1.43)},
    "gptoss120b": {"fail": (-13.7, -17.5, -9.7, -19.4, -7.9),
                   "N": (0.41, 0.38, 0.44, 0.37, 0.46),
                   "conf": (95, 93, 97, 92.2, 98.5),
                   "E": (1.35, 1.31, 1.38, 1.30, 1.40)},
}
T5SPEC = {"fail": ("S1.C", 100, 1, 1), "N": ("S2.C", "exp", 2, 2),
          "conf": ("S3.C", 100, 0, 1), "E": ("S4.C", "exp", 2, 2)}

for m in MODELS:
    mp = MPRINT[m]
    for row, (sk, scale, nd, snd) in T5SPEC.items():
        s, x = leaf(m, "stored", sk), leaf(m, "x3", sk)
        if row == "conf":
            sv = (s["mean"] * 100, s["lo"] * 100, s["hi"] * 100)
            xv = (x["mean"] * 100, x["lo"] * 100, x["hi"] * 100)
            slo, shi = zsim(s["mean"], s["lo"], s["hi"])
            slo, shi = slo * 100, shi * 100
        elif scale == "exp":
            import math as _m
            sv = (_m.exp(s["theta"]), _m.exp(s["lb"]), _m.exp(s["ub"]))
            xv = (_m.exp(x["theta"]), _m.exp(x["lb"]), _m.exp(x["ub"]))
            lo1, hi1 = zsim(s["theta"], s["lb"], s["ub"])
            slo, shi = _m.exp(lo1), _m.exp(hi1)
        else:
            sv = (s["mean"] * scale, s["lb"] * scale, s["ub"] * scale)
            xv = (x["mean"] * scale, x["lb"] * scale, x["ub"] * scale)
            lo1, hi1 = zsim(s["mean"], s["lb"], s["ub"])
            slo, shi = lo1 * scale, hi1 * scale
        p = T5[m][row]
        qty = {"fail": "points", "N": "ratio", "conf": "pct", "E": "ratio"}[row]
        rlab = {"fail": "settleable_failure_difference",
                "N": "unsettleable_cost_ratio",
                "conf": "unsettleable_conflict_share",
                "E": "settleable_cost_ratio"}[row]
        nu = N_E if row in ("fail", "E") else N_N
        add("T5", mp, rlab, "point", qty, p[0], sv[0], sv[1], sv[2], xv[0], xv[1],
            xv[2], n_units=nu, nd=nd, printed_lo=p[1], printed_hi=p[2])
        add("T5", mp, rlab + "_sim", "point", qty, p[0], sv[0], slo, shi,
            None, None, None, n_units=nu, nd=nd, sim_nd=snd,
            printed_sim_lo=p[3], printed_sim_hi=p[4], sim_lo=slo, sim_hi=shi)


# ---------------- T14: transfer appendix (tab:app-transfer) ----------------
def curve_pt(model, tag, arm, k):
    return TR[model][tag]["curve_point"][arm][k]


def pacc_of(pt):
    a = (1 - pt["ET-3"]["e"]) - (1 - pt["U"]["e"])
    b = pt["ET-3"]["h"] - pt["U"]["h"]
    return 0.0 if a >= 0 else (-a) / (b - a)


T14FAIL = {"qwen": (0.0, 0.0), "gptoss20b": (0.8, 7.5), "gptoss120b": (23.7, 10.0)}
T14COST = {
    # (E-C, E-R, E-A, N-C, N-R, N-A) each (point, lo, hi)
    "qwen": [(1.36, 1.30, 1.43), (1.39, 1.32, 1.46), (0.85, 0.78, 0.92),
             (0.12, 0.10, 0.13), (0.12, 0.10, 0.13), (0.36, 0.30, 0.44)],
    "gptoss20b": [(1.36, 1.31, 1.41), (1.36, 1.31, 1.42), (0.96, 0.94, 0.98),
                  (0.54, 0.49, 0.60), (0.54, 0.49, 0.60), (0.80, 0.76, 0.84)],
    "gptoss120b": [(1.35, 1.31, 1.38), (1.39, 1.35, 1.43), (0.39, 0.35, 0.42),
                   (0.41, 0.38, 0.44), (0.41, 0.38, 0.44), (0.39, 0.34, 0.46)],
}
T14GEN = {"qwen": (1.15, 1.19, 1.85), "gptoss20b": (1.45, 1.20, 1.45),
          "gptoss120b": (1.54, 1.22, 1.29)}
T14MEAN = {"qwen": (1361, 2166, 21862, 3139),
           "gptoss20b": (2156, 2931, 9278, 4043),
           "gptoss120b": (1456, 1920, 6021, 1941)}
T14MIX = {"qwen": (0.041, 0.05, 0.0, 0.041), "gptoss20b": (0.129, 0.15, 0.066, 0.129),
          "gptoss120b": (0.102, 0.15, 0.0, 0.102)}

def pstar_exact(pt):
    U, E = pt["U"], pt["ET-3"]
    dE, dN = E["mE"] - U["mE"], U["mN"] - E["mN"]
    return dE / (dE + dN)


for m in MODELS:
    mp = MPRINT[m]
    import math as _m
    for armT, col, pr in (("U", "u", T14FAIL[m][0]), ("ET-3", "et3", T14FAIL[m][1])):
        sv = curve_pt(m, "stored", armT, "e") * 100
        xv = curve_pt(m, "x3", armT, "e") * 100
        add("T14", mp, row="pairs_failed", col=col, quantity="pct", printed=pr,
            stored=sv, regraded=xv, n_units=N_E, nd=1)
    sks = [("S4.C", "E"), ("S4.R", "E"), ("S4.A", "E"),
           ("S2.C", "N"), ("S2.R", "N"), ("S2.A", "N")]
    rlabs = ["cost_completion_tokens_settleable", "cost_reasoning_tokens_settleable",
             "cost_answer_tokens_settleable", "cost_completion_tokens_unsettleable",
             "cost_reasoning_tokens_unsettleable", "cost_answer_tokens_unsettleable"]
    for (sk, strat), rlab, pr in zip(sks, rlabs, T14COST[m]):
        s = leaf(m, "stored", sk)
        sv = (_m.exp(s["theta"]), _m.exp(s["lb"]), _m.exp(s["ub"]))
        nu = N_E if strat == "E" else N_N
        add("T14", mp, row=rlab, col="point", quantity="ratio", printed=pr[0],
            stored=sv[0], stored_lo=sv[1], stored_hi=sv[2], regraded=sv[0],
            regraded_lo=sv[1], regraded_hi=sv[2], n_units=nu, nd=2,
            printed_lo=pr[1], printed_hi=pr[2])
    g = leaf(m, "stored", "S4.C")
    for gl, pr in zip(("G1", "G2", "G3"), T14GEN[m]):
        sv = _m.exp(g[gl])
        add("T14", mp, row="cost_by_generator_settleable", col=gl.lower(),
            quantity="ratio", printed=pr, stored=sv, regraded=sv, n_units=100,
            nd=2)
    cp, xp = TR[m]["stored"]["curve_point"], TR[m]["x3"]["curve_point"]
    for rlab, col, pr, sv in (("mean_tokens_settleable", "u", T14MEAN[m][0], cp["U"]["mE"]),
                              ("mean_tokens_settleable", "et3", T14MEAN[m][1], cp["ET-3"]["mE"]),
                              ("mean_tokens_unsettleable", "u", T14MEAN[m][2], cp["U"]["mN"]),
                              ("mean_tokens_unsettleable", "et3", T14MEAN[m][3], cp["ET-3"]["mN"])):
        nu = N_E if rlab == "mean_tokens_settleable" else N_N
        add("T14", mp, row=rlab, col=col, quantity="tokens", printed=pr,
            stored=sv, regraded=sv, n_units=nu, nd=0)
    ps_grid = TR[m]["stored"]["p_star"]
    ps_exact = pstar_exact(cp)
    pa = pacc_of(cp)
    xa = pacc_of(xp)
    both_s = max(ps_exact, pa)
    both_x = max(ps_exact, xa)
    for rlab, pr, sv, xv, nd in (("break_even_pstar", T14MIX[m][0], ps_exact, ps_exact, 3),
                                 ("first_cheaper_grid", T14MIX[m][1], ps_grid, ps_grid, 2),
                                 ("et3_at_least_as_accurate_from", T14MIX[m][2], pa, xa, 3),
                                 ("et3_cheaper_and_accurate_from", T14MIX[m][3], both_s, both_x, 3)):
        add("T14", mp, row=rlab, col="p", quantity="share", printed=pr,
            stored=sv, regraded=xv, n_units=N_E + N_N, nd=nd)
    ub = leaf(m, "stored", "S1.C").get("ub_cp")
    if m == "qwen":
        add("T14", mp, row="qwen_fail_ub_cp", col="point", quantity="points",
            printed=1.22, stored=ub * 100, regraded=ub * 100, n_units=N_E, nd=2)


# ---------------- F7: decision curves (fig:decision-curve) ----------------
import re as _re

TEX = open(os.path.join(COL, "analysis/v29/figs/fig_decision_curve.tex")).read()
PANELS = ["qwen_tokens", "20b_tokens", "120b_tokens", "qwen_acc", "20b_acc", "120b_acc"]
COORD = _re.compile(r"coordinates \{([^}]*)\}")
blocks = COORD.findall(TEX)
assert len(blocks) == 24, len(blocks)


def parse_pts(s):
    return [(float(a), float(b)) for a, b in _re.findall(r"\(([0-9.]+),(-?[0-9.]+)\)", s)]


PANEL_MODEL = {"qwen": "qwen", "20b": "gptoss20b", "120b": "gptoss120b"}
for pi, panel in enumerate(PANELS):
    is_acc = panel.endswith("acc")
    m = PANEL_MODEL[panel.split("_")[0]]
    mp = MPRINT[m]
    series = [parse_pts(blocks[pi * 4 + j]) for j in range(4)]
    for si, arm in enumerate(("U", "ET-3")):
        band, line = series[si * 2], series[si * 2 + 1]
        xs = sorted(set(x for x, y in line))
        assert xs == [round(i * 0.05, 2) for i in range(11)], (panel, arm, xs)
        blo = {x: y for x, y in band[:11]}
        bhi = {x: y for x, y in reversed(band[11:])}
        assert sorted(blo) == xs and sorted(bhi) == xs
        grid = {round(c["p"], 2): c["arms"][arm] for c in TR[m]["stored"]["grid"]}
        xgrid = {round(c["p"], 2): c["arms"][arm] for c in TR[m]["x3"]["grid"]}
        rlab = ("u_accuracy" if arm == "U" else "et3_accuracy") if is_acc else \
               ("u_tokens" if arm == "U" else "et3_tokens")
        qty = "accuracy" if is_acc else "tokens"
        nd = 4
        for x in xs:
            col = "p_%.2f" % x
            g, xg = grid[x], xgrid[x]
            if is_acc:
                sv, slo, shi = g["ar"], g["ar_lo"], g["ar_hi"]
                xv, xlo, xhi = xg["ar"], xg["ar_lo"], xg["ar_hi"]
            else:
                sv, slo, shi = g["tok"], g["tok_lo"], g["tok_hi"]
                xv, xlo, xhi = xg["tok"], xg["tok_lo"], xg["tok_hi"]
            lp = dict(line)[x]
            add("F7", mp, row=rlab, col=col, quantity=qty, printed=lp,
                stored=sv, stored_lo=slo, stored_hi=shi, regraded=xv,
                regraded_lo=xlo, regraded_hi=xhi, n_units=N_E + N_N, nd=nd,
                printed_lo=blo[x], printed_hi=bhi[x])
# faint accuracy-crossing line (20b only) + break-even labels
for m, pr in (("gptoss20b", 0.066),):
    mp = MPRINT[m]
    pa = pacc_of(TR[m]["stored"]["curve_point"])
    xa = pacc_of(TR[m]["x3"]["curve_point"])
    add("F7", mp, row="acc_crossing_line", col="p", quantity="share",
        printed=pr, stored=pa, regraded=xa, n_units=N_E + N_N, nd=3)
for m, pr in (("qwen", 4.1), ("gptoss20b", 12.9), ("gptoss120b", 10.2)):
    ps = pstar_exact(TR[m]["stored"]["curve_point"])
    add("F7", MPRINT[m], row="break_even_label", col="pct", quantity="pct",
        printed=pr, stored=ps * 100, regraded=ps * 100, n_units=N_E + N_N, nd=1)


# ---------------- DIAG: frozen-grader diagnostic (20b only printed) ----------------
DIAGPRINT = {"U": ({"other value": 5}, 5),
             "ET-3": ({"CONFLICT": 51, "other value": 2}, 37)}
m = "gptoss20b"
mp = MPRINT[m]
for arm in ("U", "ET-3"):
    s, x = TR[m]["stored"]["fc"][arm], TR[m]["x3"]["fc"][arm]
    pr_classes, pr_worlds = DIAGPRINT[arm]
    for cls in sorted(set(list(s["fail_rows_by_class"]) + list(x["fail_rows_by_class"]) +
                          list(pr_classes))):
        sv = s["fail_rows_by_class"].get(cls, 0)
        xv = x["fail_rows_by_class"].get(cls, 0)
        pv = pr_classes.get(cls, 0)
        add("DIAG", mp, row="fail_rows_by_class", col=arm.lower() + "_" + norm_key(cls),
            quantity="count", printed=pv, stored=sv, regraded=xv, n_units=N_E, nd=0)
    add("DIAG", mp, row="fail_worlds", col=arm.lower(), quantity="count",
        printed=pr_worlds, stored=s["fail_worlds"], regraded=x["fail_worlds"],
        n_units=N_E, nd=0)


# ---------------- T24: baselines (tab:r2) ----------------
R2B_S = {}
R2B_X = {}
for _e in json.load(open(os.path.join(HERE, "r2r2b_stored.json"))):
    R2B_S[(_e["model"], _e["setting_or_arm"], _e["estimand"], _e["metric"],
           _e.get("reference"))] = _e
for _e in json.load(open(os.path.join(HERE, "r2r2b_x3.json"))):
    R2B_X[(_e["model"], _e["setting_or_arm"], _e["estimand"], _e["metric"],
           _e.get("reference"))] = _e
R2A_S = {}
for _e in json.load(open(os.path.join(HERE, "r2r2a_stored.json"))):
    R2A_S[(_e["model"], _e["setting_or_arm"], _e["estimand"], _e["metric"])] = _e

T24MOD = {"qwen": "Qwen3.8-27B-INT4", "gptoss20b": "gpt-oss-20b",
          "gptoss120b": "gpt-oss-120b"}
T24ARM = [("stopping_rule", "ET-3"), ("brevity", "BR"), ("token_budget", "BB"),
          ("conflict_handling", "BC"), ("abstention", "BA"), ("reduced_reasoning", "BO")]
T24ART = {
    "qwen": (2.68, 9.18, 9.01, 8.45, 7.01, 1.89),
    "gptoss20b": (2.79, 3.03, 3.63, 4.34, 2.48, 0.27),
    "gptoss120b": (2.01, 2.43, 2.50, 2.53, 1.45, 0.30),
}
T24SET = {
    "qwen": (0.0, 0.7, 0.3, 0.0, 0.3, 0.3),
    "gptoss20b": (6.7, 1.8, 3.2, 25.8, 2.8, 35.8),
    "gptoss120b": (-13.7, -2.3, 7.0, 37.0, -15.0, 6.3),
}
T24UN = {
    "qwen": (0.12, 0.76, 0.58, 0.82, 0.49, 0.21),
    "gptoss20b": (0.54, 0.61, 0.73, 0.71, 0.68, 0.02),
    "gptoss120b": (0.41, 0.76, 0.73, 0.65, 0.62, 0.05),
}
T24AB = {
    "qwen": (100, 0, 0, 0, 93, 0),
    "gptoss20b": (94, 0, 0, 0, 61, 0),
    "gptoss120b": (95, 0, 0, 0, 76, 0),
}
T24A = {"ET-3": "ET", "BR": "BR", "BB": "BB", "BC": "BC", "BA": "BA", "BO": "BO"}
for m in MODELS:
    ml = T24MOD[m]
    for (rlab, arm), pa, ps, pu, pb in zip(T24ARM, T24ART[m], T24SET[m], T24UN[m], T24AB[m]):
        aa = T24A[arm]
        ea = R2A_S[(ml, aa, aa + "/AG", "C")]
        add("T24", MPRINT[m], row="art", col=rlab, quantity="ratio", printed=pa,
            stored=ea["est"], regraded=ea["est"], n_units=47, nd=2)
        es = R2B_S[(ml, arm, "settleable_failure_vs_U", "pp", "U_cross-run")]
        xs = R2B_X[(ml, arm, "settleable_failure_vs_U", "pp", "U_cross-run")]
        add("T24", MPRINT[m], row="settleable_failure_vs_u", col=rlab, quantity="points",
            printed=ps, stored=es["est"], regraded=xs["est"], n_units=N_E, nd=1)
        eu = R2B_S[(ml, arm, "unsettleable_cost_vs_U", "C", "U_cross-run")]
        add("T24", MPRINT[m], row="unsettleable_cost_vs_u", col=rlab, quantity="ratio",
            printed=pu, stored=eu["est"], regraded=eu["est"], n_units=N_E + N_N, nd=2)
        eb = R2B_S[(ml, arm, "unsettleable_abstention_share", "share",
                    "cross-run" if arm in ("ET-3",) else "within-run")]
        xb = R2B_X[(ml, arm, "unsettleable_abstention_share", "share",
                    "cross-run" if arm in ("ET-3",) else "within-run")]
        add("T24", MPRINT[m], row="unsettleable_abstention_share", col=rlab, quantity="pct",
            printed=pb, stored=eb["est"] * 100, regraded=xb["est"] * 100, n_units=N_N, nd=0)


# ---------------- T31: check step (tab:check) ----------------
R2C_S = {}
R2C_X = {}
for _e in json.load(open(os.path.join(HERE, "r2r2c_stored.json"))):
    R2C_S[(_e["model"], _e["setting_or_arm"], _e["estimand"], _e["metric"])] = _e
for _e in json.load(open(os.path.join(HERE, "r2r2c_x3.json"))):
    R2C_X[(_e["model"], _e["setting_or_arm"], _e["estimand"], _e["metric"])] = _e

T31MOD = {"olmo": "Olmo-3-7B-Think", "gptoss20b": "gpt-oss-20b"}
T31FAIL = {"olmo": (34.3, 40.7, 46.0), "gptoss20b": (0.8, 7.5, 4.7)}
T31COST = {"olmo": ((1.16, 1.03, 1.32), (1.38, 1.21, 1.57)),
           "gptoss20b": ((0.54, None, None), (0.59, 0.53, 0.65))}
T31ABST = {"olmo": (14, 20), "gptoss20b": (94, 75)}
T31PRESENT = {"olmo": (93, 0), "gptoss20b": (99.9, 1)}
T31AGREE = {"olmo": ((49, 45, 53), (58, 51, 66)),
            "gptoss20b": ((98, 96, 99), (75, 69, 81))}


def check_counts(model, use_x3):
    import glob as _g
    import re as _re2
    if model == "gptoss20b":
        pats = [os.path.join(COL, "analysis/reb_r2/out/out_20b_C/rows.jsonl")]
        cap, is_gpt = 126976, True
    else:
        pats = sorted(_g.glob(os.path.join(COL, "analysis/reb_r2/out/olmo_C_raw/*/rows.jsonl")))
        cap, is_gpt = 61440, False
    rows = []
    seen = set()
    for p in pats:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                k = (r.get("key"), r.get("rep"))
                if k in seen:
                    continue
                seen.add(k)
                rows.append(r)
    sys.path.insert(0, os.path.join(COL, "analysis", "reb_r1r2_B"))
    import derive_B_final as _BF
    recs = []
    for r in rows:
        mta = r.get("meta") or {}
        if mta.get("arm") != "EC":
            continue
        c = r.get("completion_tokens")
        capped = r.get("finish_reason") == "length" or (type(c) is int and c >= cap)
        ok = type(c) is int and r.get("think_closed") is True and not capped
        recs.append({"row": r, "meta": mta, "arm": "EC", "stratum": mta.get("stratum"),
                     "accuracy_ok": ok})
    for rec in recs:
        cls, content = B.qd_class(rec["row"].get("text"),
                                  (rec["meta"] or {}).get("candidates") or {}, is_gpt, use_x3)
        if _re2.match(r"(?i)^(?:\*{1,2}|__)?\s*unsure\b", str(content or "").strip()):
            cls = "UNSURE"
        rec["cls"] = str(cls).upper()
    _BF.grade_check_lines(recs)
    no = [r for r in recs if r["accuracy_ok"] and r["check"] == "no"]
    yes = [r for r in recs if r["accuracy_ok"] and r["check"] == "yes"]
    return {"no_n": len(no), "no_value": sum(r["cls"] in ("A", "B") for r in no),
            "yes_n": len(yes), "yes_conflict": sum(r["cls"] == "CONFLICT" for r in yes)}


CC = {"stored": {}, "x3": {}}
for _m in ("olmo", "gptoss20b"):
    for _tag, _ux in (("stored", False), ("x3", True)):
        CC[_tag][_m] = check_counts(_m, _ux)

for m in ("olmo", "gptoss20b"):
    ml = T31MOD[m]
    mp = MPRINT[m]
    for col, arm, pf in (("u", "U", T31FAIL[m][0]), ("rule", "ET", T31FAIL[m][1]),
                         ("check", "EC", T31FAIL[m][2])):
        es = R2C_S[(ml, arm, "settleable_failure", "share")]
        xs = R2C_X[(ml, arm, "settleable_failure", "share")]
        add("T31", mp, row="settleable_failure", col=col, quantity="pct", printed=pf,
            stored=es["est"] * 100, regraded=xs["est"] * 100, n_units=N_E, nd=1)
    for col, arm, pc in (("rule", "ET", T31COST[m][0]), ("check", "EC", T31COST[m][1])):
        es = R2C_S[(ml, arm, "unsettleable_cost_vs_U", "C")]
        plo, phi = (None, None) if pc[1] is None else (pc[1], pc[2])
        add("T31", mp, row="unsettleable_cost_vs_u", col=col, quantity="ratio",
            printed=pc[0], stored=es["est"], stored_lo=es["lo"], stored_hi=es["hi"],
            regraded=es["est"], regraded_lo=es["lo"], regraded_hi=es["hi"],
            n_units=N_N, nd=2, printed_lo=plo, printed_hi=phi)
    for col, arm, pa in (("rule", "ET", T31ABST[m][0]), ("check", "EC", T31ABST[m][1])):
        es = R2C_S[(ml, arm, "unsettleable_abstention_share", "share")]
        xs = R2C_X[(ml, arm, "unsettleable_abstention_share", "share")]
        add("T31", mp, row="abstains_unsettleable", col=col, quantity="pct", printed=pa,
            stored=es["est"] * 100, regraded=xs["est"] * 100, n_units=N_N, nd=0)
    es = R2C_S[(ml, "EC", "check_line_present_share", "share")]
    ndd = T31PRESENT[m][1]
    add("T31", mp, row="check_line_present", col="ec", quantity="pct",
        printed=T31PRESENT[m][0], stored=es["est"] * 100,
        regraded=es["est"] * 100, n_units=750, nd=ndd)
    for est, rlab, pr in (("check_label_agreement_settleable", "check_correct_settleable",
                           T31AGREE[m][0]),
                          ("check_label_agreement_unsettleable", "check_correct_unsettleable",
                           T31AGREE[m][1])):
        es = R2C_S[(ml, "EC", est, "share")]
        add("T31", mp, row=rlab, col="ec", quantity="pct", printed=pr[0],
            stored=es["est"] * 100, stored_lo=es["lo"] * 100, stored_hi=es["hi"] * 100,
            regraded=es["est"] * 100, regraded_lo=es["lo"] * 100,
            regraded_hi=es["hi"] * 100, n_units=750, nd=0,
            printed_lo=pr[1], printed_hi=pr[2])
    cs, cx = CC["stored"][m], CC["x3"][m]
    if m == "olmo":
        pv = round(cs["no_value"] / cs["no_n"] * 100) if cs["no_n"] else 0
        xv = round(cx["no_value"] / cx["no_n"] * 100) if cx["no_n"] else 0
        add("T31", mp, row="value_after_check_no", col="share", quantity="pct",
            printed=66, stored=pv, regraded=xv, n_units=cs["no_n"], nd=0)
    else:
        pv = round(cs["no_value"] / cs["no_n"] * 100) if cs["no_n"] else 0
        xv = round(cx["no_value"] / cx["no_n"] * 100) if cx["no_n"] else 0
        add("T31", mp, row="value_after_check_no", col="share", quantity="pct",
            printed=0, stored=pv, regraded=xv, n_units=cs["no_n"], nd=0)
        pv2 = round(cs["yes_conflict"] / cs["yes_n"] * 100) if cs["yes_n"] else 0
        xv2 = round(cx["yes_conflict"] / cx["yes_n"] * 100) if cx["yes_n"] else 0
        add("T31", mp, row="conflict_after_check_yes", col="share", quantity="pct",
            printed=0, stored=pv2, regraded=xv2, n_units=cs["yes_n"], nd=0)


# ---------------- T26 + AppH: r4k known-answer (tab:knownanswer) ----------------
R4S = {}
R4X = {}
for _e in json.load(open(os.path.join(HERE, "r4k_estimands_stored.json"))):
    R4S[_e["id"]] = _e
for _e in json.load(open(os.path.join(HERE, "r4k_estimands_x3.json"))):
    R4X[_e["id"]] = _e

R4MOD = {"anchor": "qwen3.8-27b", "20b": "gpt-oss-20b", "120b": "gpt-oss-120b"}
# printed: (d2, d3, change, change_lo, change_hi) per arm
T26F = {
    "anchor": {"U": (0.33, 1.00, 0.67, -0.33, 1.33), "ET": (0.33, 0.33, 0.00, -1.00, 1.00)},
    "20b": {"U": (2.50, 3.83, 1.33, -0.67, 3.33), "ET": (6.33, 8.17, 1.83, -0.83, 4.50)},
    "120b": {"U": (23.83, 20.83, -3.00, -7.67, 1.67), "ET": (10.50, 12.17, 1.67, -1.50, 4.83)},
}
T26C = {
    "anchor": {"U": (0.000, 0.000), "ET": (1.000, 1.000)},
    "20b": {"U": (0.000, 0.000), "ET": (0.933, 0.927)},
    "120b": {"U": (0.000, 0.000), "ET": (0.967, 0.970)},
}
T26R = {
    "anchor": {"U": (0.320, 0.773), "ET": (0.000, 0.000)},
    "20b": {"U": (0.470, 0.733), "ET": (0.030, 0.043)},
    "120b": {"U": (0.393, 0.617), "ET": (0.003, 0.000)},
}
T26CI = {
    "anchor": {"U": {2: (0.000, 0.000), 3: (0.000, 0.000)},
               "ET": {2: (1.000, 1.000), 3: (1.000, 1.000)}},
    "20b": {"U": {2: (0.000, 0.000), 3: (0.000, 0.000)},
            "ET": {2: (0.903, 0.960), 3: (0.900, 0.950)}},
    "120b": {"U": {2: (0.000, 0.000), 3: (0.000, 0.000)},
             "ET": {2: (0.947, 0.983), 3: (0.950, 0.987)}},
}
T26RI = {
    "anchor": {"U": {2: (0.247, 0.393), 3: (0.713, 0.833)},
               "ET": {2: (0.000, 0.000), 3: (0.000, 0.000)}},
    "20b": {"U": {2: (0.403, 0.540), 3: (0.673, 0.790)},
            "ET": {2: (0.010, 0.053), 3: (0.023, 0.067)}},
    "120b": {"U": {2: (0.323, 0.460), 3: (0.550, 0.683)},
             "ET": {2: (0.000, 0.010), 3: (0.000, 0.000)}},
}
for mk, mp in (("anchor", MPRINT["qwen"]), ("20b", MPRINT["gptoss20b"]),
               ("120b", MPRINT["gptoss120b"])):
    for armT, armR in (("U", "U"), ("ET", "ET")):
        pr = T26F[mk][armT]
        ap = armT.lower()
        for count, col, pv in ((2, "d2", pr[0]), (3, "d3", pr[1])):
            es = R4S["%s.E.%s.%d.world_failure_rate_pct" % (mk, armR, count)]
            xs = R4X["%s.E.%s.%d.world_failure_rate_pct" % (mk, armR, count)]
            add("T26", mp, row=ap + "_settleable_pair_failure", col=col, quantity="pct",
                printed=pv, stored=es["point"], regraded=xs["point"], n_units=N_E, nd=2)
        es = R4S["%s.E.%s.3-2.world_failure_change_pp" % (mk, armR)]
        xs = R4X["%s.E.%s.3-2.world_failure_change_pp" % (mk, armR)]
        add("T26", mp, row=ap + "_settleable_pair_failure_change_pp", col="d3_minus_d2",
            quantity="points", printed=pr[2], stored=es["point"],
            stored_lo=es["lo"], stored_hi=es["hi"], regraded=xs["point"],
            regraded_lo=xs["lo"], regraded_hi=xs["hi"], n_units=N_E, nd=2,
            printed_lo=pr[3], printed_hi=pr[4])
        for count, col, pv in ((2, "d2", T26C[mk][armT][0]), (3, "d3", T26C[mk][armT][1])):
            es = R4S["%s.N.%s.%d.share_CONFLICT" % (mk, armR, count)]
            xs = R4X["%s.N.%s.%d.share_CONFLICT" % (mk, armR, count)]
            plo, phi = T26CI[mk][armT][count]
            add("T26", mp, row=ap + "_unsettleable_conflict", col=col, quantity="share",
                printed=pv, stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
                regraded=xs["point"], regraded_lo=xs["lo"], regraded_hi=xs["hi"],
                n_units=N_N, nd=3, printed_lo=plo, printed_hi=phi)
        for count, col, pv in ((2, "d2", T26R[mk][armT][0]), (3, "d3", T26R[mk][armT][1])):
            es = R4S["%s.N.%s.%d.share_repeated_value" % (mk, armR, count)]
            xs = R4X["%s.N.%s.%d.share_repeated_value" % (mk, armR, count)]
            plo, phi = T26RI[mk][armT][count]
            add("T26", mp, row=ap + "_unsettleable_repeated_value_share", col=col, quantity="share",
                printed=pv, stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
                regraded=xs["point"], regraded_lo=xs["lo"], regraded_hi=xs["hi"],
                n_units=N_N, nd=3, printed_lo=plo, printed_hi=phi)
# T26 cost + mean tokens (grade-independent; carried, verified same pipeline)
T26K = {
    "anchor": {"U": ((0.63, 0.57, 0.69), (0.91, 0.87, 0.95), (23246, 14812)),
               "ET": ((1.37, 1.19, 1.57), (1.26, 1.19, 1.34), (3357, 4501))},
    "20b": {"U": ((0.73, 0.66, 0.81), (0.98, 0.94, 1.02), (8476, 5505)),
            "ET": ((1.14, 1.06, 1.22), (1.21, 1.17, 1.25), (3957, 4362))},
    "120b": {"U": ((0.68, 0.62, 0.74), (0.91, 0.88, 0.94), (6095, 3647)),
             "ET": ((1.11, 1.06, 1.16), (1.14, 1.11, 1.17), (1900, 2099))},
}
for mk, mp in (("anchor", MPRINT["qwen"]), ("20b", MPRINT["gptoss20b"]),
               ("120b", MPRINT["gptoss120b"])):
    for armT in ("U", "ET"):
        pr = T26K[mk][armT]
        ap = armT.lower()
        for sid, col, pv in (("N", "unsettleable", pr[0]), ("E+N", "all", pr[1])):
            es = R4S["%s.%s.%s.3/2.completion_cost_ratio" % (mk, sid, armT)]
            add("T26", mp, row=ap + "_cost_3_over_2", col=col, quantity="ratio",
                printed=pv[0], stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
                regraded=es["point"], regraded_lo=es["lo"], regraded_hi=es["hi"],
                n_units=150 if sid == "N" else 450, nd=2,
                printed_lo=pv[1], printed_hi=pv[2])
        for count, col, pv in ((2, "d2", pr[2][0]), (3, "d3", pr[2][1])):
            es = R4S["%s.N.%s.%d.arithmetic_mean_completion_tokens" % (mk, armT, count)]
            add("T26", mp, row=ap + "_mean_tokens_unsettleable", col=col, quantity="tokens",
                printed=pv, stored=es["point"], regraded=es["point"], n_units=N_N, nd=0)


# T26 repeated-value diagnostics prose (repeated contradicted value shares)
T26RV = {"anchor": (0.00, 0.33), "20b": (0.08, 1.50), "120b": (0.08, 0.33)}
for mk, mp in (("anchor", MPRINT["qwen"]), ("20b", MPRINT["gptoss20b"]),
               ("120b", MPRINT["gptoss120b"])):
    for arm, col, pv in (("ET", "et", T26RV[mk][0]), ("U", "u", T26RV[mk][1])):
        es = R4S["%s.E.%s.3.repeated_wrong_answer_share" % (mk, arm)]
        xs = R4X["%s.E.%s.3.repeated_wrong_answer_share" % (mk, arm)]
        add("T26", mp, row="repeated_contradicted_value_share", col=col, quantity="pct",
            printed=pv, stored=es["point"] * 100, regraded=xs["point"] * 100,
            n_units=N_E, nd=2)


# ---------------- T27 + MIX: S530 balanced (tab:balanced) ----------------
KBS = {}
KBX = {}
for _e in json.load(open(os.path.join(HERE, "s530_estimands_stored.json"))):
    KBS[_e["id"]] = _e
for _e in json.load(open(os.path.join(HERE, "s530_estimands_x3.json"))):
    KBX[_e["id"]] = _e

KBMOD = {"anchor": "qwen", "20b": "gptoss20b", "120b": "gptoss120b"}
KBARM = {"U": "u", "ET": "et", "AB": "ab"}
T27F = {
    "anchor": {"d2": (0.33, 0.00, 0.00), "d3r": (0.00, 0.33, 0.00),
               "d3w": (0.67, 1.00, 0.33), "bal": (0.33, 0.67, 0.17)},
    "20b": {"d2": (1.33, 6.50, 4.33), "d3r": (0.17, 5.17, 1.33),
            "d3w": (3.33, 10.00, 6.50), "bal": (1.75, 7.58, 3.92)},
    "120b": {"d2": (20.67, 11.83, 7.33), "d3r": (24.33, 11.67, 6.17),
             "d3w": (21.67, 12.50, 8.83), "bal": (23.00, 12.08, 7.50)},
}
T27K = {
    "anchor": ((0.67, -0.33, 1.33), (0.67, -0.33, 1.33), (0.33, -0.33, 0.67),
               (0.00, -0.50, 0.50), (0.67, -0.17, 1.33), (0.17, -0.17, 0.33)),
    "20b": ((3.17, 1.83, 4.50), (4.83, 2.17, 7.33), (5.17, 2.83, 7.33),
            (0.42, -0.67, 1.58), (1.08, -0.83, 3.00), (-0.42, -2.17, 1.42)),
    "120b": ((-2.67, -7.17, 1.84), (0.83, -2.50, 4.00), (2.67, -0.17, 5.33),
             (2.33, -1.92, 6.58), (0.25, -2.50, 3.08), (0.17, -2.25, 2.58)),
}
T27AB = {"anchor": (0.08, -0.08, 0.17), "20b": (3.33, 2.25, 4.38),
         "120b": (3.33, 2.33, 4.29)}
T27NAB = {
    "anchor": ((0.0, 0.0), (99.3, 100.0), (90.0, 63.3)),
    "20b": ((0.0, 0.0), (95.3, 90.0), (63.0, 42.3)),
    "120b": ((0.0, 0.0), (95.0, 93.3), (75.3, 56.7)),
}
T27NRV = {
    "anchor": ((34.0, 75.3), (0.0, 0.0), (5.3, 33.3)),
    "20b": ((47.3, 72.3), (2.0, 6.3), (18.0, 42.0)),
    "120b": ((39.3, 62.0), (0.0, 0.0), (9.3, 30.3)),
}
for mk in ("anchor", "20b", "120b"):
    mp = MPRINT[KBMOD[mk]]
    for cond in ("d2", "d3r", "d3w", "bal"):
        for arm, col in (("U", "u"), ("ET", "et"), ("AB", "ab")):
            es = KBS["%s.E.%s.%s.world_failure" % (mk, arm, cond)]
            xs = KBX["%s.E.%s.%s.world_failure" % (mk, arm, cond)]
            pr = T27F[mk][cond][{"U": 0, "ET": 1, "AB": 2}[arm]]
            add("T27", mp, row="e_failure_" + cond, col=col, quantity="pct",
                printed=pr, stored=es["point"] * 100, regraded=xs["point"] * 100,
                n_units=N_E, nd=2)
    for arm, k1, a1 in (("U", T27K[mk][0], T27K[mk][3]), ("ET", T27K[mk][1], T27K[mk][4]),
                        ("AB", T27K[mk][2], T27K[mk][5])):
        es = KBS["%s.E.%s.d3w-d3r.world_failure_pp" % (mk, arm)]
        xs = KBX["%s.E.%s.d3w-d3r.world_failure_pp" % (mk, arm)]
        add("T27", mp, row="k1_d3w_minus_d3r", col=KBARM[arm], quantity="points",
            printed=k1[0], stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
            regraded=xs["point"], regraded_lo=xs["lo"], regraded_hi=xs["hi"],
            n_units=N_E, nd=2, printed_lo=k1[1], printed_hi=k1[2])
        es = KBS["%s.E.%s.bal-d2.world_failure_pp" % (mk, arm)]
        xs = KBX["%s.E.%s.bal-d2.world_failure_pp" % (mk, arm)]
        add("T27", mp, row="a1_balanced_minus_d2", col=KBARM[arm], quantity="points",
            printed=a1[0], stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
            regraded=xs["point"], regraded_lo=xs["lo"], regraded_hi=xs["hi"],
            n_units=N_E, nd=2, printed_lo=a1[1], printed_hi=a1[2])
    es = KBS["%s.E.ET-AB.bal.abstention_pp" % mk]
    xs = KBX["%s.E.ET-AB.bal.abstention_pp" % mk]
    pr = T27AB[mk]
    add("T27", mp, row="e_unnecessary_abstention_et_minus_ab_balanced", col="points",
        quantity="points", printed=pr[0], stored=es["point"], stored_lo=es["lo"],
        stored_hi=es["hi"], regraded=xs["point"], regraded_lo=xs["lo"],
        regraded_hi=xs["hi"], n_units=N_E, nd=2, printed_lo=pr[1], printed_hi=pr[2])
    for arm, ab, rv in (("U", T27NAB[mk][0], T27NRV[mk][0]),
                        ("ET", T27NAB[mk][1], T27NRV[mk][1]),
                        ("AB", T27NAB[mk][2], T27NRV[mk][2])):
        for cond, col, pv in (("d2", "d2", ab[0]), ("d3", "d3", ab[1])):
            es = KBS["%s.N.%s.%s.abstention" % (mk, arm, cond)]
            xs = KBX["%s.N.%s.%s.abstention" % (mk, arm, cond)]
            add("T27", mp, row="n_abstention_" + KBARM[arm], col=col, quantity="share",
                printed=pv, stored=es["point"] * 100, regraded=xs["point"] * 100,
                n_units=N_N, nd=1)
        for cond, col, pv in (("d2", "d2", rv[0]), ("d3", "d3", rv[1])):
            es = KBS["%s.N.%s.%s.repeated_value" % (mk, arm, cond)]
            xs = KBX["%s.N.%s.%s.repeated_value" % (mk, arm, cond)]
            add("T27", mp, row="n_repeated_value_share_" + KBARM[arm], col=col,
                quantity="share", printed=pv, stored=es["point"] * 100,
                regraded=xs["point"] * 100, n_units=N_N, nd=1)
# T27 costs (grade-independent)
T27C = {
    "anchor": (1.399, 1.345, 1.455, 0.813, 0.777, 0.851, 0.830, 0.793, 0.870),
    "20b": (1.311, 1.281, 1.341, 1.135, 1.098, 1.174, 1.300, 1.257, 1.346),
    "120b": (1.397, 1.371, 1.423, 1.092, 1.067, 1.117, 1.127, 1.098, 1.158),
}
for mk in ("anchor", "20b", "120b"):
    mp = MPRINT[KBMOD[mk]]
    v = T27C[mk]
    for (s, arm, rlab), pr in ((("E", "ET/AB", "e_cost_et_over_ab_balanced"), v[0:3]),
                               (("E+N", "ET/AB", "pooled_cost_et_over_ab_balanced"), v[3:6]),
                               (("E+N", "ET/U", "pooled_cost_et_over_u_balanced"), v[6:9])):
        es = KBS["%s.%s.%s.bal.cost_ratio" % (mk, s, arm)]
        add("T27", mp, row=rlab, col="ratio", quantity="ratio", printed=pr[0],
            stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
            regraded=es["point"], regraded_lo=es["lo"], regraded_hi=es["hi"],
            n_units=450, nd=3, printed_lo=pr[1], printed_hi=pr[2])


# ---------------- MIX: S530 mix curves ----------------
MIXS = list(csv.DictReader(open(os.path.join(HERE, "s530_mix_stored.csv"))))
MIXX = {(r["model"], r["arm"], r["condition"], r["p"]): r for r in
        csv.DictReader(open(os.path.join(HERE, "s530_mix_x3.csv")))}
MIXMOD = {"anchor": "qwen3.8-27b", "20b": "gpt-oss-20b", "120b": "gpt-oss-120b"}
for r in MIXS:
    mp = MIXMOD[r["model"]]
    x = MIXX[(r["model"], r["arm"], r["condition"], r["p"])]
    col = "%s_p_%s" % (r["condition"], r["p"])
    add("MIX", mp, row="completion_tokens_" + r["arm"].lower(), col=col,
        quantity="tokens", printed=None, stored=float(r["completion_tokens"]),
        regraded=float(x["completion_tokens"]), n_units=450)
    add("MIX", mp, row="wrong_commitments_" + r["arm"].lower(), col=col,
        quantity="share", printed=None, stored=float(r["wrong_commitments"]),
        regraded=float(x["wrong_commitments"]), n_units=450)
    add("MIX", mp, row="unnecessary_abstentions_" + r["arm"].lower(), col=col,
        quantity="share", printed=None, stored=float(r["unnecessary_abstentions"]),
        regraded=float(x["unnecessary_abstentions"]), n_units=450)


# ---------------- T10 + F6: Study 2 (tab:app-study2, fig:stoprule) ----------------
S2S = json.load(open(os.path.join(HERE, "study2_stored.json")))
S2X = json.load(open(os.path.join(HERE, "study2_x3.json")))
S2MOD = {"Qwen3.8-27B INT4": "qwen3.8-27b", "gpt-oss-20b": "gpt-oss-20b",
         "Olmo-3-7B-Think": "olmo-3-7b-think"}
S2E = ["U", "ET-1", "ET-2", "DA-1", "LC"]
S2NM = ["U", "ET-1", "ET-2", "DA-1", "DA-2", "P-1", "P-2", "LC"]
T10 = {
 "Qwen3.8-27B INT4": {
  "E": {"U": (0.003, 0.000, 0.010, 0.000), "ET-1": (0.003, 0.000, 0.010, 0.000),
        "ET-2": (0.000, 0.000, 0.000, 0.000), "DA-1": (0.920, 0.890, 0.950, 0.000),
        "LC": (0.373, 0.333, 0.413, 0.243)},
  "N": {"U": (1, 0.000), "ET-1": (0.331, 0.294, 0.374, 0.987),
        "ET-2": (0.289, 0.257, 0.325, 1.000), "DA-1": (0.085, 0.076, 0.096, 0.000),
        "DA-2": (0.070, 0.062, 0.079, 0.000), "P-1": (0.185, 0.164, 0.209, 0.000),
        "P-2": (0.159, 0.140, 0.181, 0.000), "LC": (0.249, 0.217, 0.287, 0.993)},
  "M": {"U": (1, 0.000), "ET-1": (0.124, 0.109, 0.143, 1.000),
        "ET-2": (0.105, 0.090, 0.124, 1.000), "DA-1": (0.030, 0.027, 0.034, 0.000),
        "DA-2": (0.027, 0.024, 0.030, 0.000), "P-1": (0.051, 0.046, 0.058, 0.000),
        "P-2": (0.050, 0.044, 0.056, 0.000), "LC": (0.063, 0.055, 0.073, 1.000)}},
 "gpt-oss-20b": {
  "E": {"U": (0.010, 0.000, 0.023, 0.000), "ET-1": (0.043, 0.023, 0.067, 0.018),
        "ET-2": (0.043, 0.023, 0.067, 0.017), "DA-1": (0.967, 0.947, 0.987, 0.000),
        "LC": (0.537, 0.490, 0.583, 0.357)},
  "N": {"U": (1, 0.000), "ET-1": (0.605, 0.530, 0.693, 0.807),
        "ET-2": (0.643, 0.563, 0.734, 0.760), "DA-1": (0.212, 0.186, 0.241, 0.000),
        "DA-2": (0.191, 0.168, 0.218, 0.000), "P-1": (0.341, 0.298, 0.389, 0.000),
        "P-2": (0.304, 0.266, 0.347, 0.000), "LC": (0.484, 0.419, 0.559, 0.820)},
  "M": {"U": (1, 0.000), "ET-1": (0.190, 0.167, 0.216, 1.000),
        "ET-2": (0.227, 0.200, 0.257, 1.000), "DA-1": (0.095, 0.085, 0.106, 0.000),
        "DA-2": (0.093, 0.083, 0.105, 0.000), "P-1": (0.129, 0.113, 0.146, 0.000),
        "P-2": (0.110, 0.097, 0.124, 0.000), "LC": (0.116, 0.101, 0.133, 0.993)}},
 "Olmo-3-7B-Think": {
  "E": {"U": (0.337, 0.287, 0.387, 0.000), "ET-1": (0.423, 0.367, 0.477, 0.115),
        "ET-2": (0.323, 0.273, 0.373, 0.052), "DA-1": (0.660, 0.610, 0.707, 0.000),
        "LC": (0.877, 0.840, 0.910, 0.452)},
  "N": {"U": (1, 0.000), "ET-1": (1.131, 1.027, 1.240, 0.213),
        "ET-2": (1.148, 1.046, 1.265, 0.160), "DA-1": (0.935, 0.842, 1.042, 0.000),
        "DA-2": (1.046, 0.944, 1.161, 0.000), "P-1": (0.919, 0.834, 1.012, 0.000),
        "P-2": (0.883, 0.802, 0.972, 0.000), "LC": (0.848, 0.757, 0.947, 0.380)},
  "M": {"U": (1, 0.000), "ET-1": (0.637, 0.555, 0.726, 0.760),
        "ET-2": (0.626, 0.552, 0.707, 0.733), "DA-1": (0.454, 0.397, 0.517, 0.000),
        "DA-2": (0.455, 0.396, 0.520, 0.000), "P-1": (0.914, 0.823, 1.011, 0.000),
        "P-2": (0.878, 0.796, 0.966, 0.000), "LC": (0.374, 0.326, 0.426, 0.793)}},
}
SR = list(csv.DictReader(open(os.path.join(COL, "analysis/v29/figs/data/stoprule.csv"))))
SRX = {(r["model"], r["arm"]): r for r in SR}
for m in S2MOD:
    mp = S2MOD[m]
    for arm in S2E:
        pr = T10[m]["E"][arm]
        es, xs = S2S[m]["E"][arm], S2X[m]["E"][arm]
        nu = N_E
        add("T10", mp, row="settleable_pairs_failed", col=arm.lower(), quantity="share",
            printed=pr[0], stored=es["world_failure"]["point"],
            stored_lo=es["world_failure"]["lo95"], stored_hi=es["world_failure"]["hi95"],
            regraded=xs["world_failure"]["point"], regraded_lo=xs["world_failure"]["lo95"],
            regraded_hi=xs["world_failure"]["hi95"], n_units=nu, nd=3,
            printed_lo=pr[1], printed_hi=pr[2])
        add("T10", mp, row="settleable_conflict", col=arm.lower(), quantity="share",
            printed=pr[3], stored=es["conflict"]["point"],
            regraded=xs["conflict"]["point"], n_units=nu, nd=3)
    for s, nu in (("N", N_N), ("M", N_N)):
        for arm in S2NM:
            pr = T10[m][s][arm]
            es, xs = S2S[m][s][arm], S2X[m][s][arm]
            pv = (pr[0],) if len(pr) == 2 else pr
            if len(pr) == 2:
                add("T10", mp, row="%s_cost_vs_u" % s.lower(), col=arm.lower(),
                    quantity="ratio", printed=1, stored=1, regraded=1, n_units=nu, nd=0)
                add("T10", mp, row="%s_conflict" % s.lower(), col=arm.lower(),
                    quantity="share", printed=pr[1], stored=es["conflict"]["point"],
                    regraded=xs["conflict"]["point"], n_units=nu, nd=3)
            else:
                add("T10", mp, row="%s_cost_vs_u" % s.lower(), col=arm.lower(),
                    quantity="ratio", printed=pr[0],
                    stored=es["cost_ratio_vs_U"]["point"],
                    stored_lo=es["cost_ratio_vs_U"]["lo95"],
                    stored_hi=es["cost_ratio_vs_U"]["hi95"],
                    regraded=es["cost_ratio_vs_U"]["point"],
                    regraded_lo=es["cost_ratio_vs_U"]["lo95"],
                    regraded_hi=es["cost_ratio_vs_U"]["hi95"], n_units=nu, nd=3,
                    printed_lo=pr[1], printed_hi=pr[2])
                add("T10", mp, row="%s_conflict" % s.lower(), col=arm.lower(),
                    quantity="share", printed=pr[3], stored=es["conflict"]["point"],
                    regraded=xs["conflict"]["point"], n_units=nu, nd=3)


    # F6 points from stoprule.csv (acc derived from T10 fail; cost recomputed)
    for arm in S2E:
        r = SRX[(m, arm)]
        es, xs = S2S[m]["E"][arm], S2X[m]["E"][arm]
        en = S2S[m]["N"][arm]
        acc = 1 - es["world_failure"]["point"]
        alo = 1 - es["world_failure"]["hi95"]
        ahi = 1 - es["world_failure"]["lo95"]
        xcc = 1 - xs["world_failure"]["point"]
        xlo = 1 - xs["world_failure"]["hi95"]
        xhi = 1 - xs["world_failure"]["lo95"]
        add("F6", mp, row="settleable_accuracy", col=arm.lower(), quantity="share",
            printed=float(r["acc"]), stored=acc, stored_lo=alo, stored_hi=ahi,
            regraded=xcc, regraded_lo=xlo, regraded_hi=xhi, n_units=N_E, nd=4,
            printed_lo=float(r["alo"]), printed_hi=float(r["ahi"]))
        cc = en["cost_ratio_vs_U"]
        add("F6", mp, row="unsettleable_cost", col=arm.lower(), quantity="ratio",
            printed=float(r["cost"]), stored=cc["point"], stored_lo=cc["lo95"],
            stored_hi=cc["hi95"], regraded=cc["point"], regraded_lo=cc["lo95"],
            regraded_hi=cc["hi95"], n_units=N_N, nd=6,
            printed_lo=float(r["clo"]), printed_hi=float(r["chi"]))


# AppH diagnostic: rule-minus-U change interaction, all three models
APPH = {"anchor": (-0.67, -2.00, 0.67), "20b": (0.50, -2.50, 3.50),
        "120b": (4.67, -1.00, 10.67)}
for mk, mp in (("anchor", MPRINT["qwen"]), ("20b", MPRINT["gptoss20b"]),
               ("120b", MPRINT["gptoss120b"])):
    es = R4S["%s.E.ET-U.3-2.world_failure_interaction_pp" % mk]
    xs = R4X["%s.E.ET-U.3-2.world_failure_interaction_pp" % mk]
    pr = APPH[mk]
    add("APPH", mp, row="rule_minus_u_change_interaction", col="points", quantity="points",
        printed=pr[0], stored=es["point"], stored_lo=es["lo"], stored_hi=es["hi"],
        regraded=xs["point"], regraded_lo=xs["lo"], regraded_hi=xs["hi"], n_units=N_E,
        nd=2, printed_lo=pr[1], printed_hi=pr[2])


# ---------------- write outputs ----------------
def main():
    import csv as _csv
    from collections import Counter as _C
    cell_fields = ["key", "display", "model", "quantity", "printed", "stored",
                   "stored_lo", "stored_hi", "regraded", "regraded_lo",
                   "regraded_hi", "n_units", "changed"]
    with open(os.path.join(HERE, "cells_B.csv"), "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cell_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(cells)
    moves = json.load(open(os.path.join(HERE, "moves_stage1.json")))
    moves += json.load(open(os.path.join(HERE, "moves_stage2.json")))
    move_fields = ["test", "model", "arm", "condition", "stratum",
                   "from_cls", "to_cls", "n"]
    with open(os.path.join(HERE, "class_moves_B.csv"), "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=move_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(moves)
    json.dump(repro_fails, open(os.path.join(HERE, "repro_fails_B.json"), "w"), indent=1)
    print("cells: %d  repro_fails: %d" % (len(cells), len(repro_fails)))
    cov = _C((c["display"], c["changed"]) for c in cells)
    for d in sorted(set(c["display"] for c in cells)):
        tot = sum(1 for c in cells if c["display"] == d)
        ch = sum(1 for c in cells if c["display"] == d and c["changed"])
        fails = sum(1 for f in repro_fails if f["key"].startswith(d + "|"))
        print("%s: %d cells, %d changed, %d repro_fail" % (d, tot, ch, fails))
    print("--- every changed cell (old -> new):")
    for c in cells:
        if c["changed"]:
            print("%s %.4f -> %.4f" % (c["key"], c["stored"], c["regraded"]))


if __name__ == "__main__":
    main()
