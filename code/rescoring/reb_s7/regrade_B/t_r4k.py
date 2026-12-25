"""S545-B r4k regrade driver (T26 + AppH interaction).

Stored: grade_text = clean_text -> clean_hf2_text (gpt) -> grade_r2.
Regraded: + x3_normalize before grade_r2.
Imports the B-side r4k pipeline read-only; writes only to regrade_B/.
Usage: S545B_X3=1 rtk python3 analysis/reb_s7/regrade_B/t_r4k.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COL = "/path/to/repo"
sys.path.insert(0, os.path.join(COL, "analysis/reb_s5/r4k/v2/derive_B"))
sys.path.insert(0, HERE)
import blib as B
import gate_regression_B as G
import derive_r4k_B as D

USE_X3 = os.environ.get("S545B_X3") == "1"
TAG = "x3" if USE_X3 else "stored"

_orig_grade_text = D.grade_text


def grade_text_x3(row, is_gpt, cleaners):
    text = cleaners[0].clean_text(row.get("text") or "")
    if is_gpt:
        text = cleaners[1].clean_hf2_text(text)
    text = B.X3.x3_normalize(text)
    return G.R2.G2.grade_r2(text, row["meta"]["candidates"])[0]


def main():
    if USE_X3:
        D.grade_text = grade_text_x3
    bootstraps = None
    estimates = []
    graded_all = []
    for m in D.MODELS:
        loaded, snapshot = D.load_and_validate(m)
        assert loaded is not None, m
        per, diagnostics, frame = D.grade_model(m, loaded[0])
        if bootstraps is None:
            bootstraps = (D.WorldBootstrap(frame, ("E",)),
                          D.WorldBootstrap(frame, ("N",)),
                          D.WorldBootstrap(frame, ("E", "N")))
        cells = D.compute(m, per, frame, bootstraps, estimates)
        graded_all.extend(per.values())
        print("r4k %s %s rows=%d caps=%d" % (TAG, m, len(per), diagnostics["n_capped"]), flush=True)
    json.dump(estimates, open(os.path.join(HERE, "r4k_estimands_%s.json" % TAG), "w"),
              indent=1, sort_keys=True, default=float)
    json.dump(sorted(graded_all, key=lambda x: (x["model"], x["key"], x["rep"])),
              open(os.path.join(HERE, "r4k_graded_%s.json" % TAG), "w"), default=str)
    print("wrote r4k_%s (%d estimands)" % (TAG, len(estimates)), flush=True)


if __name__ == "__main__":
    main()
