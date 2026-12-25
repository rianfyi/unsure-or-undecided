"""S545-B R2B/R2C regrade driver (T24 baselines + T31 check step).

Stored: grade_r2b via tx.qd_class(frozen=True) — no x3.
Regraded: same pipeline with x3 applied inside qd_class(frozen=True).
Reuses analysis/reb_r1r2_B/derive_B.py and derive_B_final.py read-only.
Usage: S545B_X3=1 rtk python3 analysis/reb_s7/regrade_B/t_r2b.py
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join("/path/to/repo", "analysis", "reb_r1r2_B"))
sys.path.insert(0, os.path.join("/path/to/repo", "analysis", "arbn3", "deriv_A"))
import tx as TX

USE_X3 = os.environ.get("S545B_X3") == "1"
TAG = "x3" if USE_X3 else "stored"

_orig_qd_class = TX.qd_class


def qd_class_x3(text, cands, is_gpt, H, frozen=False):
    if frozen:
        t = H[2].clean_text(text or "")
        if is_gpt:
            t = H[3].clean_hf2_text(t)
            t = H[2].clean_text(t)
        t = H[1].x3_normalize(t)
        c, content = H[4].grade(t, cands)
        return c, (content or "")
    return _orig_qd_class(text, cands, is_gpt, H, frozen)


if USE_X3:
    TX.qd_class = qd_class_x3

import derive_B_final as BF


def est_key(e):
    return (e["model"], e["part"], e["setting_or_arm"], e["estimand"], e["metric"])


def main():
    out = {"r2b": [], "r2c": [], "r2a": []}
    for model_key in ("anchor", "20b", "120b"):
        est, cov = BF.run_r2b_model(model_key)
        out["r2b"].extend(est)
        print("r2b %s %s estimates=%d" % (TAG, model_key, len(est)), flush=True)
        esta, cova = BF.run_r2a_model(model_key)
        out["r2a"].extend(esta)
        print("r2a %s %s estimates=%d" % (TAG, model_key, len(esta)), flush=True)
    for model_key in ("20b", "olmo"):
        est, cov = BF.run_r2c_model(model_key)
        out["r2c"].extend(est)
        print("r2c %s %s estimates=%d" % (TAG, model_key, len(est)), flush=True)
    for part in ("r2b", "r2c", "r2a"):
        serial = [dict(e, key="|".join(str(x) for x in est_key(e))) for e in out[part]]
        json.dump(serial, open(os.path.join(HERE, "r2%s_%s.json" % (part, TAG)), "w"),
                  indent=1, default=float)
    print("wrote r2b/r2c %s" % TAG, flush=True)


if __name__ == "__main__":
    main()
