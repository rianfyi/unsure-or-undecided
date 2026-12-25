"""S545-B Study 2 regrade (T10 + F6/stoprule.csv points).

Stored: desc_table grading on HF1/HF2-pre-cleaned rows, NO x3.
Regraded: same with x3_normalize applied before grade.
Usage: S545B_X3=1 rtk python3 analysis/reb_s7/regrade_B/t_study2.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join("/path/to/repo", "analysis", "arbq", "test"))
sys.path.insert(0, os.path.join("/path/to/repo", "analysis", "arbq", "dev_readout"))
import desc_table as D

USE_X3 = os.environ.get("S545B_X3") == "1"
TAG = "x3" if USE_X3 else "stored"

_orig_grade = D.grade

if USE_X3:
    sys.path.insert(0, os.path.join("/path/to/repo", "analysis", "arbq2"))
    import x3_normalize as X3

    def grade_x3(text, cands):
        return _orig_grade(X3.x3_normalize(text or ""), cands)

    D.grade = grade_x3

MODELS = {
    "Qwen3.8-27B INT4": "rows_qwen_hf1",
    "gpt-oss-20b": "rows_gptoss20b_hf2",
    "Olmo-3-7B-Think": "rows_olmo7t_hf1",
}
E_ARMS = ["U", "ET-1", "ET-2", "LC", "DA-1", "T0"]
NM_ARMS = ["U", "ET-1", "ET-2", "LC", "DA-1", "DA-2", "P-1", "P-2"]


def main():
    base = os.path.join("/path/to/repo", "analysis", "arbq", "test")
    out = {}
    for model, rowsdir in MODELS.items():
        rows = D.load_rows(os.path.join(base, rowsdir))
        E, pE = D.build_E(rows, E_ARMS)
        N, pN = D.build_NM(rows, "N", NM_ARMS)
        M, pM = D.build_NM(rows, "M", NM_ARMS)
        out[model] = {"rows_dir": rowsdir, "n_rows_total": len(rows), "E": E, "N": N, "M": M,
                      "per_generator": {"E": pE, "N": pN, "M": pM}}
        print("study2 %s %s n=%d" % (TAG, model, len(rows)), flush=True)
    json.dump(out, open(os.path.join(HERE, "study2_%s.json" % TAG), "w"), indent=1, default=str)
    print("wrote study2_%s" % TAG, flush=True)


if __name__ == "__main__":
    main()
