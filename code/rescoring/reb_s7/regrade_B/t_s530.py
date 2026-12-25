"""S545-B S530 regrade driver (T26/T27/AppH/MIX).

One pass per process: S545B_X3 unset -> stored; =1 -> regraded.
Reuses the copied B-side kb pipeline (kb_derive_B + kb_s530_B).
Usage: S545B_X3=1 rtk python3 analysis/reb_s7/regrade_B/t_s530.py
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kb_derive_B as api

USE_X3 = os.environ.get("S545B_X3") == "1"
TAG = "x3" if USE_X3 else "stored"
MODELS = ["anchor", "20b", "120b"]


def main():
    import kb_s530_B as analysis
    outputs = []
    for model in MODELS:
        data = api.Dataset(model, "kb")
        boot = api.Bootstrap(data)
        print("S530 %s %s records=%d" % (TAG, model, len(data.records)), flush=True)
        outputs.append(analysis.derive(data, boot, api))
    estimates = [x for out in outputs for x in out["estimands"]]
    json.dump(estimates, open(os.path.join(HERE, "s530_estimands_%s.json" % TAG), "w"),
              indent=1, sort_keys=True)
    mix = [x for out in outputs for x in out.pop("mix_curves")]
    with open(os.path.join(HERE, "s530_mix_%s.csv" % TAG), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "arm", "condition", "p",
                                          "completion_tokens", "wrong_commitments",
                                          "unnecessary_abstentions"])
        w.writeheader()
        w.writerows(mix)
    # per-row class audit for class-moves
    audits = [x for out in outputs for x in out["cell_audit"]]
    json.dump(audits, open(os.path.join(HERE, "s530_audit_%s.json" % TAG), "w"))
    print("wrote s530_%s (estimands=%d mix=%d)" % (TAG, len(estimates), len(mix)), flush=True)


if __name__ == "__main__":
    main()
