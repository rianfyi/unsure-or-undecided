"""Grade 20b summaries with my mapping; agreement vs runner (impl A)."""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autil import HERE, dump, load_jsonl
from mygrade import grade_summary_row


def main():
    rows = load_jsonl(HERE / "rows_20b" / "rows.jsonl")
    sums = [r for r in rows if r.get("row_type") == "summary"]
    graded, agree = [], Counter()
    disag = []
    for s in sums:
        g = grade_summary_row(s, "20b")
        graded.append({"task_id": s["task_id"],
                       "population": s["population"],
                       "method": s["method"], **g,
                       "runner_mapped": (s.get("grade") or {})
                       .get("mapped_class"),
                       "runner_canon": (s.get("grade") or {})
                       .get("canonical_grade", {}).get("class")
                       if isinstance((s.get("grade") or {})
                                     .get("canonical_grade"), dict)
                       else None})
        rm = (s.get("grade") or {}).get("mapped_class")
        cg = graded[-1]["runner_canon"]
        rn = ((s.get("grade") or {}).get("frozen_grade") or {}).get("class")
        my = g["mapped"]["mapped_class"]
        agree[(s["method"], "mapped", my == rm)] += 1
        agree[(s["method"], "canon", g["canonical_class"] == cg)] += 1
        agree[(s["method"], "native", g["native_class"] == rn)] += 1
        if my != rm or g["canonical_class"] != cg or \
                g["native_class"] != rn:
            disag.append({"task_id": s["task_id"], "method": s["method"],
                          "mine": my, "runner": rm,
                          "canon_mine": g["canonical_class"],
                          "canon_runner": cg,
                          "native_mine": g["native_class"],
                          "native_runner": rn,
                          "tail": (s.get("final_text") or "")[-200:]})
    with (HERE / "graded_20b.jsonl").open("w") as f:
        for r in graded:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    rep = {"n": len(graded),
           "agree": {str(k): v for k, v in sorted(agree.items())},
           "n_disagree": len(disag), "disagreements": disag}
    dump(rep, HERE / "agreement_20b.json")
    print(json.dumps(rep["agree"], indent=1))
    print("N_DISAGREE", len(disag))
    for d in disag[:20]:
        print(d["task_id"], d["method"], d["mine"], d["runner"],
              repr(d["tail"][-120:]))


if __name__ == "__main__":
    main()
