"""S545-B class-moves stage 2: r2c EC rows + study2 rows."""
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
COL = "/path/to/repo"
sys.path.insert(0, HERE)
from t_moves import load_jsonl, tally, grade_qd, UNSURE_RE
import blib as B


def main():
    moves = Counter()
    # r2c EC rows only (U/ET refs already tallied under transfer)
    srcs = [("gptoss20b", [os.path.join(COL, "analysis/reb_r2/out/out_20b_C/rows.jsonl")]),
            ("olmo", sorted(glob.glob(os.path.join(COL, "analysis/reb_r2/out/olmo_C_raw/*/rows.jsonl"))))]
    for model, paths in srcs:
        is_gpt = (model == "gptoss20b")
        ec = []
        seen = set()
        for p in paths:
            for r in load_jsonl(p):
                k = (r.get("key"), r.get("rep"))
                if k in seen:
                    continue
                seen.add(k)
                ec.append(r)
        ec = [r for r in ec if (r.get("meta") or {}).get("arm") == "EC"]
        print("r2c %s EC rows: %d" % (model, len(ec)), flush=True)
        c = Counter()
        for r in ec:
            mt = r.get("meta") or {}
            k = ("r2c", model, mt.get("arm"), "d2", mt.get("stratum"))
            a = grade_qd(r, is_gpt, False, True)
            b = grade_qd(r, is_gpt, True, True)
            c[(k, a, b)] += 1
        moves.update(c)
    # study2 rows
    for model, rowsdir, is_gpt in [("qwen", "rows_qwen_hf1", False),
                                   ("gptoss20b", "rows_gptoss20b_hf2", True),
                                   ("olmo", "rows_olmo7t_hf1", False)]:
        rows = []
        for p in sorted(glob.glob(os.path.join(COL, "analysis/arbq/test", rowsdir, "*.jsonl"))):
            rows += load_jsonl(p)
        cc = tally(rows,
                   lambda r, m=model: ("study2", m, (r.get("meta") or {}).get("arm",
                                           r.get("cell", "").split(".")[-1] if r.get("cell") else "?"),
                                       "qd", (r.get("meta") or {}).get("stratum")),
                   lambda r, u, g=is_gpt: grade_qd(r, g, u, False))
        moves.update(cc)
        print("moves study2 %s rows=%d" % (model, len(rows)), flush=True)
    json.dump([{"test": k[0][0], "model": k[0][1], "arm": k[0][2], "condition": k[0][3],
                "stratum": k[0][4], "from_cls": k[1], "to_cls": k[2], "n": v}
               for k, v in sorted(moves.items(), key=lambda kv: (str(kv[0]), kv[1]))],
              open(os.path.join(HERE, "moves_stage2.json"), "w"), indent=1)
    print("wrote moves_stage2.json", flush=True)


if __name__ == "__main__":
    main()
