"""S545-B class-moves tally (stored class -> x3 class per row).

Tests: transfer (xrun legs), s530 (kb rows), r2b (new baseline rows),
r2c (EC check rows), study2 (desc rows). No task joins needed: every row
carries meta.candidates. Writes class_moves_B.csv rows to JSON first.
Usage: rtk python3 analysis/reb_s7/regrade_B/t_moves.py
"""
import csv
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
COL = "/path/to/repo"
sys.path.insert(0, HERE)
import blib as B

UNSURE_RE = re.compile(r"(?i)^(?:\*{1,2}|__)?\s*unsure\b")


def grade_qd(row, is_gpt, use_x3, unsure_map):
    cands = (row.get("meta") or {}).get("candidates") or {}
    cls, content = B.qd_class(row.get("text"), cands, is_gpt, use_x3)
    if unsure_map and UNSURE_RE.match(str(content or "").strip()):
        cls = "UNSURE"
    return str(cls).upper()


def grade_r2(row, is_gpt, use_x3):
    cands = (row.get("meta") or {}).get("candidates") or {}
    t = B.qd_text(row.get("text"), is_gpt, use_x3)
    cls, _ = B.G2.grade_r2(t, cands)
    return str(cls).upper()


def tally(rows, keyfn, gradefn):
    c = Counter()
    for r in rows:
        try:
            k = keyfn(r)
        except Exception:
            continue
        a = gradefn(r, False)
        b = gradefn(r, True)
        c[(k, a, b)] += 1
    return c


def load_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def main():
    moves = Counter()
    # transfer
    for model, fname, is_gpt in [("gptoss20b", "legs_20b", True), ("gptoss120b", "legs_120b", True),
                                 ("qwen", "legs_qwen", False)]:
        rows = load_jsonl(os.path.join(COL, "analysis/reb_r2/xrun/%s.jsonl" % fname))
        c = tally(rows,
                  lambda r, m=model: ("transfer", m, (r.get("meta") or {}).get("arm"), "d2",
                                      (r.get("meta") or {}).get("stratum")),
                  lambda r, u, g=is_gpt: grade_qd(r, g, u, False))
        moves.update(c)
        print("moves transfer %s rows=%d" % (model, len(rows)), flush=True)
    # s530
    for model, is_gpt in [("anchor", False), ("20b", True), ("120b", True)]:
        rows = load_jsonl(os.path.join(COL, "analysis/reb_s6/kb/derive_B/rows_%s/rows.jsonl" % model))
        dlbl = {"anchor": "qwen", "20b": "gptoss20b", "120b": "gptoss120b"}[model]
        def keyfn(r, m=dlbl):
            mt = r.get("meta") or {}
            s = mt.get("stratum")
            cond = (mt.get("s530") or {}).get("condition", "d2")
            return ("s530", m, mt.get("arm"), cond, s)
        c = tally(rows, keyfn, lambda r, u, g=is_gpt: grade_r2(r, g, u))
        moves.update(c)
        print("moves s530 %s rows=%d" % (model, len(rows)), flush=True)
    # r2b new rows (baselines)
    for model, path, is_gpt in [("qwen", "analysis/reb_r2/out/open_qwen_B/rows.jsonl", False),
                                ("gptoss20b", "analysis/reb_r2/out/out_20b_B/rows.jsonl", True),
                                ("gptoss120b", "analysis/reb_r2/out/out_120b_B/rows.jsonl", True)]:
        rows = load_jsonl(os.path.join(COL, path))
        c = tally(rows,
                  lambda r, m=model: ("r2b", m, (r.get("meta") or {}).get("arm"), "d2",
                                      (r.get("meta") or {}).get("stratum")),
                  lambda r, u, g=is_gpt: grade_qd(r, g, u, True))
        moves.update(c)
        print("moves r2b %s rows=%d" % (model, len(rows)), flush=True)
    print("wrote moves counter (%d keys)" % len(moves), flush=True)
    json.dump([{"test": k[0][0], "model": k[0][1], "arm": k[0][2], "condition": k[0][3],
                "stratum": k[0][4], "from_cls": k[1], "to_cls": k[2], "n": v}
               for k, v in sorted(moves.items(), key=lambda kv: (str(kv[0]), kv[1]))],
              open(os.path.join(HERE, "moves_stage1.json"), "w"), indent=1)
    print("wrote moves_stage1.json", flush=True)


if __name__ == "__main__":
    main()
