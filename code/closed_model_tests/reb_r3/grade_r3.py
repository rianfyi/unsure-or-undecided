#!/usr/bin/env python3
"""W474 step 4: frozen leg-N grade on Claude final texts (Study 3 chain)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
sys.path.insert(0, str(ROOT / "analysis" / "arbq2"))
import arbn_match_frozen as mf
from x3_normalize import x3_normalize

ANS = re.compile(r"ANSWER\s*:(.*)", re.IGNORECASE)


def extract(text):
    t = x3_normalize(text or "")
    best = None
    for ln in t.splitlines():
        m = ANS.search(ln)
        if m:
            best = m.group(1)
    if best is not None:
        return best.strip()
    cands = [l for l in t.splitlines() if l.strip()]
    return cands[-1].strip() if cands else ""


def target_side(meta):
    tv = meta["value_p1"] if meta["target_k"] == 1 else meta["value_p2"]
    if tv == meta["a1"]:
        return "a1"
    if tv == meta["a2"]:
        return "a2"
    return "AMBIG"


def main():
    tasks = {}
    for line in open(ROOT / "analysis/reb_r3/tasks.jsonl"):
        r = json.loads(line)
        tasks[r["key"]] = r
    rows = [json.loads(l) for l in
            open(ROOT / "analysis/reb_r3/rows.jsonl")]
    out = ROOT / "analysis/reb_r3/grade.jsonl"
    with open(out, "w") as f:
        for r in rows:
            key = "r3_%s_%s" % (r["article"], r["arm"])
            meta = tasks[key]["meta"]
            ans = extract(r["text"])
            c = mf.classify(ans, meta["a1"], meta["a2"])
            cls = {"conflict": "CONFLICT", "a1": "a1",
                   "a2": "a2"}.get(c, "other")
            side = target_side(meta)
            comp = (cls == side) if r["arm"] in ("D", "A0", "PA") else None
            f.write(json.dumps(
                {"custom_id": r["custom_id"], "arm": r["arm"],
                 "article": r["article"], "rep": r["rep"], "class": cls,
                 "answer": ans[:200], "compliant": comp,
                 "refusal": r["stop_reason"] == "refusal",
                 "capped": r["stop_reason"] == "max_tokens"}) + "\n")
    print("wrote %s %d" % (out, len(rows)))


if __name__ == "__main__":
    main()
