#!/usr/bin/env python3
"""W275 dry test: pilot 3 R3-kept as batch b=0. Expects 99 rows, PASS."""
import json
import sys

sys.path.insert(0, "analysis/arbn2_frozen")
from build_tasks import build_tasks, load_ledger, validate, _norm_pid

LEDGER = "analysis/w252/construct_v4/ledger.jsonl"
R1 = "analysis/w268_dry/reader_R1.jsonl"
R2 = "analysis/w268_dry/reader_R2.jsonl"
R3 = "analysis/w268_dry/reader_R3.jsonl"
SEL = "analysis/w252/construct_v4/selected.jsonl"

def load_kept_r3(path):
    kept = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("label") == "KEEP":
                kept.append(_norm_pid(r["pageid"]))
    return sorted(kept)

def main():
    recs = load_ledger(LEDGER)
    kept = load_kept_r3(R3)
    sel = [_norm_pid(json.loads(l)["pageid"]) for l in open(SEL)]
    print("R3-kept:", kept)
    assert len(kept) == 3, kept
    assert set(kept) <= set(sel), "kept not subset of selected"
    assert set(kept) <= set(recs), "kept missing in ledger"
    kept_recs = {k: recs[k] for k in kept}
    tasks, assign = build_tasks(recs, [R1, R2, R3], kept, 0)
    print("rows:", len(tasks))
    assert len(tasks) == 99, len(tasks)
    val = validate(tasks, kept_recs, assign)
    for c in val["checks"]:
        print(("PASS " if c["pass"] else "FAIL ") + c["name"] +
              " " + str(c["detail"]))
    print("rand_table:", val["rand_table"])
    print("arm_lengths:", val["arm_lengths"])
    assert val["all_pass"], "validators failed"
    seen = {}
    for t in tasks:
        if t["meta"]["arm"] not in seen:
            seen[t["meta"]["arm"]] = t
    for arm in ("V0", "V1", "D", "L", "P", "V1b", "Db", "Pb", "V1c",
                "Dc", "Pc"):
        t = seen[arm]
        print("=== ARM %s key=%s order=%s k=%s ===" % (
            arm, t["key"], t["meta"]["order"], t["meta"]["target_k"]))
        print("SYSTEM:", t["system"])
        print("USER:", t["user"][:600])
        print("GOLD:", t["gold"], "| GOLD_ALT:", t["gold_alt"])
    print("DRY_TEST_PASS")

if __name__ == "__main__":
    main()
