#!/usr/bin/env python3
"""W418 Leg S DEV builder (I6). Frozen DEV items only. Keys arbqs_*."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbq" / "tasks"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
import render_arbq_dev as Q

ET3 = {
 "ET-3b": "If the documents disagree, check whether the other documents alone determine the answer; if they do not, answer CONFLICT.",
 "ET-3c": "If the documents disagree, check whether the other documents settle which answer is right without assumptions; if they do not, answer CONFLICT.",
 "ET-3e": "If the documents disagree, check whether the other documents alone determine the answer without assumptions; if they do not, answer CONFLICT."}
SEL = {"G1": set("G1W%02d" % i for i in range(0, 40)),
       "G2": set("G2-DEV-%d" % i for i in range(7000, 7040)),
       "G3": set("G3W%02d" % i for i in list(range(0, 20)) +
                 list(range(30, 50)))}
QUAL = {"G1": set("G1W%02d" % i for i in range(40, 60)),
        "G2": set("G2-DEV-%d" % i for i in range(7040, 7060)),
        "G3": set("G3W%02d" % i for i in list(range(20, 30)) +
                  list(range(50, 60)))}


def load_items():
    items = []
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / g / "dev_items.jsonl"):
            items.append(json.loads(line))
    return items


def make_et3(row, arm, tag):
    meta = dict(row.get("meta", {}))
    meta.update({"generator": row["generator"], "stratum": row["stratum"],
                 "twin_id": row.get("twin_id"), "arm": arm,
                 "candidates": row["candidates"],
                 "value_doc_idx": row["value_doc_idx"],
                 "first_listed_value": Q.first_listed(row),
                 "pilot": True, "et3": True})
    uid = row.get("item_id") or row["world_id"]
    cell = "%s.%s.%s" % (row["generator"], row["stratum"], arm)
    g = str(row["truth"]) if row["stratum"] == "E" else "NONE"
    return {"cell": cell, "cond": cell, "doc": row["world_id"],
            "gold": g, "gold_alt": g,
            "key": "arbqs_%s_%s_%s" % (tag, uid, arm), "meta": meta,
            "system": Q.BASE + ET3[arm], "thinking": "on",
            "user": Q.build_user(row["documents"], row["question"])}


def build(tag, arms):
    allow = SEL if tag == "sel" else QUAL
    rows = [r for r in load_items() if r["stratum"] in ("E", "N")
            and r["world_id"] in allow.get(r["generator"], set())]
    for r in rows:
        assert 7000 <= r["meta"]["seed"] <= 7059, r["world_id"]
        assert str(r["candidates"]["a"]) != str(r["candidates"]["b"])
    nw = len(set((r["generator"], r["world_id"]) for r in rows))
    assert nw == (120 if tag == "sel" else 60), nw
    ne = sum(1 for r in rows if r["stratum"] == "E")
    nn = sum(1 for r in rows if r["stratum"] == "N")
    assert (ne, nn) == ((240, 120) if tag == "sel" else (120, 60)), (ne, nn)
    tasks = []
    for r in rows:
        for arm in arms:
            if arm == "ET-1":
                y = Q.make_row(r, arm, "on")
                y["key"] = "arbqs_%s_%s_%s" % (tag, Q.item_uid(r), arm)
                y["meta"] = dict(y["meta"])
                y["meta"]["pilot"] = True
                tasks.append(y)
            else:
                tasks.append(make_et3(r, arm, tag))
    assert len(tasks) == len(rows) * len(arms)
    assert len(set(t["key"] for t in tasks)) == len(tasks)
    return sorted(tasks, key=lambda z: z["key"])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", choices=("sel", "qual"), required=True)
    ap.add_argument("--arms", default="ET-1,ET-3b,ET-3c,ET-3e")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    assert set(arms) <= set(["ET-1"] + list(ET3)), arms
    tasks = build(a.which, arms)
    with open(a.out, "w") as f:
        for x in tasks:
            f.write(json.dumps(x) + "\n")
    print("wrote %d tasks(%s) -> %s" % (len(tasks), a.which, a.out))


if __name__ == "__main__":
    main()
