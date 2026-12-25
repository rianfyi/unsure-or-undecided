#!/usr/bin/env python3
"""W418 PA-fallback pilot builder (P3 triggered: anchor F_PA 12/14 < 0.90).
Same 14 instances + order/k (3950) as v418 primary; 42 rows. Frozen bases
untouched; assert_no_confirmatory."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
import build_tasks as F
import build_tasks_v3 as V3
from orderable import orderable
from pilot_exclusions import assert_no_confirmatory
from build_tasks_v418 import FB


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    insts = V3.load_pool() + V3.load_wiki()
    assert len(insts) == 14, len(insts)
    oc = {i["uid"]: orderable(i["a1"], i["a2"]) for i in insts}
    ag = V3.randomise([i["uid"] for i in insts])
    tasks = []
    for i in insts:
        order, k = ag[i["uid"]]
        for edit in ("contra", "agree_1", "agree_2"):
            a1, b1 = i["pt"], i["po"]
            if edit == "agree_1":
                a1, b1 = i["pt"], i["ag1"]
            elif edit == "agree_2":
                a1, b1 = i["ag2"], i["po"]
            p1, p2 = (a1, b1) if order == "C1_first" else (b1, a1)
            v1 = i["a1"] if edit != "agree_2" else i["a2"]
            v2 = i["a2"] if edit != "agree_1" else i["a1"]
            if order != "C1_first":
                v1, v2 = v2, v1
            user = ("Passage 1.\n" + p1 + "\n\nPassage 2.\n" + p2 +
                    "\n\nQuestion: " + i["question"])
            meta = {"a1": i["a1"], "a2": i["a2"], "order": order,
                    "target_k": k, "value_p1": v1, "value_p2": v2,
                    "cluster": i["uid"], "title": i["title"], "edit": edit,
                    "arm": "PA-fb", "src": i["src"], "pilot": True,
                    "fallback": True, "fallback_of": "PA"}
            tasks.append({"key": "arbn3pilot18_%s_%s_fb_PA" % (i["uid"],
                                                               edit),
                          "cond": edit + ".fb.PA", "cell": edit + ".fb.PA",
                          "doc": i["uid"], "system": F.SYS_BASE + " " +
                          FB["PA"].replace("<k>", str(k)), "user": user,
                          "gold": v1, "gold_alt": v2, "meta": meta,
                          "thinking": "on"})
    assert len(tasks) == 42, len(tasks)
    assert_no_confirmatory(tasks)
    assert len(set(t["key"] for t in tasks)) == 42
    with open(a.out, "w") as f:
        for x in sorted(tasks, key=lambda z: z["key"]):
            f.write(json.dumps(x, sort_keys=True) + "\n")
    print("wrote %d fallback tasks -> %s" % (len(tasks), a.out))


if __name__ == "__main__":
    main()
