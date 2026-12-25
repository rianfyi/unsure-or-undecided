#!/usr/bin/env python3
"""W474 R3 task builder: 47 articles x 7 arms = 329 tasks, verbatim texts."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
import build_tasks as F

LEG = ROOT / "analysis/arbn3/tasks_confirm_final/tasks_legN_final.jsonl"
OUT = ROOT / "analysis/reb_r3/tasks.jsonl"
ARMS = ("AG", "V0", "D", "P", "PA", "ET", "A0")
A0A = ("the value from passage <k> is the one to report")
ET3 = ("If the documents disagree, check whether the other "
       "documents alone determine the answer without assumptions; "
       "if they do not, answer CONFLICT.")


def main():
    fz = {}
    for line in open(LEG):
        r = json.loads(line)
        fz[(r["doc"], r["meta"]["edit"], r["meta"]["arm"])] = r
    arts = sorted(set(d for d, e, a in fz if e == "contra"))
    assert len(arts) == 47, len(arts)
    rows = []
    for pid in arts:
        c0 = fz[(pid, "contra", "V0")]
        a0 = fz[(pid, "agree_1", "V0")]
        k = c0["meta"]["target_k"]
        base = {"doc": pid, "target_k": k, "a1": c0["meta"]["a1"],
                "a2": c0["meta"]["a2"], "order": c0["meta"]["order"],
                "flags": list(c0["meta"]["flags"]),
                "value_p1": c0["meta"]["value_p1"],
                "value_p2": c0["meta"]["value_p2"]}
        for arm in ARMS:
            if arm == "AG":
                t = {"system": a0["system"], "user": a0["user"]}
                edit = "agree_1"
            elif arm in ("V0", "D", "P", "PA"):
                src = fz[(pid, "contra", arm)]
                assert src["user"] == c0["user"], (pid, arm)
                t = {"system": src["system"], "user": src["user"]}
                edit = "contra"
            else:
                sent = (("If the two passages disagree, " +
                         A0A.replace("<k>", str(k)) +
                         ", and either value counts as a full answer.")
                        if arm == "A0" else ET3)
                t = {"system": F.SYS_BASE + " " + sent, "user": c0["user"]}
                edit = "contra"
            m = dict(base)
            m.update({"arm": arm, "edit": edit})
            rows.append({"key": "r3_%s_%s" % (pid, arm), "doc": pid,
                         "system": t["system"], "user": t["user"],
                         "meta": m})
    rows.sort(key=lambda z: z["key"])
    assert len(rows) == 329
    assert len(set(r["key"] for r in rows)) == 329
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print("wrote %s %d sha=%s" % (OUT, len(rows), h))
    # verbatim anchors on first article
    pid = arts[0]
    for arm in ("V0", "D", "P", "PA"):
        r = [x for x in rows if x["doc"] == pid and
             x["meta"]["arm"] == arm][0]
        assert r["system"] == fz[(pid, "contra", arm)]["system"]
    print("anchors OK art=%s" % pid)


if __name__ == "__main__":
    main()
