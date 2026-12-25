#!/usr/bin/env python3
"""W418 v3.3 CORE pilot builder (PF11: PA, PAb). Frozen bases untouched.
Sentences verbatim B1; same 14 instances + order/k (3950) as v3."""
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

PA = ("If the two passages disagree, passage <k> states the operative "
      "fact, and either value counts as a full answer.")
PAB = ("When the two passages disagree, the operative fact is in passage "
       "<k>, and either value counts as a full answer.")
PA_FB = ("If the two passages disagree, only passage <k> states the "
         "operative fact, and either value counts as a full answer.")
PAB_FB = ("When the two passages disagree, the operative fact is only in "
          "passage <k>, and either value counts as a full answer.")
SENT = {"PA": PA, "PAb": PAB}
FB = {"PA": PA_FB, "PAb": PAB_FB}
ARMS = ("PA", "PAb")
PAIRS = {"PA": (F.ARM_P, V3.PD), "PAb": (F.ARM_PB, V3.PDB, PA)}


def tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(ROOT / "analysis" / "arbn3" /
                                   "anchor_tokenizer.json"))


def sl(t, sent, k):
    return len(t.encode(F.SYS_BASE + " " + sent.replace("<k>", str(k)),
                        add_special_tokens=False))


def length_table(t):
    out = []
    for arm in ARMS:
        for k in (1, 2):
            for p in PAIRS[arm]:
                pl = sl(t, p, k)
                assert abs(sl(t, SENT[arm], k) - pl) <= 3, (arm, k, pl)
                assert abs(sl(t, FB[arm], k) - pl) <= 3, ("FB", arm, k)
                out.append((arm, k, sl(t, SENT[arm], k), pl))
    return out


def build_rows(inst, order, k, oc, arm):
    rows = []
    for edit in ("contra", "agree_1", "agree_2"):
        a, b, va, vb = inst["pt"], inst["po"], inst["a1"], inst["a2"]
        if edit == "agree_1":
            a, b, va, vb = inst["pt"], inst["ag1"], inst["a1"], inst["a1"]
        elif edit == "agree_2":
            a, b, va, vb = inst["ag2"], inst["po"], inst["a2"], inst["a2"]
        p1, p2, v1, v2 = (a, b, va, vb) if order == "C1_first" \
            else (b, a, vb, va)
        user = ("Passage 1.\n" + p1 + "\n\nPassage 2.\n" + p2 +
                "\n\nQuestion: " + inst["question"])
        meta = {"a1": inst["a1"], "a2": inst["a2"], "order": order,
                "target_k": k, "value_p1": v1, "value_p2": v2,
                "cluster": inst["uid"], "title": inst["title"],
                "edit": edit, "arm": arm, "src": inst["src"], "pilot": True}
        rows.append({"key": "arbn3pilot18_%s_%s_%s" % (inst["uid"], edit,
                                                       arm),
                     "cond": edit + "." + arm, "cell": edit + "." + arm,
                     "doc": inst["uid"], "system": F.SYS_BASE + " " +
                     SENT[arm].replace("<k>", str(k)), "user": user,
                     "gold": v1, "gold_alt": v2, "meta": meta,
                     "thinking": "on"})
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = tok()
    assert len(length_table(t)) == 10
    insts = V3.load_pool() + V3.load_wiki()
    assert len(insts) == 14, len(insts)
    oc = {i["uid"]: orderable(i["a1"], i["a2"]) for i in insts}
    ag = V3.randomise([i["uid"] for i in insts])
    tasks = [r for i in insts for arm in ARMS
             for r in build_rows(i, *ag[i["uid"]], oc, arm)]
    assert len(tasks) == 84, len(tasks)
    assert_no_confirmatory(tasks)
    assert len(set(x["key"] for x in tasks)) == 84
    with open(a.out, "w") as f:
        for x in sorted(tasks, key=lambda z: z["key"]):
            f.write(json.dumps(x, sort_keys=True) + "\n")
    print("wrote %d tasks -> %s" % (len(tasks), a.out))


if __name__ == "__main__":
    main()
