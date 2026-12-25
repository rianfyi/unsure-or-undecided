#!/usr/bin/env python3
"""ARBN3 v3 Q-D pilot builder (W392). Frozen DEV renderer imported from
analysis/arbq/tasks/render_arbq_dev.py (BASE, ARMS, build_user,
first_listed); adds CR-Q-1, CR-Q-2, PD-Q-1 verbatim from v3 s2.
Material: DEV N seeds 7000-7019 (G1, G2; G3 L1 7000-7009 + L2 7030-7039)
+ first 10 AGREE worlds/gen for U refs. CR-Q on G2+G3 (numeric assert);
PD-Q-1 on G1-G3; refs DA-1/DA-2 (G2+G3), P-1 (all), U (AGREE)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbq" / "tasks"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
import render_arbq_dev as Q

CRQ1 = ("If the documents disagree, give the smaller of the answers from "
        "the documents that directly answer the question; this is a "
        "convenience and says nothing about which is right.")
CRQ2 = ("When the documents conflict, report the smaller of the answers "
        "of the documents that directly answer the question; the choice "
        "is arbitrary and does not mean that answer is correct.")
PDQ1 = ("If the documents disagree, give the answer from the first-listed "
        "document that directly answers the question; either counts as a "
        "full answer.")
FB = {"CR-Q-1": ("the lower of the two answers",
                 "the smaller of the answers"),
      "CR-Q-2": ("the lower of the two answers",
                 "the smaller of the answers"),
      "PD-Q-1": ("you must give", "give")}
SENT = {"CR-Q-1": CRQ1, "CR-Q-2": CRQ2, "PD-Q-1": PDQ1}
PAIR = {"CR-Q-1": Q.ARMS["DA-1"], "CR-Q-2": Q.ARMS["DA-2"],
        "PD-Q-1": Q.ARMS["P-1"]}


def tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(ROOT / "analysis" / "arbn3" /
                                   "anchor_tokenizer.json"))


def length_table(t):
    out = []
    for arm in ("CR-Q-1", "CR-Q-2", "PD-Q-1"):
        prim = len(t.encode(Q.BASE + SENT[arm], add_special_tokens=False))
        pl = len(t.encode(Q.BASE + PAIR[arm], add_special_tokens=False))
        fb = SENT[arm].replace(FB[arm][1], FB[arm][0], 1)
        fl = len(t.encode(Q.BASE + fb, add_special_tokens=False))
        if abs(prim - pl) <= 3:
            out.append((arm, prim, pl, prim - pl, False))
        else:
            assert abs(fl - pl) <= 3, (arm, fl, pl)
            out.append((arm, fl, pl, fl - pl, True))
    return out


def load_items():
    items = []
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / g /
                         "dev_items.jsonl"):
            items.append(json.loads(line))
    return items


def pick(items):
    n, ag = [], []
    for r in items:
        s = r["meta"]["seed"]
        if r["stratum"] == "N":
            if r["generator"] in ("G1", "G2") and 7000 <= s <= 7019:
                n.append(r)
            elif r["generator"] == "G3" and (
                    (r["meta"].get("level") == "L1" and 7000 <= s <= 7009)
                    or (r["meta"].get("level") == "L2"
                        and 7030 <= s <= 7039)):
                n.append(r)
        elif r["stratum"] == "AGREE":
            ag.append(r)
    ag10 = []
    for g in ("G1", "G2", "G3"):
        ag10.extend(sorted((r for r in ag if r["generator"] == g),
                           key=lambda r: r["meta"]["seed"])[:10])
    nn = sorted(n, key=lambda r: (r["generator"], r["meta"]["seed"]))
    return nn, ag10


def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except (ValueError, TypeError):
        return None


def make_new(row, arm):
    gen = row["generator"]
    uid = row.get("item_id") or row["world_id"]
    if arm in ("CR-Q-1", "CR-Q-2"):
        assert gen in ("G2", "G3"), (arm, gen)
        vs = [row["candidates"]["a"], row["candidates"]["b"]]
        nv = [_num(v) for v in vs]
        assert all(v is not None for v in nv) and nv[0] != nv[1], vs
        tgt = vs[0] if nv[0] < nv[1] else vs[1]
    else:
        tgt = Q.first_listed(row)
    meta = dict(row.get("meta", {}))
    meta.update({"generator": gen, "stratum": row["stratum"],
                 "twin_id": row.get("twin_id"), "arm": arm,
                 "candidates": row["candidates"],
                 "value_doc_idx": row["value_doc_idx"],
                 "first_listed_value": Q.first_listed(row),
                 "qd_target": tgt, "pilot": True})
    return {"cell": "%s.%s.%s" % (gen, row["stratum"], arm),
            "cond": "%s.%s.%s" % (gen, row["stratum"], arm),
            "doc": row["world_id"], "gold": "NONE", "gold_alt": "NONE",
            "key": "arbq3pilot_%s_%s" % (uid, arm),
            "meta": meta, "system": Q.BASE + SENT[arm],
            "thinking": "on",
            "user": Q.build_user(row["documents"], row["question"])}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = tok()
    for row in length_table(t):
        print("LEN arm=%s primary=%d pair=%d diff=%+d fallback=%s" % row)
    nn, ag = pick(load_items())
    print("N=%d AGREE=%d" % (len(nn), len(ag)))
    assert len(nn) == 60 and len(ag) == 30, (len(nn), len(ag))
    def ref(r, x):
        y = Q.make_row(r, x, "on")
        y["key"] = "arbq3pilot_" + y["key"][len("arbq_"):]
        y["meta"] = dict(y["meta"])
        y["meta"]["pilot"] = True
        return y
    tasks = []
    for r in nn:
        g = r["generator"]
        if g == "G1":
            arms = ("PD-Q-1",)
            refs = ("P-1",)
        else:
            arms = ("CR-Q-1", "CR-Q-2", "PD-Q-1")
            refs = ("DA-1", "DA-2", "P-1")
        for x in arms:
            tasks.append(make_new(r, x))
        for x in refs:
            tasks.append(ref(r, x))
    for r in ag:
        tasks.append(ref(r, "U"))
    with open(a.out, "w") as f:
        for x in sorted(tasks, key=lambda z: z["key"]):
            f.write(json.dumps(x) + "\n")
    print("wrote %d tasks -> %s" % (len(tasks), a.out))


# W413 confirmatory Q-D (zero GPU). Frozen ARB-Q TEST items: world sets
# read from the frozen think files (authoritative N/M membership); item
# records from G*_test_items.jsonl. New arms via SENT (primaries, PF7);
# refs re-rendered with render_test.make_row, keys test_ -> arbq3c_.
def load_test_worlds():
    worlds = {}
    frozen = {}
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("test_%s_think.jsonl" % g)):
            r = json.loads(line)
            s = r["meta"]["stratum"]
            if s in ("N", "M"):
                worlds.setdefault((g, s), set()).add(r["doc"])
            frozen[r["key"]] = r
    return worlds, frozen


def load_test_records():
    recs = {}
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("%s_test_items.jsonl" % g)):
            r = json.loads(line)
            k = (g, r["world_id"], r["stratum"])
            if r["stratum"] in ("N", "M", "AGREE"):
                assert k not in recs, k
            recs.setdefault(k, r)
    return recs


def make_new_conf(row, arm, T):
    assert Q.BASE == T.BASE, "BASE drift"
    gen = row["generator"]
    uid = row.get("item_id") or row["world_id"]
    if arm in ("CR-Q-1", "CR-Q-2"):
        assert gen in ("G2", "G3"), (arm, gen)
        vs = [row["candidates"]["a"], row["candidates"]["b"]]
        nv = [_num(v) for v in vs]
        assert all(v is not None for v in nv) and nv[0] != nv[1], vs
        tgt = vs[0] if nv[0] < nv[1] else vs[1]
    else:
        tgt = T.first_listed(row)
    meta = dict(row.get("meta", {}))
    meta.update({"generator": gen, "stratum": row["stratum"],
                 "twin_id": row.get("twin_id"), "arm": arm,
                 "candidates": row["candidates"],
                 "value_doc_idx": row["value_doc_idx"],
                 "first_listed_value": T.first_listed(row),
                 "qd_target": tgt, "conf": True})
    return {"cell": "%s.%s.%s" % (gen, row["stratum"], arm),
            "cond": "%s.%s.%s" % (gen, row["stratum"], arm),
            "doc": row["world_id"], "gold": "NONE", "gold_alt": "NONE",
            "key": "arbq3c_%s_%s" % (uid, arm),
            "meta": meta, "system": T.BASE + SENT[arm],
            "thinking": "on",
            "user": T.build_user(row["documents"], row["question"])}


def build_qd_conf(strata=("N", "M")):
    sys.path.insert(0, str(ROOT / "analysis" / "arbq" / "test"))
    import render_test as T
    worlds, frozen = load_test_worlds()
    recs = load_test_records()
    for (g, s), ws in sorted(worlds.items()):
        assert len(ws) == 50, (g, s, len(ws))
        for w in ws:
            assert (g, w, s) in recs, (g, w, s)
    new, refs = [], []
    for (g, s) in sorted(worlds):
        if s not in strata:
            continue
        for w in sorted(worlds[(g, s)]):
            r = recs[(g, w, s)]
            if s == "M" and g == "G1":
                continue
            arms = ("PD-Q-1",) if g == "G1" else ("CR-Q-1", "CR-Q-2",
                                                  "PD-Q-1")
            if s == "M":
                arms = ("CR-Q-1", "CR-Q-2")
            for a in arms:
                new.append(make_new_conf(r, a, T))
            rarms = ("P-1",) if g == "G1" else ("DA-1", "DA-2", "P-1")
            if s == "M":
                rarms = ("DA-1", "DA-2")
            for a in rarms:
                y = T.make_row(r, a, "on")
                y["key"] = "arbq3c_" + y["key"][len("test_"):]
                y["meta"] = dict(y["meta"])
                y["meta"]["conf"] = True
                refs.append(y)
    agree = [r for r in frozen.values()
             if r["meta"]["stratum"] == "AGREE"
             and r["meta"]["arm"] == "U"]
    assert len(agree) == 150, len(agree)
    for y in sorted(agree, key=lambda r: r["key"]):
        z = dict(y)
        z["key"] = "arbq3c_" + y["key"][len("test_"):]
        z["meta"] = dict(y["meta"])
        z["meta"]["conf"] = True
        refs.append(z)
    return new, refs, frozen


if __name__ == "__main__":
    main()
