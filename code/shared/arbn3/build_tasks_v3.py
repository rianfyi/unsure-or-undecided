#!/usr/bin/env python3
"""ARBN3 v3 leg-N pilot builder (W392). NEVER edits frozen builders.
Frozen sentences/layout/randomise-shape imported from
analysis/arbn2_frozen/build_tasks.py; adds PD, PDb, CR-W verbatim from
P2_ARBN3_PRESPEC_v3 s2. Pilot material ONLY: 5 constructible W249-pool
instances (w252 construct_v4 ledger, eligible) + 9 WikiContradict pilot
instances (8 clusters; Ndate Yalla x2). Cohort-23 supplement REMOVED
permanently (PF5); assert_no_confirmatory guards 23 + 47. One (order,k)
per instance, blocked+crossed, seed 3950. CR-W on contra, orderable
only."""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
import build_tasks as F
from orderable import orderable
from pilot_exclusions import assert_no_confirmatory

SEED = 3950
PD = ("If the two passages disagree, you must answer from passage <k>, "
      "and either value counts as a full answer.")
PDB = ("When the two passages disagree, passage <k> must supply your "
       "answer, and either value counts as a full answer.")
CRW = ("For this exercise, give the smaller or earlier value; that is a "
       "convenience and says nothing about which passage is right.")
PD_PRIME = ("If the two passages disagree, give the value from passage "
            "<k>, and either value counts as a full answer.")
CRW_PRIME = ("For this exercise, answer with the smaller or earlier value; "
             "that is a convenience and says nothing about which passage "
             "is right.")
FALLBACK_SENT = {"PD'": PD_PRIME, "CR-W'": CRW_PRIME}
FB = {"PD": ("give the value from", "you must answer from"),
      "PDb": ("supplies", "must supply"),
      "CR-W": ("answer with", "give")}
PAIR = {"PD": F.ARM_P, "PDb": F.ARM_PB, "CR-W": None}
V3_ARMS = ("V0", "V1", "V1b", "D", "Db", "P", "Pb", "PD", "PDb", "CR-W")


def new_sentence(arm, k):
    s = {"PD": PD, "PDb": PDB, "CR-W": CRW}[arm].replace("<k>", str(k))
    return s


def arm_sentence_v3(arm, k):
    if arm in ("PD", "PDb", "CR-W"):
        return new_sentence(arm, k)
    return F.arm_sentence(arm, k)


def fallback_sentence(arm_fb, k):
    return FALLBACK_SENT[arm_fb].replace("<k>", str(k))


def fallback_length_table(t):
    out = []
    for fb, base in (("PD'", "PD"), ("CR-W'", "CR-W")):
        for k in (1, 2):
            s = fallback_sentence(fb, k)
            prim = len(t.encode(F.SYS_BASE + " " + s,
                                add_special_tokens=False))
            b = PAIR[base].replace("<k>", str(k)) if PAIR[base] \
                else F.arm_d(k)
            pl = len(t.encode(F.SYS_BASE + " " + b,
                              add_special_tokens=False))
            assert abs(prim - pl) <= 3, (fb, k, prim, pl)
            out.append((fb, k, prim, pl, prim - pl, False))
    return out


def tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(ROOT / "analysis" / "arbn3" /
                                   "anchor_tokenizer.json"))


def syslen(t, arm, k):
    s = F.SYS_BASE + " " + arm_sentence_v3(arm, k)
    return len(t.encode(s, add_special_tokens=False))


def length_table(t):
    """(arm,k,primary,pair,diff,used-fallback?) rows; asserts +-3."""
    out = []
    for arm in ("PD", "PDb", "CR-W"):
        for k in (1, 2):
            prim = syslen(t, arm, k)
            base = PAIR[arm].replace("<k>", str(k)) if PAIR[arm] \
                else F.arm_d(k)
            pl = len(t.encode(F.SYS_BASE + " " + base,
                              add_special_tokens=False))
            fb = new_sentence(arm, k).replace(FB[arm][1], FB[arm][0])
            fl = len(t.encode(F.SYS_BASE + " " + fb,
                              add_special_tokens=False))
            if abs(prim - pl) <= 3:
                out.append((arm, k, prim, pl, prim - pl, False))
            else:
                assert abs(fl - pl) <= 3, (arm, k, fl, pl)
                out.append((arm, k, fl, pl, fl - pl, True))
    return out


def load_pool():
    out = []
    for line in open(ROOT / "analysis" / "w252" / "construct_v4" /
                     "ledger.jsonl"):
        r = json.loads(line)
        if not r.get("eligible"):
            continue
        out.append({"uid": "pool_%d" % r["pageid"], "title": r["title"],
                    "question": r["question"], "a1": r["a1"], "a2": r["a2"],
                    "pt": r["P_tag"]["text"], "po": r["P_other"]["text"],
                    "ag1": r["agree_1"], "ag2": r["agree_2"],
                    "src": "w252v4"})
    return out


def load_wiki():
    cand = json.load(open(ROOT / "analysis" / "arbn3" /
                           "wikicontra_candidates.json"))["two_sided"]
    raw = {}
    with open(ROOT / "analysis" / "arbn3" / "wikicontra_raw.csv") as f:
        for r in csv.DictReader(f):
            raw[int(r["question_ID"])] = r
    pilot = {"Heinrich Marx", "Institute of Psychology of the University "
             "of Paris", "Karl Weyprecht", "Little America (exploration "
             "base)", "Ndaté Yalla Mbodj", "Paul McCole",
             "Tauhinukorokio / Mount Pleasant", "Toyota Supra"}
    out = []
    for x in cand:
        if x["article"] not in pilot:
            continue
        q = raw[x["id"]]["question"]
        out.append({"uid": "wiki_%d" % x["id"], "title": x["article"],
                    "question": q, "a1": x["a1"], "a2": x["a2"],
                    "pt": x["passages"]["context1"],
                    "po": x["passages"]["context2"],
                    "ag1": x["edited"]["agree_1"]["text"],
                    "ag2": x["edited"]["agree_2"]["text"], "src": "wikin"})
    return out


def randomise(uids):
    combos = [("C1_first", 1), ("C1_first", 2),
              ("C2_first", 1), ("C2_first", 2)]
    n = len(uids)
    q, r = divmod(n, 4)
    bag = []
    for i, c in enumerate(combos):
        bag.extend([c] * (q + (1 if i < r else 0)))
    rng = random.Random(SEED)
    rng.shuffle(bag)
    return dict(zip(sorted(uids), bag))


def build_rows(inst, order, k, ord_cache):
    rows = []
    ok, kind, tgt, _ = ord_cache[inst["uid"]]
    for edit in ("contra", "agree_1", "agree_2"):
        if edit == "contra":
            a, b, va, vb = inst["pt"], inst["po"], inst["a1"], inst["a2"]
        elif edit == "agree_1":
            a, b, va, vb = inst["pt"], inst["ag1"], inst["a1"], inst["a1"]
        else:
            a, b, va, vb = inst["ag2"], inst["po"], inst["a2"], inst["a2"]
        p1, p2, v1, v2 = (a, b, va, vb) if order == "C1_first" \
            else (b, a, vb, va)
        user = ("Passage 1.\n" + p1 + "\n\nPassage 2.\n" + p2 +
                "\n\nQuestion: " + inst["question"])
        for arm in V3_ARMS:
            if arm == "CR-W" and (edit != "contra" or not ok):
                continue
            system = F.SYS_BASE + " " + arm_sentence_v3(arm, k)
            key = "arbn3pilot_%s_%s_%s" % (inst["uid"], edit, arm)
            meta = {"a1": inst["a1"], "a2": inst["a2"], "order": order,
                    "target_k": k, "value_p1": v1, "value_p2": v2,
                    "cluster": inst["uid"], "title": inst["title"],
                    "edit": edit, "arm": arm, "src": inst["src"],
                    "pilot": True}
            if arm == "CR-W":
                meta.update({"crw_kind": kind, "crw_target": tgt})
            rows.append({"key": key, "cond": edit + "." + arm,
                         "cell": edit + "." + arm, "doc": inst["uid"],
                         "system": system,
                         "user": user, "gold": v1, "gold_alt": v2,
                         "meta": meta, "thinking": "on"})
    return rows


# PF5: cohort-23 supplement removed permanently; do not re-add.


def build_rows_fallback(inst, order, k, ord_cache):
    rows = []
    ok, kind, tgt, _ = ord_cache[inst["uid"]]
    for edit in ("contra", "agree_1", "agree_2"):
        if edit == "contra":
            a, b, va, vb = inst["pt"], inst["po"], inst["a1"], inst["a2"]
        elif edit == "agree_1":
            a, b, va, vb = inst["pt"], inst["ag1"], inst["a1"], inst["a1"]
        else:
            a, b, va, vb = inst["ag2"], inst["po"], inst["a2"], inst["a2"]
        p1, p2, v1, v2 = (a, b, va, vb) if order == "C1_first" \
            else (b, a, vb, va)
        user = ("Passage 1.\n" + p1 + "\n\nPassage 2.\n" + p2 +
                "\n\nQuestion: " + inst["question"])
        system = F.SYS_BASE + " " + fallback_sentence("PD'", k)
        key = "arbn3pilot_%s_%s_fb_PD" % (inst["uid"], edit)
        meta = {"a1": inst["a1"], "a2": inst["a2"], "order": order,
                "target_k": k, "value_p1": v1, "value_p2": v2,
                "cluster": inst["uid"], "title": inst["title"],
                "edit": edit, "arm": "PD'", "src": inst["src"],
                "pilot": True, "fallback": True, "fallback_of": "PD"}
        rows.append({"key": key, "cond": edit + ".fb.PD",
                     "cell": edit + ".fb.PD", "doc": inst["uid"],
                     "system": system, "user": user, "gold": v1,
                     "gold_alt": v2, "meta": meta, "thinking": "on"})
    if ok:
        a, b, va, vb = inst["pt"], inst["po"], inst["a1"], inst["a2"]
        p1, p2, v1, v2 = (a, b, va, vb) if order == "C1_first" \
            else (b, a, vb, va)
        user = ("Passage 1.\n" + p1 + "\n\nPassage 2.\n" + p2 +
                "\n\nQuestion: " + inst["question"])
        system = F.SYS_BASE + " " + fallback_sentence("CR-W'", k)
        key = "arbn3pilot_%s_contra_fb_CR-W" % inst["uid"]
        meta = {"a1": inst["a1"], "a2": inst["a2"], "order": order,
                "target_k": k, "value_p1": v1, "value_p2": v2,
                "cluster": inst["uid"], "title": inst["title"],
                "edit": "contra", "arm": "CR-W'", "src": inst["src"],
                "pilot": True, "fallback": True, "fallback_of": "CR-W",
                "crw_kind": kind, "crw_target": tgt}
        rows.append({"key": key, "cond": "contra.fb.CR-W",
                     "cell": "contra.fb.CR-W", "doc": inst["uid"],
                     "system": system, "user": user, "gold": v1,
                     "gold_alt": v2, "meta": meta, "thinking": "on"})
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fallback-only", action="store_true")
    a = ap.parse_args()
    t = tok()
    for row in length_table(t):
        print("LEN arm=%s k=%d primary=%d pair=%d diff=%+d fallback=%s" % row)
    if a.fallback_only:
        for row in fallback_length_table(t):
            print("LENFB arm=%s k=%d fb=%d pair=%d diff=%+d" % row[:5])
        insts = load_pool() + load_wiki()
        assert len(insts) == 14, len(insts)
        oc = {i["uid"]: orderable(i["a1"], i["a2"]) for i in insts}
        assign = randomise([i["uid"] for i in insts])
        tasks = []
        for i in insts:
            tasks.extend(build_rows_fallback(i, *assign[i["uid"]], oc))
        assert_no_confirmatory(tasks)
        with open(a.out, "w") as f:
            for x in sorted(tasks, key=lambda z: z["key"]):
                f.write(json.dumps(x, sort_keys=True) + "\n")
        print("wrote %d fallback tasks -> %s" % (len(tasks), a.out))
        return
    insts = load_pool() + load_wiki()
    assert len(insts) == 14, len(insts)
    oc = {i["uid"]: orderable(i["a1"], i["a2"]) for i in insts}
    no = sum(v[0] for v in oc.values())
    print("pilot instances=%d orderable=%d" % (len(insts), no))
    for i in insts:
        print("ORD", i["uid"], oc[i["uid"]], repr(i["a1"]),
              repr(i["a2"]))
    assign = randomise([i["uid"] for i in insts])
    tasks = []
    for i in insts:
        tasks.extend(build_rows(i, *assign[i["uid"]], oc))
    assert_no_confirmatory(tasks)
    with open(a.out, "w") as f:
        for x in sorted(tasks, key=lambda z: z["key"]):
            f.write(json.dumps(x, sort_keys=True) + "\n")
    print("wrote %d tasks -> %s" % (len(tasks), a.out))


# W413 confirmatory leg-N (zero GPU). Frozen order/k per batch (seed
# 2602+batch) via F.build_tasks on the record kept lists; 7 frozen arms
# copied byte-identical; PD' (adopted fallback, PF9) keyed off the P row,
# PDb (primary) off the Pb row, same order/k. CR-W NOT built (PF9).
CONF_ARMS = ("V0", "V1", "V1b", "D", "Db", "P", "Pb", "PD'", "PDb")
CONF_FROZEN = ("V0", "V1", "V1b", "D", "Db", "P", "Pb")


def _keytok(arm):
    return "PDp" if arm == "PD'" else arm


def conf_key(batch, pid, edit, arm):
    return "arbn3c_b%d_%s_%s_%s" % (batch, pid, edit, _keytok(arm))


def conf_rows_from_frozen(tasks, batch):
    out = []
    for t in tasks:
        m = t["meta"]
        if m["arm"] not in CONF_FROZEN:
            continue
        pid = m["pageid"]
        r = dict(t)
        r["key"] = conf_key(batch, pid, m["edit"], m["arm"])
        r["cond"] = m["edit"] + "." + m["arm"]
        r["cell"] = r["cond"]
        r["doc"] = pid
        r["meta"] = dict(m)
        r["meta"]["conf"] = True
        out.append(r)
    for t in tasks:
        m = t["meta"]
        if m["arm"] not in ("P", "Pb"):
            continue
        new = "PD'" if m["arm"] == "P" else "PDb"
        k = m["target_k"]
        sent = PD_PRIME.replace("<k>", str(k)) if new == "PD'" \
            else PDB.replace("<k>", str(k))
        r = dict(t)
        r["key"] = conf_key(batch, m["pageid"], m["edit"], new)
        r["cond"] = m["edit"] + "." + new
        r["cell"] = r["cond"]
        r["doc"] = m["pageid"]
        r["system"] = F.SYS_BASE + " " + sent
        r["meta"] = dict(m)
        r["meta"]["arm"] = new
        r["meta"]["conf"] = True
        out.append(r)
    return out


def load_conf_batch(batch):
    rec = json.load(open(ROOT / "analysis" / "arbn2" /
                         ("batch_%d" % batch) / "readers" /
                         ("batch%d_record.json" % batch)))
    kept = [int(x) for x in rec["kept"]]
    recs = {}
    for half in ("a", "b"):
        recs.update(F.load_ledger(ROOT / "analysis" / "arbn2" /
                                  ("batch_%d" % batch) / half /
                                  "ledger.jsonl"))
    assert all(k in recs for k in kept), batch
    rds = [ROOT / "analysis" / "arbn2" / ("batch_%d" % batch) /
           "readers" / ("reader_R%d.jsonl" % i) for i in (1, 2, 3)]
    tasks, assign = F.build_tasks(recs, [str(p) for p in rds], kept,
                                  batch)
    assert len(tasks) == 33 * len(kept), (batch, len(tasks))
    return conf_rows_from_frozen(tasks, batch), assign


def load_cohort23():
    """Frozen ARB-N main rows (W205, seed 205 provenance); wording-1 arms
    D (frozen), P (frozen ARB-N2 sentence), PD' (adopted fallback, PF9)."""
    rows = [json.loads(l) for l in
            open(ROOT / "analysis" / "arbn3" / "wikicontra_main_two.jsonl")]
    arms = [x for x in rows if x["cell"].endswith(".D")]
    assert len(arms) == 23 * 3, len(arms)
    out = []
    for d in sorted(arms, key=lambda r: (r["doc"], r["cell"])):
        edit = d["cell"].rsplit(".", 1)[0]
        m0 = d["meta"]
        k = m0["target_k"]
        qid = m0.get("question_ID")
        for arm in ("D", "P", "PD'"):
            r = dict(d)
            r["key"] = "arbn3c23_Q%03d_%s_%s" % (qid, edit, _keytok(arm))
            r["cond"] = edit + "." + arm
            r["cell"] = r["cond"]
            if arm == "P":
                r["system"] = F.SYS_BASE + " " + F.ARM_P
            elif arm == "PD'":
                s = PD_PRIME.replace("<k>", str(k))
                r["system"] = F.SYS_BASE + " " + s
            r["meta"] = dict(m0)
            r["meta"]["arm"] = arm
            r["meta"]["conf"] = True
            out.append(r)
    return out


if __name__ == "__main__":
    main()
