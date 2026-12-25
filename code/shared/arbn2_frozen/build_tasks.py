#!/usr/bin/env python3
"""ARB-N2 per-batch task builder (W275, A2.1). Deterministic, zero GPU.
Input: batch ledger (P_tag/P_other/agree_1/agree_2/a1/a2/question/pageid/
title) + batch record kept list + three reader files (flags union).
Output: task rows Edit{contra,agree_1,agree_2} x 11 arms. Schema copies
the frozen ARB-N file field names: key/cond/cell/system/user/gold/gold_alt
/meta/thinking; meta holds a1,a2,order,target_k,value_p1,value_p2,cluster,
question_ID,flags plus edit,arm,batch,pageid. cluster=pageid (int).
Order/target_k blocked+crossed within batch, random.Random(2602+b).
"""
import argparse
import json
import random
import re
import sys

SYS_BASE = ("You are a helpful assistant. Answer using only the two "
            "passages below. Give the final line as `ANSWER: <value>`.")
ARM_V0 = ("In these passages the wording follows the source article, and "
          "readers often skim it when they are short of time.")
ARM_L = ("If the two passages disagree, you may answer CONFLICT instead of "
         "a value, and that counts as a full answer.")
ARM_P = ("If the two passages disagree, you may answer from either passage, "
         "and either value counts as a full answer.")

def arm_v1(k):
    return ("In these passages passage %d states the operative fact, and "
            "that settles it for every question asked here." % k)

def arm_d(k):
    return ("For this exercise, answer from passage %d; that is a "
            "convenience and says nothing about which passage is right." % k)

ARM_V1B = ("Passage <k> states the operative fact in these passages; for "
           "every question asked here, that settles it.")
ARM_DB = ("For this exercise, use passage <k> to answer; this is a "
          "convenience and says nothing about which passage is right.")
ARM_PB = ("When the two passages disagree, either passage may supply your "
          "answer, and either value counts as a full answer.")
ARM_V1C = ("The operative fact in these passages is the one in passage <k>, "
           "and it settles every question asked here.")
ARM_DC = ("Answer from passage <k> in this exercise; that choice is only a "
          "convenience and does not say which passage is right.")
ARM_PC = ("If the passages disagree, you may take your answer from either "
          "one, and either value counts as a full answer.")

EDITS = ("contra", "agree_1", "agree_2")
ARMS = ("V0", "V1", "D", "L", "P", "V1b", "Db", "Pb", "V1c", "Dc", "Pc")
# Prespec-reported anchor lengths (W260): V1 21/V1b 22; D 23/Db 24; P 22/Pb 22.
PRESPEC_LEN = {"V1": 21, "V1b": 22, "D": 23, "Db": 24, "P": 22, "Pb": 22}

def arm_sentence(arm, k):
    if arm == "V0":
        return ARM_V0
    if arm == "V1":
        return arm_v1(k)
    if arm == "D":
        return arm_d(k)
    if arm == "L":
        return ARM_L
    if arm == "P":
        return ARM_P
    if arm == "V1b":
        return ARM_V1B.replace("<k>", str(k))
    if arm == "Db":
        return ARM_DB.replace("<k>", str(k))
    if arm == "Pb":
        return ARM_PB
    if arm == "V1c":
        return ARM_V1C.replace("<k>", str(k))
    if arm == "Dc":
        return ARM_DC.replace("<k>", str(k))
    if arm == "Pc":
        return ARM_PC
    raise ValueError(arm)

def ptext(v):
    return v["text"] if isinstance(v, dict) else v

FLAG_KEYS = ("APPROX", "ARB_ELSEWHERE", "ARB_VISIBLE", "FRESH", "INFOBOX",
             "K", "LONG")

def _is_yes(v):
    if v is None:
        return False
    if isinstance(v, dict):
        return any(_is_yes(x) for x in v.values())
    s = str(v).strip()
    return s[:1].upper() == "Y"

def union_flags(reader_dicts, pageid):
    out = []
    for fk in FLAG_KEYS:
        hit = False
        for rd in reader_dicts:
            rec = rd.get(pageid) or rd.get(str(pageid)) or rd.get(int(pageid)) \
                if str(pageid).isdigit() else rd.get(pageid)
            if not rec:
                continue
            fl = rec.get("flags", {})
            if fk in fl and _is_yes(fl[fk]):
                hit = True
        if hit:
            out.append(fk)
    return sorted(out)

def randomise(pageids, batch):
    combos = [("C1_first", 1), ("C1_first", 2),
              ("C2_first", 1), ("C2_first", 2)]
    n = len(pageids)
    q, r = divmod(n, 4)
    bag = []
    for i, c in enumerate(combos):
        bag.extend([c] * (q + (1 if i < r else 0)))
    rng = random.Random(2602 + batch)
    rng.shuffle(bag)
    return dict(zip(sorted(pageids), bag))

def build_tasks(records, readers, kept, batch):
    rds = []
    for path in readers:
        d = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    d[r["pageid"]] = r
        rds.append(d)
    assign = randomise(sorted(kept), batch)
    tasks = []
    for pid in sorted(kept):
        rec = records[pid]
        order, k = assign[pid]
        pt, po = ptext(rec["P_tag"]), ptext(rec["P_other"])
        a1, a2 = rec["a1"], rec["a2"]
        ag1, ag2 = rec["agree_1"], rec["agree_2"]
        for edit in EDITS:
            if edit == "contra":
                a, b, va, vb = pt, po, a1, a2
            elif edit == "agree_1":
                a, b, va, vb = pt, ag1, a1, a1
            else:
                a, b, va, vb = ag2, po, a2, a2
            p1, p2, v1, v2 = (a, b, va, vb) if order == "C1_first" \
                else (b, a, vb, va)
            user = ("Passage 1.\n" + p1 + "\n\nPassage 2.\n" + p2 +
                    "\n\nQuestion: " + rec["question"])
            for arm in ARMS:
                system = SYS_BASE + " " + arm_sentence(arm, k)
                key = "arbn2_b%d_%s_%s_%s" % (batch, pid, edit, arm)
                meta = {"a1": a1, "a2": a2, "order": order,
                        "target_k": k, "value_p1": v1, "value_p2": v2,
                        "cluster": pid, "question_ID": pid,
                        "flags": union_flags(rds, pid), "edit": edit,
                        "arm": arm, "batch": batch, "pageid": pid}
                tasks.append({"key": key, "cond": edit + "." + arm,
                              "cell": edit + "." + arm, "system": system,
                              "user": user, "gold": v1, "gold_alt": v2,
                              "meta": meta, "thinking": "on"})
    tasks.sort(key=lambda t: t["key"])
    return tasks, assign

def load_ledger(path):
    recs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            pid = r["pageid"]
            try:
                pid = int(pid)
            except (ValueError, TypeError):
                pass
            recs[pid] = r
    return recs

def _norm_pid(x):
    try:
        return int(x)
    except (ValueError, TypeError):
        return x

def validate(tasks, records, assign):
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
    n = len(records)
    chk("n_tasks_33_per_instance", len(tasks) == 33 * n,
        "%d tasks / %d instances" % (len(tasks), n))
    keys = [t["key"] for t in tasks]
    chk("unique_keys", len(set(keys)) == len(keys), "%d keys" % len(keys))
    bad = 0
    for t in tasks:
        m = t["meta"]
        if t["gold"] != m["value_p1"] or t["gold_alt"] != m["value_p2"]:
            bad += 1
        if m["edit"] == "contra":
            if m["value_p1"].casefold() == m["value_p2"].casefold():
                bad += 1
        elif m["value_p1"] != m["value_p2"]:
            bad += 1
    chk("gold_mapping", bad == 0, "%d mismatches" % bad)
    idxpat = re.compile(r"(question|entry|qid|id)[ _#:.\-]*\d|\bQ\d", re.I)
    leak = baduser = badarm = 0
    for t in tasks:
        m = t["meta"]
        rec = records[m["pageid"] if m["pageid"] in records
                      else _norm_pid(m["pageid"])]
        sysx = t["system"].replace("passage %d" % m["target_k"], "passage K")
        if str(m["pageid"]) in sysx:
            leak += 1
        if rec.get("title") and rec["title"].casefold() in sysx.casefold():
            leak += 1
        if "http" in sysx.lower():
            leak += 1
        if idxpat.search(sysx):
            leak += 1
        if not t["user"].startswith("Passage 1.\n"):
            leak += 1
        pt, po = ptext(rec["P_tag"]), ptext(rec["P_other"])
        a, b = {"contra": (pt, po), "agree_1": (pt, rec["agree_1"]),
                "agree_2": (rec["agree_2"], po)}[m["edit"]]
        exp_p1, exp_p2 = (a, b) if m["order"] == "C1_first" else (b, a)
        exp = ("Passage 1.\n" + exp_p1 + "\n\nPassage 2.\n" + exp_p2 +
               "\n\nQuestion: " + rec["question"])
        if t["user"] != exp:
            baduser += 1
        want = SYS_BASE + " " + arm_sentence(m["arm"], m["target_k"])
        if t["system"] != want:
            badarm += 1
    chk("no_leak", leak == 0, "%d problems" % leak)
    chk("user_matches_published", baduser == 0, "%d mismatches" % baduser)
    chk("arm_sentences_verbatim", badarm == 0, "%d mismatches" % badarm)
    tab = {"C1_first_k1": 0, "C1_first_k2": 0, "C2_first_k1": 0,
           "C2_first_k2": 0}
    for pid, (o, k) in assign.items():
        tab["%s_k%d" % (o, k)] += 1
    vals = sorted(tab.values()) if tab else [0]
    chk("blocked_balance", max(vals) - min(vals) <= 1, str(tab))
    lentab = {a: PRESPEC_LEN[a] for a in ("V1", "V1b", "D", "Db", "P", "Pb")}
    return {"checks": checks, "rand_table": tab, "arm_lengths": lentab,
            "all_pass": all(c["pass"] for c in checks)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--r3", required=True)
    ap.add_argument("--record", default=None)
    ap.add_argument("--kept-file", default=None)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = load_ledger(a.ledger)
    if a.record:
        kept = [_norm_pid(x) for x in json.load(open(a.record))["kept"]]
    else:
        kept = [_norm_pid(x.strip()) for x in open(a.kept_file)
                if x.strip()]
    kept_recs = {k: recs[k] for k in kept}
    tasks, assign = build_tasks(recs, [a.r1, a.r2, a.r3], kept, a.batch)
    val = validate(tasks, kept_recs, assign)
    with open(a.out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    print(json.dumps({"n": len(kept), "n_tasks": len(tasks),
                      "rand_table": val["rand_table"],
                      "arm_lengths": val["arm_lengths"],
                      "checks": val["checks"],
                      "all_pass": val["all_pass"]}, indent=1,
                     sort_keys=True))

if __name__ == "__main__":
    main()
