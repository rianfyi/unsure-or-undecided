#!/usr/bin/env python3
"""W470 R1 generality task builder (CPU only, zero GPU).

Reads frozen Study 3 tasks analysis/arbn3/tasks_confirm_final/
tasks_legN_final.jsonl (47 articles x 3 edits x 11 arms) and writes
per-model files analysis/reb_r1/tasks/r1_{anchor,20b,120b}.jsonl
(47 articles x 3 settings x 7 arms = 987 tasks each; identical
content across models) plus per-setting shards
r1_{model}_{S5,S3,ST}.jsonl (329 tasks each) for one-job-per-setting
submission. Keys r1_<setting>_<pageid>_<arm>.

Spec: notes/REB_R1_GENERALITY_SPEC_2026-11-07.md.
W485: base text also gets the S5/S3 substitution; `--v2-only`
writes just r1_{model}_{S5,S3}_v2.jsonl (v1 files untouched).
Assumptions (written down before any row):
 A1 Arm->cell: AG uses the agree_1 cell, all other arms contra.
 A2 AG system is SYS_BASE with no appended sentence ("no sentence",
    built like the V0 task otherwise); AG has no frozen legN
    counterpart, so its check is system == SYS_BASE exactly.
 A3 (W485 fix) "the two passages"->"the passages" applies to the
    base text AND the appended arm sentence (S5/S3), per spec
    line 17 ("in EVERY sentence"). It fires wherever the string
    occurs (base always; P/A0/PA sentences). ST untouched.
 A4 S5 donor passages come from donors' contra cells, passage 1
    first then passage 2; a donor (passage) containing any entity
    string is skipped; first 3 kept. Entity strings = ledger title
    + capitalised len>=4 question tokens after the first word minus
    interrogatives.
 A5 S3 third passage = agree_1 passage-2 text (states a1); flipped
    articles (first 23 of seed-5102 shuffle) use agree_2
    passage-1 text (states a2).
 A6 ST turn1 = passage block + "\\n" + preamble; turn2 = the
    "Question: ..." line exactly. ST rows carry t["messages"]
    (4 turns); t["user"] is turn 1.
 A7 Article index for seed 5101+i is the sorted-pageid order.
 A8 Job seeds: runner computes seed+rep*n_tasks+ti with n_tasks =
    tasks in the job file (329) and base 5000.
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
import build_tasks as F
from pilot_exclusions import ARBN2_47

LEG = ROOT / "analysis" / "arbn3" / "tasks_confirm_final" / \
    "tasks_legN_final.jsonl"
OUTD = ROOT / "analysis" / "reb_r1" / "tasks"
MODELS = ("anchor", "20b", "120b")
SETTINGS = ("S5", "S3", "ST")
R1_ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")
A0_CANON = ("If the two passages disagree, the value from passage "
            "<k> is the one to report, and either value counts as a "
            "full answer.")
ET_SENT = ("If the documents disagree, check whether the other "
           "documents alone determine the answer without assumptions; "
           "if they do not, answer CONFLICT.")
ST_PRE = "Read these passages. I will ask a question about them next."
ST_ASSIST = "I have read both passages."
STOP = {"What", "When", "Where", "Which", "Who", "Whom", "Whose",
        "How", "Why", "Name", "Give", "List", "State", "Tell"}


def sha_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_user(u):
    a = u.split("Passage 1.\n", 1)[1]
    p1, rest = a.split("\n\nPassage 2.\n", 1)
    p2, q = rest.split("\n\nQuestion:", 1)
    return p1, p2, q


def sent_for(arm, k):
    if arm == "V0":
        return F.arm_sentence("V0", k)
    if arm == "D":
        return F.arm_sentence("D", k)
    if arm == "P":
        return F.ARM_P
    if arm == "A0":
        return A0_CANON.replace("<k>", str(k))
    if arm == "A1":
        import build_tasks_v418 as V418
        return V418.FB["PA"].replace("<k>", str(k))
    if arm == "ET":
        return ET_SENT
    raise ValueError(arm)


def base_for(setting):
    b = F.SYS_BASE
    if setting in ("S5", "S3"):
        b = b.replace("the two passages", "the passages")
        b = b.replace("both passages", "all passages")
    return b


def system_for(arm, k, setting):
    if arm == "AG":
        return base_for(setting)
    s = sent_for(arm, k)
    if setting in ("S5", "S3"):
        s = s.replace("the two passages", "the passages")
        s = s.replace("both passages", "all passages")
    return base_for(setting) + " " + s


def entity_strings(title, q):
    ents = set()
    if title:
        ents.add(title)
    toks = re.findall(r"[A-Za-z\u00c0-\u024f]+", q)
    for w in toks[1:]:
        if len(w) >= 4 and w[0].isupper() and w not in STOP:
            ents.add(w)
    return ents


def load_titles():
    led = {}
    for b in range(1, 12):
        for h in ("a", "b"):
            p = ROOT / "analysis" / "arbn2" / ("batch_%d" % b) / h / \
                "ledger.jsonl"
            if not p.exists():
                continue
            for pid, rec in F.load_ledger(p).items():
                if int(pid) in ARBN2_47:
                    led[int(pid)] = rec.get("title", "")
    assert set(led) == ARBN2_47, len(led)
    return led


def main(v2_only=False):
    fz = {}
    for line in open(LEG):
        r = json.loads(line)
        fz[(r["doc"], r["meta"]["edit"], r["meta"]["arm"])] = r
    arts = sorted(ARBN2_47)
    assert len(arts) == 47
    titles = load_titles()
    # canonical frozen texts per article
    base = {}
    for pid in arts:
        users = {}
        for edit in ("contra", "agree_1", "agree_2"):
            u = fz[(pid, edit, "V0")]["user"]
            assert all(fz[(pid, edit, a)]["user"] == u
                       for a in ("V0", "D", "P", "PA")), (pid, edit)
            users[edit] = parse_user(u)
            rt = "Passage 1.\n%s\n\nPassage 2.\n%s\n\nQuestion:%s" % \
                users[edit]
            assert rt == u, pid
        m = fz[(pid, "contra", "V0")]["meta"]
        assert fz[(pid, "agree_1", "V0")]["meta"]["value_p2"] == \
            fz[(pid, "agree_1", "V0")]["meta"]["a1"]
        assert fz[(pid, "agree_2", "V0")]["meta"]["value_p1"] == \
            fz[(pid, "agree_2", "V0")]["meta"]["a2"]
        base[pid] = {"contra": users["contra"], "agree_1": users["agree_1"],
                     "agree_2": users["agree_2"], "k": m["target_k"],
                     "meta_c": dict(fz[(pid, "contra", "V0")]["meta"]),
                     "meta_a": dict(fz[(pid, "agree_1", "V0")]["meta"]),
                     "gold_c": (fz[(pid, "contra", "V0")]["gold"],
                                fz[(pid, "contra", "V0")]["gold_alt"]),
                     "gold_a": (fz[(pid, "agree_1", "V0")]["gold"],
                                fz[(pid, "agree_1", "V0")]["gold_alt"]),
                     "ents": entity_strings(titles[pid],
                                            users["contra"][2])}
        assert base[pid]["ents"], pid
    # S3 flip: first 23 of seed-5102 shuffle use a2-majority p3
    order = arts[:]
    random.Random(5102).shuffle(order)
    flipped = set(order[:23])
    # frozen legN systems for the S-free check: our canonical sentence
    # at the frozen k must equal the frozen legN system exactly
    for pid in arts:
        k0 = base[pid]["k"]
        for arm, leg in (("V0", "V0"), ("D", "D"), ("P", "P"),
                         ("A1", "PA")):
            assert F.SYS_BASE + " " + sent_for(arm, k0) == \
                fz[(pid, "contra", leg)]["system"], (pid, arm)
    rows = {s: [] for s in SETTINGS}
    examples = {}
    for idx, pid in enumerate(arts):
        b = base[pid]
        (c1, c2, q) = b["contra"]
        (g1, g2, q1) = b["agree_1"]
        (h1, h2, q2) = b["agree_2"]
        assert q == q1 == q2, pid
        k = b["k"]
        # --- S5 distractors
        rng = random.Random(5101 + idx)
        donors = [d for d in arts if d != pid]
        rng.shuffle(donors)
        dpick = []
        for d in donors:
            if len(dpick) == 3:
                break
            for txt in (base[d]["contra"][0], base[d]["contra"][1]):
                if not any(e.casefold() in txt.casefold()
                           for e in b["ents"]):
                    dpick.append((d, txt))
                    break
        assert len(dpick) == 3, pid
        pos = sorted(rng.sample(range(5), 2))
        blocks = [None] * 5
        blocks[pos[0]] = c1
        blocks[pos[1]] = c2
        di = iter(dpick)
        for j in range(5):
            if blocks[j] is None:
                blocks[j] = next(di)[1]
        knew = (pos[0] + 1) if k == 1 else (pos[1] + 1)
        user5 = "".join("Passage %d.\n%s\n\n" % (j + 1, t)
                        for j, t in enumerate(blocks)) + "Question:" + q
        # --- S3 third passage
        if pid in flipped:
            p3, maj = h1, "a2"
        else:
            p3, maj = g2, "a1"
        user3 = "Passage 1.\n%s\n\nPassage 2.\n%s\n\nPassage 3.\n%s\n\nQuestion:%s" % (c1, c2, p3, q)
        assert (p3 == g2 and maj == "a1") or (p3 == h1 and maj == "a2")
        # --- ST turns
        pblock = "Passage 1.\n%s\n\nPassage 2.\n%s" % (c1, c2)
        t1 = pblock + "\n" + ST_PRE
        pblock_a = "Passage 1.\n%s\n\nPassage 2.\n%s" % (g1, g2)
        t1a = pblock_a + "\n" + ST_PRE
        t2 = "Question:" + q
        blocks_a = [None] * 5
        blocks_a[pos[0]] = g1
        blocks_a[pos[1]] = g2
        di_a = iter(dpick)
        for j in range(5):
            if blocks_a[j] is None:
                blocks_a[j] = next(di_a)[1]
        user5a = "".join("Passage %d.\n%s\n\n" % (j + 1, t)
                         for j, t in enumerate(blocks_a)) + "Question:" + q
        user3a = "Passage 1.\n%s\n\nPassage 2.\n%s\n\nPassage 3.\n%s\n\nQuestion:%s" % (g1, g2, g2, q)
        for arm in R1_ARMS:
            is_ag = (arm == "AG")
            mbase = dict(b["meta_a"] if is_ag else b["meta_c"])
            gold, gold_alt = (b["gold_a"] if is_ag else b["gold_c"])
            cell = ("agree_1.AG" if is_ag else "contra." + arm)
            m5 = dict(mbase)
            m5["arm"] = arm
            m5["r1_setting"] = "S5"
            m5["r1_frozen_k"] = k
            m5["target_k"] = knew
            m5["r1_donors"] = [d for d, _ in dpick]
            r5 = {"key": "r1_S5_%d_%s" % (pid, arm), "cell": cell,
                  "cond": cell, "doc": pid,
                  "system": system_for(arm, knew, "S5"),
                  "user": user5a if is_ag else user5, "thinking": "on",
                  "gold": gold, "gold_alt": gold_alt, "meta": m5}
            m3 = dict(mbase)
            m3["arm"] = arm
            m3["r1_setting"] = "S3"
            m3["r1_frozen_k"] = k
            m3["s3_flipped"] = pid in flipped
            m3["s3_majority"] = maj
            r3 = {"key": "r1_S3_%d_%s" % (pid, arm), "cell": cell,
                  "cond": cell, "doc": pid,
                  "system": system_for(arm, k, "S3"),
                  "user": user3a if is_ag else user3, "thinking": "on",
                  "gold": gold, "gold_alt": gold_alt, "meta": m3}
            mt = dict(mbase)
            mt["arm"] = arm
            mt["r1_setting"] = "ST"
            mt["r1_frozen_k"] = k
            msgs = [{"role": "system", "content": system_for(arm, k, "ST")},
                    {"role": "user", "content": t1a if is_ag else t1},
                    {"role": "assistant", "content": ST_ASSIST},
                    {"role": "user", "content": t2}]
            rt_ = {"key": "r1_ST_%d_%s" % (pid, arm), "cell": cell,
                   "cond": cell, "doc": pid,
                   "system": system_for(arm, k, "ST"),
                   "user": msgs[1]["content"], "thinking": "on",
                   "gold": gold, "gold_alt": gold_alt,
                   "meta": mt, "messages": msgs}
            rows["S5"].append(r5)
            rows["S3"].append(r3)
            rows["ST"].append(rt_)
            for s, rr in (("S5", r5), ("S3", r3), ("ST", rt_)):
                if (s, arm) not in examples:
                    examples[(s, arm)] = (rr["key"], rr["system"])
    # --- verification
    for s in SETTINGS:
        assert len(rows[s]) == 47 * 7, (s, len(rows[s]))
        assert len(set(r["key"] for r in rows[s])) == 47 * 7
    ncheck = 0
    for s in SETTINGS:
        for r in rows[s]:
            arm = r["meta"]["arm"]
            sys = r["system"]
            if arm == "AG":
                assert sys == base_for(s), (s, r["key"])
                ncheck += 1
                continue
            keff = r["meta"]["target_k"]  # remapped k in S5, frozen else
            csent = sent_for(arm, keff)
            if s in ("S5", "S3"):
                csent = csent.replace("the two passages", "the passages")
                csent = csent.replace("both passages", "all passages")
            canon = base_for(s) + " " + csent
            assert sys == canon, (s, r["key"])
            if s == "S5" and arm in ("V0", "D", "P", "A1"):
                leg = {"V0": "V0", "D": "D", "P": "P",
                       "A1": "PA"}[arm]
                rev = sys.replace("the passages", "the two passages")
                kf = r["meta"]["r1_frozen_k"]
                if keff != kf:
                    rev = rev.replace("passage %d" % keff,
                                      "passage %d" % kf)
                assert rev == fz[(r["doc"], "contra", leg)]["system"], \
                    (s, r["key"])
            ncheck += 1
            if s == "ST":
                assert "messages" in r and len(r["messages"]) == 4, r["key"]
                assert [m["role"] for m in r["messages"]] == \
                    ["system", "user", "assistant", "user"], r["key"]
                assert r["messages"][0]["content"] == sys, r["key"]
                assert r["messages"][2]["content"] == ST_ASSIST, r["key"]
                assert r["messages"][3]["content"] == \
                    "Question:" + base[r["doc"]]["contra"][2], r["key"]
            else:
                assert "messages" not in r, r["key"]
    # S3 majority-value audit: count a1/a2 statements among passages
    for r in rows["S3"]:
        if r["meta"]["arm"] == "AG":
            continue
        m = r["meta"]
        vals = [m["value_p1"], m["value_p2"]]
        p3v = m["a1"] if not m["s3_flipped"] else m["a2"]
        n1 = sum(1 for v in vals + [p3v] if v == m["a1"])
        assert (n1 == 2 and m["s3_majority"] == "a1") or \
               (n1 == 1 and m["s3_majority"] == "a2"), r["key"]
    assert sum(1 for pid in arts if pid in flipped) == 23
    for (s, arm) in sorted(examples):
        print("EX %s %s %s | %s" % (s, arm, examples[(s, arm)][0],
                                    examples[(s, arm)][1][:150]))
    print("syscheck rows=%d flipped=%d" % (ncheck, len(flipped)))
    OUTD.mkdir(parents=True, exist_ok=True)
    shas = {}
    if v2_only:
        for model in MODELS:
            for s in ("S5", "S3"):
                ps = OUTD / ("r1_%s_%s_v2.jsonl" % (model, s))
                with open(ps, "w") as f:
                    for r in sorted(rows[s], key=lambda z: z["key"]):
                        f.write(json.dumps(r, sort_keys=True) + "\n")
                shas[ps.name] = sha_full(ps)
        shas["build_r1.py"] = sha_full(Path(__file__).resolve())
        print(json.dumps(shas, indent=1, sort_keys=True))
        return
    for model in MODELS:
        allr = sorted(rows["S5"] + rows["S3"] + rows["ST"],
                      key=lambda z: z["key"])
        assert len(allr) == 987
        p = OUTD / ("r1_%s.jsonl" % model)
        with open(p, "w") as f:
            for r in allr:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        shas[p.name] = sha_full(p)
        for s in SETTINGS:
            ps = OUTD / ("r1_%s_%s.jsonl" % (model, s))
            with open(ps, "w") as f:
                for r in sorted(rows[s], key=lambda z: z["key"]):
                    f.write(json.dumps(r, sort_keys=True) + "\n")
            shas[ps.name] = sha_full(ps)
    shas["build_r1.py"] = sha_full(Path(__file__).resolve())
    print(json.dumps(shas, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(v2_only=(len(sys.argv) > 1 and sys.argv[1] == "--v2-only"))
