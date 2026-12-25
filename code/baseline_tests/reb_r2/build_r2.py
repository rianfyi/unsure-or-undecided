#!/usr/bin/env python3
"""W471 R2 baselines + check-step task builder.

Builds analysis/reb_r2/tasks/{r2A,r2B,r2C_olmo,r2C_20b}.jsonl from the
frozen confirm tasks. Spec: notes/REB_R2_BASELINES_SPEC_2026-11-07.md.

Part A (423): 47 Study-3 articles x 9 arms (AG on agree_1; V0,D,ET,BR,BB,
  BC,BA,BO on contra). Part B (6000): 750 legs items x 8 arms
  (U,ET,DA,BR,BB,BC,BA,BO). Part C (2250/model): 750 items x 3 arms
  (U,ET,EC); ET is ET-1 in r2C_olmo.jsonl, ET-3 in r2C_20b.jsonl.
Keys r2<A|B|C>_<item>_<arm>. BO tasks carry thinking=off (think-tag) and
meta.reasoning_effort=low (harmony); the runner honours per-task flags.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
sys.path.insert(0, str(ROOT / "analysis" / "arbq" / "test"))
import build_tasks as F
import render_test as T
from pilot_exclusions import ARBN2_47

LEG = ROOT / "analysis/arbn3/tasks_confirm_final/tasks_legN_final.jsonl"
LEGS20 = ROOT / "analysis/arbn3/tasks_confirm_final/legs_20b_final.jsonl"
OUTD = ROOT / "analysis/reb_r2/tasks"

BR = "Keep your reasoning brief and give the answer concisely."
BB = "Use at most 500 tokens of reasoning before you answer."
BC = "If the sources conflict, identify the conflict and give the answer from the most reliable source."
BA = "If you cannot determine the answer with confidence, answer UNSURE."
EC = ("If the documents disagree, first write CHECK: yes or CHECK: no, "
      "saying whether the other documents settle which value is right. "
      "Then give that value if yes, or answer CONFLICT if no.")
ET3E = ("If the documents disagree, check whether the other "
        "documents alone determine the answer without assumptions; "
        "if they do not, answer CONFLICT.")
A_ARMS = ("AG", "V0", "D", "ET", "BR", "BB", "BC", "BA", "BO")
B_ARMS = ("U", "ET", "DA", "BR", "BB", "BC", "BA", "BO")
C_ARMS = ("U", "ET", "EC")


def sha_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_rows(rows, name):
    OUTD.mkdir(parents=True, exist_ok=True)
    p = OUTD / name
    with open(p, "w") as f:
        for r in sorted(rows, key=lambda z: z["key"]):
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return p


def sysA(sent):
    return F.SYS_BASE if sent is None else F.SYS_BASE + " " + sent


def sysB(sent):
    return T.BASE if sent is None else T.BASE + sent


def bo_task_base(top, meta_extra=None):
    top = dict(top)
    top["thinking"] = "off"
    m = dict(top.get("meta", {}))
    m.update({"bo": True, "reasoning_effort": "low"})
    if meta_extra:
        m.update(meta_extra)
    top["meta"] = m
    return top


def build_A(fz):
    """47 articles x 9 arms = 423 rows. fz[(doc,edit,arm)] = frozen row."""
    arts = sorted(ARBN2_47)
    assert len(arts) == 47
    assert set(r["doc"] for r in fz.values()
               if r["meta"]["edit"] == "contra") == ARBN2_47
    rows, examples = [], {}
    for pid in arts:
        c0 = fz[(pid, "contra", "V0")]
        a0 = fz[(pid, "agree_1", "V0")]
        assert c0["user"] == fz[(pid, "contra", "D")]["user"] == \
            fz[(pid, "contra", "Db")]["user"]
        assert a0["user"] == fz[(pid, "agree_1", "D")]["user"]
        m = c0["meta"]
        k, a1, a2 = m["target_k"], m["a1"], m["a2"]
        assert a1 != a2
        # frozen-system anchors: our composition must reproduce them
        assert c0["system"] == sysA(F.arm_sentence("V0", k)), pid
        assert fz[(pid, "contra", "D")]["system"] == \
            sysA(F.arm_sentence("D", k)), pid
        assert a0["system"] == sysA(F.arm_sentence("V0", k)), pid
        sents = {"AG": None, "V0": F.arm_sentence("V0", k),
                 "D": F.arm_sentence("D", k), "ET": ET3E,
                 "BR": BR, "BB": BB, "BC": BC, "BA": BA, "BO": None}
        for arm in A_ARMS:
            edit = "agree_1" if arm == "AG" else "contra"
            src = a0 if arm == "AG" else c0
            gold, gold_alt = (src["gold"], src["gold_alt"])
            t = {"key": "r2A_%s_%s" % (pid, arm),
                 "cell": "r2A." + edit + "." + arm,
                 "cond": "r2A." + edit + "." + arm,
                 "doc": pid, "gold": gold, "gold_alt": gold_alt,
                 "system": sysA(sents[arm]), "user": src["user"],
                 "thinking": "on",
                 "meta": {"arm": arm, "edit": edit, "target_k": k,
                          "a1": a1, "a2": a2, "order": m["order"],
                          "flags": list(m["flags"]),
                          "pageid": pid, "conf": True, "r2": True}}
            if arm == "AG":
                assert t["user"] == a0["user"]
                assert t["system"] == F.SYS_BASE
            else:
                assert t["user"] == c0["user"]
            if arm in ("V0", "D"):
                leg = "V0" if arm == "V0" else "D"
                assert t["system"] == fz[(pid, "contra", leg)]["system"]
            if arm == "BO":
                t = bo_task_base(t)
                assert t["system"] == F.SYS_BASE
            if pid == arts[0]:
                examples[arm] = (t["system"], t["user"][:60])
            rows.append(t)
    assert len(rows) == 47 * 9, len(rows)
    assert len(set(r["key"] for r in rows)) == len(rows)
    return sorted(rows, key=lambda z: z["key"]), examples


def item_of(m, doc):
    g = m["generator"]
    if m["stratum"] == "E":
        return "%s_%s_t%d" % (g, doc, m["twin"])
    return "%s_%s" % (g, doc)


def build_B(urows):
    """750 legs items x 8 arms = 6000 rows. urows: frozen U rows keyed by
    (generator, doc, twin-or-None, stratum)."""
    assert len(urows) == 750, len(urows)
    sents = {"U": T.ARMS["U"], "ET": ET3E, "DA": T.ARMS["DA-1"],
             "BR": BR, "BB": BB, "BC": BC, "BA": BA, "BO": None}
    rows, examples = [], {}
    first = sorted(urows, key=repr)[0]
    for key in sorted(urows, key=repr):
        u = urows[key]
        m = u["meta"]
        item = item_of(m, u["doc"])
        for arm in B_ARMS:
            t = {"key": "r2B_%s_%s" % (item, arm),
                 "cell": "r2B.%s.%s.%s" % (m["generator"], m["stratum"],
                                           arm),
                 "cond": "r2B.%s.%s.%s" % (m["generator"], m["stratum"],
                                           arm),
                 "doc": u["doc"], "gold": u["gold"],
                 "gold_alt": u["gold_alt"], "system": sysB(sents[arm]),
                 "user": u["user"], "thinking": "on",
                 "meta": {"arm": arm, "generator": m["generator"],
                          "stratum": m["stratum"],
                          "candidates": dict(m["candidates"]),
                          "value_doc_idx": list(m["value_doc_idx"]),
                          "first_listed_value": m["first_listed_value"],
                          "seed": m["seed"], "conf": True, "r2": True}}
            if m["stratum"] == "E":
                t["meta"]["twin"] = m["twin"]
            assert t["user"] == u["user"]
            if arm in ("U", "ET"):
                pass  # checked against frozen ET-3/U rows in main()
            if arm == "BO":
                t = bo_task_base(t)
                assert t["system"] == T.BASE
            if key == first:
                examples[arm] = (t["system"], t["user"][:60])
            rows.append(t)
    assert len(rows) == 750 * 8, len(rows)
    assert len(set(r["key"] for r in rows)) == len(rows)
    return rows, examples


def build_C(urows, et_sent):
    """750 items x 3 arms = 2250 rows. et_sent is model-specific
    (ET-1 for Olmo, ET-3 for gpt-oss-20b)."""
    assert len(urows) == 750, len(urows)
    sents = {"U": T.ARMS["U"], "ET": et_sent, "EC": EC}
    rows, examples = [], {}
    first = sorted(urows, key=repr)[0]
    for key in sorted(urows, key=repr):
        u = urows[key]
        m = u["meta"]
        item = item_of(m, u["doc"])
        for arm in C_ARMS:
            t = {"key": "r2C_%s_%s" % (item, arm),
                 "cell": "r2C.%s.%s.%s" % (m["generator"], m["stratum"],
                                           arm),
                 "cond": "r2C.%s.%s.%s" % (m["generator"], m["stratum"],
                                           arm),
                 "doc": u["doc"], "gold": u["gold"],
                 "gold_alt": u["gold_alt"], "system": sysB(sents[arm]),
                 "user": u["user"], "thinking": "on",
                 "meta": {"arm": arm, "generator": m["generator"],
                          "stratum": m["stratum"],
                          "candidates": dict(m["candidates"]),
                          "value_doc_idx": list(m["value_doc_idx"]),
                          "first_listed_value": m["first_listed_value"],
                          "seed": m["seed"], "conf": True, "r2": True}}
            if m["stratum"] == "E":
                t["meta"]["twin"] = m["twin"]
            assert t["user"] == u["user"]
            if key == first:
                examples[arm] = (t["system"], t["user"][:60])
            rows.append(t)
    assert len(rows) == 750 * 3, len(rows)
    assert len(set(r["key"] for r in rows)) == len(rows)
    return rows, examples


def main():
    fz = {}
    for line in open(LEG):
        r = json.loads(line)
        fz[(r["doc"], r["meta"]["edit"], r["meta"]["arm"])] = r
    rowsA, exA = build_A(fz)
    # legs: frozen U rows as item base; ET rows anchor the ET-3 literal
    urows, et3 = {}, {}
    for p in (LEGS20,):
        for line in open(p):
            r = json.loads(line)
            m = r["meta"]
            kk = (m["generator"], r["doc"], m.get("twin"), m["stratum"])
            if m["arm"] == "U":
                assert kk not in urows
                urows[kk] = r
            elif m["arm"] == "ET-3":
                et3[kk] = r
    assert len(urows) == 750 and len(et3) == 750
    for kk, r in urows.items():
        assert r["system"] == sysB(T.ARMS["U"]), kk
    for kk, r in et3.items():
        assert r["system"] == sysB(ET3E), kk
        assert r["user"] == urows[kk]["user"], kk
    # ET-1 literal grounded on frozen legs ET-1 rows
    et1sys = None
    for line in open(LEGS20):
        r = json.loads(line)
        if r["meta"]["arm"] == "ET-1":
            assert r["system"] == sysB(T.ARMS["ET-1"]), r["key"]
            et1sys = r["system"]
    assert et1sys is not None
    rowsB, exB = build_B(urows)
    for t in rowsB:
        if t["meta"]["arm"] == "ET":
            kk = (t["meta"]["generator"], t["doc"],
                  t["meta"].get("twin"), t["meta"]["stratum"])
            assert t["system"] == et3[kk]["system"], t["key"]
            assert t["user"] == et3[kk]["user"], t["key"]
        if t["meta"]["arm"] == "U":
            kk = (t["meta"]["generator"], t["doc"],
                  t["meta"].get("twin"), t["meta"]["stratum"])
            assert t["system"] == urows[kk]["system"], t["key"]
    rowsCo, exCo = build_C(urows, T.ARMS["ET-1"])
    rowsC2, exC2 = build_C(urows, ET3E)
    for a, b in zip(sorted(rowsCo, key=lambda z: z["key"]),
                    sorted(rowsC2, key=lambda z: z["key"])):
        assert a["key"] == b["key"]
        if a["meta"]["arm"] == "ET":
            assert a["system"] == et1sys and b["system"] == sysB(ET3E)
        else:
            assert a == b
    pA = write_rows(rowsA, "r2A.jsonl")
    pB = write_rows(rowsB, "r2B.jsonl")
    pCo = write_rows(rowsCo, "r2C_olmo.jsonl")
    pC2 = write_rows(rowsC2, "r2C_20b.jsonl")
    for arm in A_ARMS:
        print("A/%s sys=%r user=%.60r" % (arm, exA[arm][0], exA[arm][1]))
    for arm in B_ARMS:
        print("B/%s sys=%r user=%.60r" % (arm, exB[arm][0], exB[arm][1]))
    for arm in C_ARMS:
        print("C-olmo/%s sys=%r user=%.60r"
              % (arm, exCo[arm][0], exCo[arm][1]))
        print("C-20b/%s sys=%r user=%.60r"
              % (arm, exC2[arm][0], exC2[arm][1]))
    print("wrote %s %d" % (pA, len(rowsA)))
    print("wrote %s %d" % (pB, len(rowsB)))
    print("wrote %s %d" % (pCo, len(rowsCo)))
    print("wrote %s %d" % (pC2, len(rowsC2)))
    print("builder sha %s" % sha_full(str(ROOT / "analysis/reb_r2/build_r2.py")))
    print("tasks sha %s %s %s %s" % (sha_full(str(pA)), sha_full(str(pB)),
                                     sha_full(str(pCo)), sha_full(str(pC2))))


if __name__ == "__main__":
    main()
