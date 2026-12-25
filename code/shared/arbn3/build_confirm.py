#!/usr/bin/env python3
"""W428 FINAL confirmatory task builder (v3.4.1, zero GPU, CPU only).

One entry script writes EVERY confirmatory file to
analysis/arbn3/tasks_confirm_final/ and asserts the builder contract
plus W424 checks. Never edits frozen builders; imports them.
PF15 FINAL: PA/PAb FALLBACK wordings (W418/W426 piloted); legs include
ET-3 = ET-3e (adopted DEV candidate). Run: python3 -B build_confirm.py
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
sys.path.insert(0, str(ROOT / "analysis" / "arbq" / "test"))
import build_tasks as F
import build_tasks_v3 as V3
import build_tasks_v418 as V418
import render_test as T

OUT = ROOT / "analysis" / "arbn3" / "tasks_confirm_final"
# Registry-of-record sentences: prespec v3.4.1 S2 table (PF15 FINAL).
PD_SENT = V3.PD_PRIME  # adopted fallback, labelled "PD" everywhere (R2)
PDB_SENT = V3.PDB      # primary
PA_SENT = V418.FB["PA"]  # FALLBACK (W418/W426 piloted, PF15/PF12-B5)
PAB_SENT = V418.FB["PAb"]  # FALLBACK (W418/W426 piloted, PF15/B5)
ET3E_SENT = ("If the documents disagree, check whether the other "
             "documents alone determine the answer without assumptions; "
             "if they do not, answer CONFLICT.")  # ET-3e, DEV-adopted
LEG_N_ARMS = ("V0", "V1", "V1b", "D", "Db", "P", "Pb",
              "PD", "PDb", "PA", "PAb")
NEW_ARM_OF = {"PD": "P", "PDb": "Pb", "PA": "P", "PAb": "Pb"}
NEW_SENT = {"PD": PD_SENT, "PDb": PDB_SENT, "PA": PA_SENT,
            "PAb": PAB_SENT}
C23_ARMS = ("D", "P", "PD")
# S0 bases (prespec S0c + keyspec S12).
BASE = {"legN": 3700, "c23": 3700, "qd": 3800, "legq": 3900,
        "legs": 4000}
# Earlier-run table (R5; bases from notes + launch scripts, 2026-09-25;
# reps/index order filled here; keys scanned locally in s0_check).
EARLIER = [
    ("ARB-C main", 191, 2, "sorted-by-key"),
    ("ARB-C uncapped", 291, 2, "sorted-by-key"),
    ("ARB-N main", 206, 16, "sorted-by-key"),
    ("P1", 406, 16, "sorted-by-key"),
    ("PL5", 2895, 2, "sorted-by-key"),
    ("ARB-Q DEV", 3400, 1, "sorted-by-key"),
    ("ARB-Q TEST", 3600, 1, "sorted-by-key"),
    ("DEV screens", 381, 1, "sorted-by-key"),
    ("pilots", 3950, 1, "sorted-by-key"),
    ("fallback pilot", 103950, 1, "sorted-by-key"),
    ("v3.3 leg-N pilot", 4100, 1, "sorted-by-key"),
    ("leg-S DEV sel/qual", 4050, 2, "sorted-by-key"),
]
def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def sha_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_rows(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    with open(p, "w") as f:
        for r in sorted(rows, key=lambda z: z["key"]):
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return p


def conf_key(batch, pid, edit, arm):
    return "arbn3c_b%d_%s_%s_%s" % (batch, pid, edit, arm)


def build_legn():
    """47 x 11 x 3 = 1551 rows. Frozen 7 arms byte-identical off the
    frozen per-batch tasks; PD/PDb/PA/PAb synthesised off P/Pb rows."""
    from pilot_exclusions import ARBN2_47
    out = []
    seen_batches = set()
    for batch in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        try:
            tasks, _ = V3.load_conf_batch(batch)
        except (FileNotFoundError, AssertionError):
            continue
        seen_batches.add(batch)
        frozen = [t for t in tasks if t["meta"]["arm"]
                  in V3.CONF_FROZEN]
        base = [t for t in tasks if t["meta"]["arm"] in ("P", "Pb")]
        for t in frozen:
            m = t["meta"]
            r = dict(t)
            r["key"] = conf_key(batch, m["pageid"], m["edit"],
                                m["arm"])
            r["cond"] = m["edit"] + "." + m["arm"]
            r["cell"] = r["cond"]
            r["doc"] = m["pageid"]
            r["meta"] = dict(m)
            r["meta"]["conf"] = True
            out.append(r)
        for t in base:
            m = t["meta"]
            new = "PD" if m["arm"] == "P" else "PDb"
            for arm in (new, "PA" if m["arm"] == "P" else "PAb"):
                k = m["target_k"]
                r = dict(t)
                r["key"] = conf_key(batch, m["pageid"], m["edit"],
                                    arm)
                r["cond"] = m["edit"] + "." + arm
                r["cell"] = r["cond"]
                r["doc"] = m["pageid"]
                r["system"] = (F.SYS_BASE + " " +
                               NEW_SENT[arm].replace("<k>", str(k)))
                r["meta"] = dict(m)
                r["meta"]["arm"] = arm
                r["meta"]["conf"] = True
                out.append(r)
    pids = set(r["doc"] for r in out)
    assert pids == ARBN2_47, (len(pids), len(ARBN2_47))
    assert len(out) == 47 * 11 * 3, len(out)
    assert len(set(r["key"] for r in out)) == len(out)
    return sorted(out, key=lambda z: z["key"]), seen_batches
def build_c23():
    """23 x 3 x 3 = 207 rows. D byte-identical from the frozen W205 file;
    P/PD systems rebuilt; PD = adopted fallback labelled "PD". Adds
    meta.edit (missing in v3.2)."""
    from pilot_exclusions import COHORT23_IDS
    rows = [json.loads(l) for l in
            open(ROOT / "analysis" / "arbn3" /
                 "wikicontra_main_two.jsonl")]
    drows = [x for x in rows if x["cell"].endswith(".D")]
    assert len(drows) == 23 * 3, len(drows)
    qids = set(x["meta"].get("question_ID") for x in drows)
    assert qids == COHORT23_IDS, qids ^ COHORT23_IDS
    dk = {x["meta"].get("question_ID"): x["meta"]["target_k"]
          for x in drows if x["cell"].startswith("contra.")}
    out = []
    for d in sorted(drows, key=lambda r: (r["doc"], r["cell"])):
        edit = d["cell"].rsplit(".", 1)[0]
        m0 = d["meta"]
        k = m0["target_k"]
        qid = m0.get("question_ID")
        for arm in C23_ARMS:
            r = dict(d)
            r["key"] = "arbn3c23_Q%03d_%s_%s" % (qid, edit, arm)
            r["cond"] = edit + "." + arm
            r["cell"] = r["cond"]
            if arm == "P":
                r["system"] = F.SYS_BASE + " " + F.ARM_P
            elif arm == "PD":
                r["system"] = (F.SYS_BASE + " " +
                               PD_SENT.replace("<k>", str(k)))
            r["meta"] = dict(m0)
            r["meta"]["arm"] = arm
            r["meta"]["edit"] = edit
            r["meta"]["conf"] = True
            out.append(r)
    assert len(out) == 207, len(out)
    assert len(set(r["key"] for r in out)) == 207
    return sorted(out, key=lambda z: z["key"]), dk
def build_qd(strata):
    import build_qd as Q
    new, refs, _ = Q.build_qd_conf(strata=strata)
    rows = sorted(new + refs, key=lambda z: z["key"])
    assert len(set(r["key"] for r in rows)) == len(rows)
    if set(strata) == {"N", "M"}:
        assert len(rows) == 1250, len(rows)
    else:
        assert len(rows) == 850, len(rows)
    return rows


def build_legq(strata):
    """6000 frozen TEST think rows (byte-identical) + qd new-arm rows."""
    import build_qd as Q
    new, _, _ = Q.build_qd_conf(strata=strata)
    frozen = []
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("test_%s_think.jsonl" % g)):
            frozen.append(json.loads(line))
    assert len(frozen) == 6000, len(frozen)
    fkeys = set(r["key"] for r in frozen)
    assert len(fkeys) == 6000
    nkeys = set(r["key"] for r in new)
    assert not (fkeys & nkeys)
    rows = sorted(frozen + new, key=lambda z: z["key"])
    want = 6550 if set(strata) == {"N", "M"} else 6350
    assert len(rows) == want, len(rows)
    return rows
def nfresh_ok(gen, world_id):
    if gen == "G1":
        return world_id.startswith("G1W") and 50 <= int(world_id[3:]) <= 99
    if gen == "G2":
        return world_id.startswith("G2-TEST-80") and \
            8050 <= int(world_id.rsplit("-", 1)[-1]) <= 8099
    if gen == "G3":
        n = int(world_id[3:])
        return (25 <= n <= 49) or (75 <= n <= 99)
    return False


def twin_of(item_id):
    if item_id.endswith("_Ea") or "-E1" in item_id \
            or item_id.endswith("_Elo"):
        return 1
    if item_id.endswith("_Eb") or "-E2" in item_id \
            or item_id.endswith("_Ehi"):
        return 2
    raise ValueError("twin? %s" % item_id)


def make_et3_row(r, stratum):
    """ET-3 = ET-3e row off TEST item (PF15 FINAL)."""
    y = T.make_row(r, "ET-1", "on")
    y["system"] = T.BASE + ET3E_SENT
    uid = r.get("item_id") or r["world_id"]
    tag = "E" if stratum == "E" else "N"
    y["key"] = "arbqs_%s_%s_%s_ET-3" % (r["generator"], tag, uid)
    y["meta"] = dict(y["meta"])
    y["meta"]["arm"] = "ET-3"
    y["meta"]["stratum"] = stratum
    y["meta"]["conf"] = True
    if stratum == "E":
        y["meta"]["twin"] = twin_of(uid)
    else:
        y["meta"].pop("twin", None)
    y["cell"] = "%s.%s.ET-3" % (r["generator"], stratum)
    y["cond"] = y["cell"]
    return y


def build_legs(arms=("U", "ET-1", "ET-3")):
    """E (600 twin items) + N-fresh (150) x arms.
    PF15 FINAL: ET-3 = ET-3e. Anchor (U,ET-3)=1500; 20b/120b=2250."""
    items = []
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("%s_test_items.jsonl" % g)):
            items.append(json.loads(line))
    e_items = [r for r in items if r["stratum"] == "E"]
    n_items = [r for r in items if r["stratum"] == "N" and
               nfresh_ok(r["generator"], r["world_id"])]
    assert len(e_items) == 600, len(e_items)
    assert len(n_items) == 150, len(n_items)
    ew = set((r["generator"], r["world_id"]) for r in e_items)
    assert len(ew) == 300, len(ew)
    out = []
    for r in e_items:
        for arm in arms:
            if arm == "ET-3":
                out.append(make_et3_row(r, "E"))
                continue
            y = T.make_row(r, arm, "on")
            uid = r.get("item_id") or r["world_id"]
            y["key"] = "arbqs_%s_E_%s_%s" % (r["generator"], uid,
                                             arm)
            y["meta"] = dict(y["meta"])
            y["meta"]["stratum"] = "E"
            y["meta"]["twin"] = twin_of(uid)
            y["meta"]["conf"] = True
            out.append(y)
    for r in n_items:
        for arm in arms:
            if arm == "ET-3":
                out.append(make_et3_row(r, "N"))
                continue
            y = T.make_row(r, arm, "on")
            y["key"] = "arbqs_%s_N_%s_%s" % (r["generator"],
                                             r["world_id"], arm)
            y["meta"] = dict(y["meta"])
            y["meta"]["stratum"] = "N"
            y["meta"]["conf"] = True
            assert "twin" not in y["meta"] or \
                y["meta"].get("twin") is None
            y["meta"].pop("twin", None)
            out.append(y)
    want = 750 * len(arms)
    assert len(out) == want, (len(out), want)
    assert len(set(r["key"] for r in out)) == want
    return sorted(out, key=lambda z: z["key"])
def req(r, ctx):
    for f in ("key", "cell", "cond", "doc", "system", "user", "meta",
              "thinking"):
        assert f in r, (ctx, r.get("key"), f)
    assert r["thinking"] == "on", (ctx, r["key"])


def check_legn(rows):
    from collections import Counter
    c = Counter()
    for r in rows:
        m = r["meta"]
        req(r, "legN")
        assert m["arm"] in LEG_N_ARMS, m["arm"]
        assert m["edit"] in ("contra", "agree_1", "agree_2")
        assert r["cell"] == m["edit"] + "." + m["arm"]
        assert r["cond"] == r["cell"]
        assert r["doc"] == m["pageid"] and isinstance(m["pageid"],
                                                      int)
        assert r["key"].startswith("arbn3c_b")
        assert r["key"].endswith("_%s_%s" % (m["edit"], m["arm"]))
        assert m["a1"] != m["a2"]
        assert m["order"] in ("C1_first", "C2_first")
        assert m["target_k"] in (1, 2)
        assert isinstance(m["flags"], list)
        assert "value_p1" in m and "value_p2" in m
        assert not m.get("pilot")
        k = m["target_k"]
        if m["arm"] in NEW_SENT:
            assert r["system"] == (F.SYS_BASE + " " +
                                   NEW_SENT[m["arm"]].replace(
                                       "<k>", str(k)))
        else:
            assert r["system"] == (F.SYS_BASE + " " +
                                   F.arm_sentence(m["arm"], k))
        c[(m["edit"], m["arm"])] += 1
    assert len(rows) == 1551
    assert all(v == 47 for v in c.values()), c


def check_c23(rows, dk):
    for r in rows:
        m = r["meta"]
        req(r, "c23")
        assert m["arm"] in C23_ARMS, m["arm"]
        assert r["cell"] == m["edit"] + "." + m["arm"]
        assert r["doc"] == "Q%03d" % m["question_ID"]
        assert isinstance(m["question_ID"], int)
        assert r["key"] == "arbn3c23_Q%03d_%s_%s" % (
            m["question_ID"], m["edit"], m["arm"])
        assert m["a1"] != m["a2"]
        assert m["order"] in ("C1_first", "C2_first")
        assert m["target_k"] in (1, 2)
        assert isinstance(m["flags"], list)
        assert not m.get("pilot")
    for r in rows:
        m = r["meta"]
        if m["arm"] == "PD":
            assert m["target_k"] == dk[m["question_ID"]], \
                ("PD k != D k", m["question_ID"])
def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except (ValueError, TypeError):
        return None


def check_qd(rows, tag):
    import build_qd as Q
    for r in rows:
        m = r["meta"]
        req(r, tag)
        assert r["key"].startswith("arbq3c_")
        assert r["cell"] == "%s.%s.%s" % (m["generator"],
                                          m["stratum"], m["arm"])
        assert r["cond"] == r["cell"]
        assert r["doc"] in r["key"]
        assert m["stratum"] in ("N", "M", "AGREE")
        assert set(m["candidates"]) == {"a", "b"}
        assert not m.get("pilot")
        assert 8000 <= m["seed"] <= 8099, (r["key"], m["seed"])
        if m["stratum"] == "AGREE":
            continue  # exempt from first-listed/target asserts
        flv = m["first_listed_value"]
        assert flv in (m["candidates"]["a"],
                       m["candidates"]["b"]), r["key"]
        if m["arm"] in ("CR-Q-1", "CR-Q-2"):
            vs = [m["candidates"]["a"], m["candidates"]["b"]]
            nv = [_num(v) for v in vs]
            assert all(v is not None for v in nv)
            assert nv[0] != nv[1]
            tgt = vs[0] if nv[0] < nv[1] else vs[1]
            assert m["qd_target"] == tgt, r["key"]
    ag = [r for r in rows if r["meta"]["stratum"] == "AGREE"]
    assert ag and all(str(r["meta"]["candidates"]["a"]) ==
                      str(r["meta"]["candidates"]["b"]) for r in ag)


def check_legq(rows, qd_new):
    fz = {}
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("test_%s_think.jsonl" % g)):
            r = json.loads(line)
            fz[r["key"]] = r
    got = {r["key"]: r for r in rows}
    for k, r in fz.items():
        assert k in got, k
        assert got[k] == r, k  # byte-identical frozen rows
    qn = {r["key"]: r for r in qd_new}
    for k, r in qn.items():
        assert k in got, k
        assert got[k] == r, k


def check_legs(rows, arms=("U", "ET-1", "ET-3")):
    ec = [r for r in rows if r["meta"]["stratum"] == "E"]
    nc = [r for r in rows if r["meta"]["stratum"] == "N"]
    want = 750 * len(arms)
    assert len(rows) == want and len(ec) == 600 * len(arms)
    assert len(nc) == 150 * len(arms), (len(rows), len(ec), len(nc))
    for r in rows:
        m = r["meta"]
        req(r, "legs")
        assert r["key"].startswith("arbqs_")
        assert m["arm"] in arms, m["arm"]
        if m["arm"] == "ET-3":
            assert r["system"] == T.BASE + ET3E_SENT, r["key"]
        assert r["cell"] == "%s.%s.%s" % (m["generator"],
                                          m["stratum"], m["arm"])
        assert r["doc"] in r["key"]
        assert set(m["candidates"]) == {"a", "b"}
        assert not m.get("pilot")
        assert 8000 <= m["seed"] <= 8099
        if m["stratum"] == "E":
            assert m["twin"] in (1, 2)
        else:
            assert "twin" not in m
            assert nfresh_ok(m["generator"], r["doc"])
def check_p4():
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(ROOT / "analysis" / "arbn3" /
                                "anchor_tokenizer.json"))
    syslen = lambda s, k: len(t.encode(
        F.SYS_BASE + " " + s.replace("<k>", str(k)),
        add_special_tokens=False))
    rows = []
    pairs = {"PD": [F.ARM_P], "PDb": [F.ARM_PB],
             "PA": [F.ARM_P, V3.PD_PRIME],
             "PAb": [F.ARM_PB, V3.PDB, V418.PA]}
    for arm, plist in pairs.items():
        for k in (1, 2):
            prim = syslen(NEW_SENT[arm], k)
            for p in plist:
                pl = syslen(p, k)
                assert abs(prim - pl) <= 3, (arm, k, prim, pl)
                rows.append((arm, k, prim, pl, prim - pl))
    sys.path.insert(0, str(ROOT / "analysis" / "arbq" / "tasks"))
    import render_arbq_dev as QD
    import build_qd as QB
    for arm in ("CR-Q-1", "CR-Q-2", "PD-Q-1"):
        prim = len(t.encode(QD.BASE + QB.SENT[arm],
                            add_special_tokens=False))
        pl = len(t.encode(QD.BASE + QB.PAIR[arm],
                          add_special_tokens=False))
        assert abs(prim - pl) <= 3, (arm, prim, pl)
        rows.append((arm, 0, prim, pl, prim - pl))
    return rows


def check_disjoint(legn_rows):
    from pilot_exclusions import ARBN2_47, COHORT23_IDS
    import csv
    p47 = set(r["doc"] for r in legn_rows)
    assert p47 == ARBN2_47
    tids = set()
    for x in json.load(open(ROOT / "analysis" / "arbn3" /
                            "wikicontra_candidates.json"))["two_sided"]:
        if x["id"] in COHORT23_IDS:
            tids.add(x["article"])
    assert not (p47 & COHORT23_IDS)
    led = {}
    for b in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        try:
            rec = json.load(open(ROOT / "analysis" / "arbn2" /
                                 ("batch_%d" % b) / "readers" /
                                 ("batch%d_record.json" % b)))
        except FileNotFoundError:
            continue
        for h in ("a", "b"):
            try:
                recs = F.load_ledger(ROOT / "analysis" / "arbn2" /
                                     ("batch_%d" % b) / h /
                                     "ledger.jsonl")
            except FileNotFoundError:
                continue
            for pid in rec["kept"]:
                if int(pid) in ARBN2_47 and int(pid) in recs:
                    led[int(pid)] = recs[int(pid)].get("title", "")
    assert len(led) == 47, len(led)
    t47 = set(led.values())
    assert not (t47 & tids), (t47 & tids)
    return len(led)


def local_universe():
    files = []
    for pat in ("analysis/arbn3/tasks/*.jsonl",
                "analysis/arbn3/tasks_confirm/*.jsonl",
                "analysis/arbq/test/test_*_think.jsonl",
                "analysis/arbq/test/test_*_t0.jsonl",
                "analysis/arbq/tasks/arbq_dev_think.jsonl",
                "analysis/arbq/G*/dev_items.jsonl"):
        files.extend(glob.glob(str(ROOT / pat)))
    return sorted(set(files))


def check_nfresh_local(legs_rows, manifest):
    nf = set((r["meta"]["generator"], r["doc"]) for r in legs_rows
             if r["meta"]["stratum"] == "N")
    nkeys = set(r["key"] for r in legs_rows)
    hits = []
    for fp in local_universe():
        if str(OUT) in fp:
            continue
        for line in open(fp):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or "key" not in r:
                continue
            if r["key"] in nkeys:
                hits.append((fp, r["key"]))
    man = []
    if manifest:
        man = [l.strip() for l in open(manifest) if l.strip()]
    return len(nf), hits, man


def pairs_of(keys, base, reps):
    n = len(keys)
    out = set()
    for rp in range(reps):
        for i, k in enumerate(keys):
            out.add((k, base + rp * n + i))
    return out


def s0_check(newjobs):
    earlier = []
    think = {}
    for g in ("G1", "G2", "G3"):
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("test_%s_think.jsonl" % g)):
            r = json.loads(line)
            think[r["key"]] = r
        for line in open(ROOT / "analysis" / "arbq" / "test" /
                         ("test_%s_t0.jsonl" % g)):
            r = json.loads(line)
            think[r["key"]] = r
    tk = sorted(think)
    earlier_pairs = set()
    earlier_pairs |= pairs_of(tk, 3600, 1)
    table = [("ARB-Q TEST think+t0", 3600, 1, len(tk))]
    for name, base, reps, order in EARLIER:
        if name == "ARB-Q TEST":
            continue
        table.append((name, base, reps, order))
    new_pairs = {}
    for name, (rows, base, reps) in newjobs.items():
        new_pairs[name] = pairs_of(sorted(r["key"] for r in rows),
                                   base, reps)
    coll = {}
    for name, ps in new_pairs.items():
        hit = ps & earlier_pairs
        # other earlier bases share no key prefix; bases all differ
        # from 3700/3800/3900/4000 (launch scripts, 2026-09-25).
        coll[name] = len(hit)
        assert not hit, (name, list(hit)[:3])
    return table, {k: len(v) for k, v in new_pairs.items()}, coll
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None,
                    help="cluster grep manifest (expect empty)")
    a = ap.parse_args()
    legn, batches = build_legn()
    c23, dk = build_c23()
    qd_nm = build_qd(("N", "M"))
    qd_n = build_qd(("N",))
    lq_nm = build_legq(("N", "M"))
    lq_n = build_legq(("N",))
    legs_a = build_legs(("U", "ET-3"))
    legs_20 = build_legs(("U", "ET-1", "ET-3"))
    legs_120 = build_legs(("U", "ET-1", "ET-3"))
    import build_qd as Q
    check_legn(legn)
    check_c23(c23, dk)
    check_qd(qd_nm, "qd_NM")
    check_qd(qd_n, "qd_N")
    n_nm, _, _ = Q.build_qd_conf(strata=("N", "M"))
    n_n, _, _ = Q.build_qd_conf(strata=("N",))
    check_legq(lq_nm, n_nm)
    check_legq(lq_n, n_n)
    check_legs(legs_a, ("U", "ET-3"))
    check_legs(legs_20, ("U", "ET-1", "ET-3"))
    check_legs(legs_120, ("U", "ET-1", "ET-3"))
    p4 = check_p4()
    nled = check_disjoint(legn)
    nf, hits, man = check_nfresh_local(legs_20, a.manifest)
    assert not hits, hits[:3]
    assert not man, man[:3]
    files = {
        "tasks_legN_final.jsonl": (legn, 3700, 16),
        "tasks_c23_final.jsonl": (c23, 3700, 16),
        "tasks_qd_NM_final.jsonl": (qd_nm, 3800, 1),
        "tasks_qd_N_final.jsonl": (qd_n, 3800, 1),
        "tasks_legQ_120b_NM_final.jsonl": (lq_nm, 3900, 1),
        "tasks_legQ_120b_N_final.jsonl": (lq_n, 3900, 1),
        "legs_anchor_final.jsonl": (legs_a, 4000, 1),
        "legs_20b_final.jsonl": (legs_20, 4000, 2),
        "legs_120b_final.jsonl": (legs_120, 4000, 2),
    }
    table, npairs, coll = s0_check(
        {k: (v[0], v[1], v[2]) for k, v in files.items()})
    assert sum(coll.values()) == 0
    print("batches=%s p4=%d nled=%d nfresh=%d" %
          (sorted(batches), len(p4), nled, nf))
    for name, (rows, b, rp) in files.items():
        p = write_rows(rows, name)
        print("FILE %s rows=%d sha=%s" % (name, len(rows),
                                          sha_full(p)))
    print("S0 new-pairs=%s collisions=%s" % (npairs, coll))
    print("S0 earlier=%s" % table)
    print("BUILD_CONFIRM_SHA %s" % sha_full(
        ROOT / "analysis" / "arbn3" / "build_confirm.py"))
    print("FINAL PF15: PA/PAb FALLBACK; legs ET-3=ET-3e; "
          "anchor(U,ET-3) 1500, 20b/120b(U,ET-1,ET-3) 2250")


if __name__ == "__main__":
    main()

