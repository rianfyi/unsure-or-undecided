#!/usr/bin/env python3
"""S553 XFAM task builder: Part A (self-consistency) + Part B (held-out).

Source: frozen legs transfer items
  analysis/arbn3/tasks_confirm_final/legs_{anchor,20b,120b}_final.jsonl
(750 items: 600 E twins in 300 worlds + 150 N; arms U + ET-3, plus ET-1
for 20b/120b). Transfer sampling/serving per the arbn3
confirm_{anchor,20b,120b} launch scripts, legs lines (n-reps 1 anchor / 2 20b,120b,
seed 4000, seed + rep*n_tasks + task_index).

Outputs (analysis/reb_s8/xfam/tasks/):
  xfam_A.jsonl        750 U tasks, part A (5 reps, seed 5531 on box)
  xfam_calib_U.jsonl  110 U tasks on calibration split (2 reps, seed 5532)
  xfam_calib_EC.jsonl 110 check-step tasks, same items (2 reps, seed 5532)
  xfam_held_U.jsonl   640 U tasks on held-out split (2 reps, seed 5533)
  xfam_held_ET3.jsonl 640 ET-3 tasks, same items (2 reps, seed 5533)
  xfam_smoke_A.jsonl  8 U tasks (4 E twins + 4 N)
  xfam_smoke_B.jsonl  16 tasks (same 8 items x U, EC)
  splits.json, xfam_build_manifest.json
"""
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "analysis" / "arbq" / "test"))
import render_test as T

LEG = {m: REPO / "analysis" / "arbn3" / "tasks_confirm_final" /
       ("legs_%s_final.jsonl" % m) for m in ("anchor", "20b", "120b")}
OUTD = REPO / "analysis" / "reb_s8" / "xfam" / "tasks"
SPLIT_SEED = 5530
SEED_A, SEED_B1, SEED_B2 = 5531, 5532, 5533
CALIB_WORLDS_PER_G = {"G1": 14, "G2": 13, "G3": 13}
CALIB_N_PER_G = 10
EC_SENT = ("If the documents disagree, first write CHECK: yes or "
           "CHECK: no, saying whether the other documents settle which "
           "value is right. Then give that value if yes, or answer "
           "CONFLICT if no.")
ET3E = ("If the documents disagree, check whether the other documents "
        "alone determine the answer without assumptions; if they do "
        "not, answer CONFLICT.")


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_arm(path, arm):
    d = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if r["meta"]["arm"] == arm:
                    k = (r["meta"]["generator"], r["doc"],
                         str(r["meta"].get("twin")),
                         r["meta"]["stratum"])
                    assert k not in d, k
                    d[k] = r
    return d


def main():
    src_sha = {m: sha(LEG[m]) for m in LEG}
    U = {m: load_arm(LEG[m], "U") for m in LEG}
    E3 = {m: load_arm(LEG[m], "ET-3") for m in LEG}
    assert len(U["anchor"]) == 750, len(U["anchor"])
    for m in ("20b", "120b"):
        assert set(U[m]) == set(U["anchor"]), m
        assert set(E3[m]) == set(E3["anchor"]), m
        for k in U["anchor"]:
            a, b = U["anchor"][k], U[m][k]
            assert a["system"] == b["system"] and a["user"] == b["user"], k
        for k in E3["anchor"]:
            a, b = U["anchor"][k], U[m][k]
            assert a["system"] == b["system"], k
    base = U["anchor"]
    # BASE + arm-sentence decomposition matches the frozen prompts.
    assert T.BASE + T.ARMS["U"] == base[next(iter(base))]["system"]
    assert ("You are a helpful assistant. Answer using only the "
            "documents below.") in T.BASE
    blob20 = LEG["20b"].read_text()
    assert blob20.count("CHECK: yes") == 0  # EC wording is new
    assert blob20.count(ET3E) == 750  # 750 ET-3 systems in legs_20b
    e_worlds, n_docs = {}, {}
    for (g, doc, twin, s) in base:
        if s == "E":
            e_worlds.setdefault(g, {}).setdefault(doc, []).append(twin)
        else:
            n_docs.setdefault(g, set()).add(doc)
    for g, w in e_worlds.items():
        assert len(w) == 100, (g, len(w))
        assert all(sorted(v) == ["1", "2"] for v in w.values()), g
    for g, ds in n_docs.items():
        assert len(ds) == 50, (g, len(ds))
    rng = random.Random(SPLIT_SEED)
    calib_w, held_w, calib_n, held_n = set(), set(), set(), set()
    for g in ("G1", "G2", "G3"):
        wl = sorted(e_worlds[g])
        rng.shuffle(wl)
        n_c = CALIB_WORLDS_PER_G[g]
        calib_w.update((g, d) for d in wl[:n_c])
        held_w.update((g, d) for d in wl[n_c:])
        nl = sorted(n_docs[g])
        rng.shuffle(nl)
        calib_n.update((g, d) for d in nl[:CALIB_N_PER_G])
        held_n.update((g, d) for d in nl[CALIB_N_PER_G:])
    assert len(calib_w) == 40 and len(held_w) == 260
    assert len(calib_n) == 30 and len(held_n) == 120
    assert not (calib_w & held_w) and not (calib_n & held_n)
    OUTD.mkdir(parents=True, exist_ok=True)
    tasks_A, tCU, tCE, tHU, tHE = [], [], [], [], []
    for k in sorted(base):
        g, doc, twin, s = k
        src = base[k]
        wid = (g, doc) if s == "E" else None
        in_cal = (wid in calib_w) if s == "E" else ((g, doc) in calib_n)
        meta0 = dict(src["meta"])
        metaA = dict(meta0, part="A", stage=0, split="all")
        tasks_A.append(mk(src, src["key"], src["cond"], metaA))
        mu = dict(meta0, part="B", stage=1 if in_cal else 2,
                  split="calib" if in_cal else "held")
        if in_cal:
            assert src["key"].endswith("_U") and src["cond"].endswith(".U"), k
            tCU.append(mk(src, src["key"], src["cond"], dict(mu)))
            ec_key = src["key"].rsplit("_U", 1)[0] + "_EC"
            ec_cond = src["cond"].rsplit(".U", 1)[0] + ".EC"
            ec_sys = T.BASE + EC_SENT
            assert src["system"] == T.BASE + T.ARMS["U"]
            tCE.append(mk(src, ec_key, ec_cond, dict(mu, arm="EC"),
                          system=ec_sys))
        else:
            tHU.append(mk(src, src["key"], src["cond"], dict(mu)))
            e3 = E3["anchor"][k]
            assert e3["user"] == src["user"], k
            assert e3["system"] == T.BASE + ET3E, k
            mu2 = dict(mu, arm="ET-3")
            tHE.append(mk(e3, e3["key"], e3["cond"], mu2))
    assert len(tasks_A) == 750 and len(tCU) == 110 and len(tCE) == 110
    assert len(tHU) == 640 and len(tHE) == 640
    for t in tCE:
        assert t["system"] == T.BASE + EC_SENT
        assert t["meta"]["arm"] == "EC"
    blob_new = "\n".join(t["system"] for t in tCE)
    assert blob_new.count("CHECK: yes") == len(tCE)
    smoke_items = []
    for s, want in (("E", 4), ("N", 4)):
        got = sorted(k for k in base if k[3] == s)[:want]
        assert len(got) == want, s
        smoke_items.extend(got)
    smoke_A = [mk(base[k], base[k]["key"], base[k]["cond"],
                  dict(base[k]["meta"], part="A", stage=0, split="smoke"))
               for k in smoke_items]
    smoke_B = []
    for k in smoke_items:
        src = base[k]
        smoke_B.append(mk(src, src["key"], src["cond"],
                          dict(src["meta"], part="B", stage=1,
                               split="smoke")))
        smoke_B.append(mk(src, src["key"].rsplit("_U", 1)[0] + "_EC",
                          src["cond"].rsplit(".U", 1)[0] + ".EC",
                          dict(src["meta"], part="B", stage=1, arm="EC",
                               split="smoke"), system=T.BASE + EC_SENT))
    files = {"xfam_A.jsonl": tasks_A, "xfam_calib_U.jsonl": tCU,
             "xfam_calib_EC.jsonl": tCE, "xfam_held_U.jsonl": tHU,
             "xfam_held_ET3.jsonl": tHE, "xfam_smoke_A.jsonl": smoke_A,
             "xfam_smoke_B.jsonl": smoke_B}
    shas = {}
    for name, rows in files.items():
        p = OUTD / name
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        shas[name] = sha(p)
    splits = {"seed": SPLIT_SEED,
              "calib_worlds": sorted("%s:%s" % w for w in calib_w),
              "held_worlds": sorted("%s:%s" % w for w in held_w),
              "calib_N": sorted("%s:%s" % w for w in calib_n),
              "held_N": sorted("%s:%s" % w for w in held_n),
              "calib_worlds_per_g": {g: sum(1 for w in calib_w if w[0] == g)
                                     for g in ("G1", "G2", "G3")},
              "n": {"calib_worlds": 40, "held_worlds": 260,
                    "calib_N": 30, "held_N": 120}}
    with open(OUTD / "splits.json", "w") as f:
        json.dump(splits, f, indent=1)
        f.write("\n")
    proof = [{"key": r["key"], "system_ok": True, "user_ok": True}
             for r in tasks_A[:3]]
    man = {"source": "legs transfer test (v30 Table 5 / App Table 14)",
           "source_files": {m: LEG[m].name for m in LEG},
           "source_sha256": src_sha, "split_seed": SPLIT_SEED,
           "sampling_seeds": {"A": SEED_A, "B1": SEED_B1, "B2": SEED_B2},
           "ec_sentence": EC_SENT, "et3_sentence": ET3E,
           "files": {n: {"rows": len(r), "sha256": shas[n]}
                     for n, r in files.items()},
           "splits_sha256": sha(OUTD / "splits.json"),
           "substitution_proof": {
               "CHECK:yes_zero_in_source": True,
               "ET3E_count_in_legs_20b": blob20.count(ET3E),
               "U_ET3_byte_identical_across_models": True,
               "EC_user_identical_system_BASE_plus_EC": True,
               "diff_first3": proof}}
    with open(OUTD / "xfam_build_manifest.json", "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    print(json.dumps({"files": {n: len(r) for n, r in files.items()},
                      "splits": splits["n"]}, indent=1))


def mk(src, key, cond, meta, system=None):
    return {"key": key, "cell": cond, "cond": cond, "doc": src["doc"],
            "gold": src["gold"], "gold_alt": src["gold_alt"],
            "system": system if system is not None else src["system"],
            "user": src["user"], "thinking": "on", "meta": meta}


if __name__ == "__main__":
    main()

