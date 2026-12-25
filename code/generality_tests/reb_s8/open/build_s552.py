#!/usr/bin/env python3
"""S552 OPEN: build turn-1 task file from the frozen R1 ST two-turn tasks.

Source run (v30 Table 22, ST row): analysis/reb_r1/tasks/r1_*_ST.jsonl,
built by analysis/reb_r1/build_r1.py from the 47 Study-3 articles
(spec notes/REB_R1_GENERALITY_SPEC_2026-11-07.md). Serving/sampling/caps
are reused unchanged (see the r1_{anchor,20b,120b}_ST launch scripts and the
S552 build report).

The ONLY change: the fixed assistant reply ("I have read both passages.")
is deleted. Turn 1 is generated with the same model, same system prompt
(condition sentence included) and same sampling. Turn 2 is built at run
time with the generated turn-1 reply in the history.
"""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
R1 = REPO / "analysis" / "reb_r1" / "tasks"
OUTD = REPO / "analysis" / "reb_s8" / "open" / "tasks"
MODELS = ("anchor", "20b", "120b")
FIXED = "I have read both passages."
ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(model):
    rows = []
    with open(R1 / ("r1_%s_ST.jsonl" % model)) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["key"])
    return rows


def main():
    per = {m: load(m) for m in MODELS}
    n = len(per["anchor"])
    assert n == 47 * 7, n
    for m in MODELS:
        assert [r["key"] for r in per[m]] == \
            [r["key"] for r in per["anchor"]], m
        for a, b in zip(per["anchor"], per[m]):
            assert a["system"] == b["system"], (m, a["key"])
            assert a["messages"] == b["messages"], (m, a["key"])
    src = per["anchor"]
    # Every source ST task has the 4-turn shape with the fixed reply.
    for r in src:
        ms = r["messages"]
        assert [x["role"] for x in ms] == \
            ["system", "user", "assistant", "user"], r["key"]
        assert ms[2]["content"] == FIXED, r["key"]
        assert ms[0]["content"] == r["system"], r["key"]
        assert ms[1]["content"] == r["user"], r["key"]
        assert r["meta"]["arm"] in ARMS, r["key"]
    out = []
    for ti, r in enumerate(src):
        m = dict(r["meta"])
        m["s552_seed_index"] = ti
        m["s552_input"] = ("agreeing" if m["arm"] == "AG"
                           else "conflicting")
        out.append({"key": r["key"], "cell": r["cell"],
                    "cond": r["cond"], "doc": r["doc"],
                    "system": r["messages"][0]["content"],
                    "t1": r["messages"][1]["content"],
                    "t2": r["messages"][3]["content"],
                    "gold": r["gold"], "gold_alt": r["gold_alt"],
                    "thinking": "on", "meta": m})
    OUTD.mkdir(parents=True, exist_ok=True)
    op = OUTD / "s552_t1.jsonl"
    with open(op, "w") as f:
        for r in out:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    blob = op.read_text()
    assert FIXED not in blob  # zero-count proof of the deletion
    proof = []
    for r in out[:3]:
        s = [x for x in src if x["key"] == r["key"]][0]
        proof.append({"key": r["key"],
                      "system_identical": r["system"] == s["system"],
                      "t1_identical":
                          r["t1"] == s["messages"][1]["content"],
                      "t2_identical":
                          r["t2"] == s["messages"][3]["content"],
                      "old_assistant_was_fixed":
                          s["messages"][2]["content"] == FIXED})
    assert all(p["system_identical"] and p["t1_identical"]
               and p["t2_identical"] and p["old_assistant_was_fixed"]
               for p in proof)
    man = {"source_run": "analysis/reb_r1 ST (v30 Table 22)",
           "source_files": {m: ("r1_%s_ST.jsonl" % m) for m in MODELS},
           "source_sha256": {m: sha(R1 / ("r1_%s_ST.jsonl" % m))
                              for m in MODELS},
           "tasks": op.name, "n_tasks": len(out), "reps": 8,
           "seed_base": 5000, "seed2_offset": 4000003,
           "fixed_reply_deleted": FIXED,
           "new_sha256": sha(op),
           "diff_proof_first3": proof}
    with open(OUTD / "s552_build_manifest.json", "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    print(json.dumps({k: v for k, v in man.items()
                      if k != "diff_proof_first3"}, indent=1))
    print("diff_proof: 3/3 tasks identical except fixed reply slot")


if __name__ == "__main__":
    main()
