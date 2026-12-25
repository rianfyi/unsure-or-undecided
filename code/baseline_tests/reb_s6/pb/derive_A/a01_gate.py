"""R4K v2 two-claim regression gate with my grading code (impl A)."""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_load as F
from autil import HERE, ROOT, dump, load_jsonl
from mymap import _tokens

CAP = 126976
GENS = ("G1", "G2", "G3")
EXPECTED = {"anchor": (0.0033, 0.0033, 1.0000),
            "20b": (0.0250, 0.0633, 0.9333),
            "120b": (0.2383, 0.1050, 0.9667)}


def grade_text(text, model_key, candidates):
    t = F.HF1.clean_text(text or "")
    if model_key != "anchor":
        t = F.HF1.clean_text(F.HF2.clean_hf2_text(t))
    return F.R2.grade_r2(t, {"a": candidates[0], "b": candidates[1]})


def gold_label(candidates, gold):
    norm = _tokens(str(gold))
    hits = [i for i, v in enumerate(candidates) if _tokens(v) == norm]
    if len(hits) == 1:
        return "a" if hits[0] == 0 else "b"
    return "a" if len(hits) == 2 else None


def gate_model(model):
    tasks = {}
    with open(ROOT / "analysis" / "reb_s5" / "r4k" / "v2"
              / f"tasks_{model}.jsonl") as f:
        for line in f:
            t = json.loads(line)
            tasks[t["key"]] = t
    rows = load_jsonl(HERE / f"r4k_rows_{model}" / "rows.jsonl")
    assert len(rows) == {"anchor": 3000, "20b": 6000,
                         "120b": 6000}[model], len(rows)
    seen = set()
    fails = defaultdict(list)
    nconf = []
    for r in rows:
        key = (r["key"], r["rep"])
        assert key not in seen, key
        seen.add(key)
        t = tasks[r["key"]]
        m = t["meta"]
        if m["s521"]["doc_count"] != 2:
            continue
        cands = [m["candidates"]["a"], m["candidates"]["b"]]
        cls, _ = grade_text(r.get("text"), model, cands)
        cap = (r.get("finish_reason") == "length"
               or r.get("completion_tokens", 0) >= CAP)
        arm = "U" if m["arm"] == "U" else "ET"
        if m["stratum"] == "E":
            ok = (not cap and cls in ("a", "b")
                  and cls == gold_label(cands, r["gold"]))
            fails[(m["generator"], arm)].append(
                (str(t["doc"]), int(m["twin"]), r["rep"], float(not ok)))
        else:
            if arm == "ET":
                nconf.append(float(cls == "CONFLICT" and not cap))
    vals = {}
    for arm in ("U", "ET"):
        per_g = []
        for g in GENS:
            by_world = defaultdict(list)
            for doc, twin, rep, f in fails[(g, arm)]:
                by_world[(doc, rep)].append(f)
            assert len(by_world) == 100 * {"anchor": 1}.get(model, 2), (
                model, arm, g, len(by_world))
            per_g.append(sum(max(v) for v in by_world.values())
                         / len(by_world))
        vals[arm] = sum(per_g) / len(per_g)
    vals["nconf"] = sum(nconf) / len(nconf)
    assert len(nconf) == 150 * {"anchor": 1, "20b": 2,
                               "120b": 2}[model], len(nconf)
    got = (round(vals["U"], 4), round(vals["ET"], 4),
           round(vals["nconf"], 4))
    return {"model": model, "n_rows": len(rows), "U": vals["U"],
            "ET": vals["ET"], "N_ET_CONFLICT": vals["nconf"],
            "rounded": list(got), "expected": list(EXPECTED[model]),
            "pass": got == EXPECTED[model]}


def main():
    res = {"models": {}, "status": "PASS"}
    for model in ("anchor", "20b", "120b"):
        res["models"][model] = gate_model(model)
        if not res["models"][model]["pass"]:
            res["status"] = "FAIL"
        print(model, res["models"][model]["rounded"],
              "expected", res["models"][model]["expected"])
    dump(res, HERE / "regression_gate_A.json")
    print("GATE", res["status"])
    assert res["status"] == "PASS"


if __name__ == "__main__":
    main()
