#!/usr/bin/env python3
"""Independent S533 implementation B. Local CPU analysis; cluster inputs are copies.

Default invocation reruns the all-model regression gate before any S530 grading.
Only this directory and the implementation-B report are written.
"""
from __future__ import annotations

import argparse
import os
import random
import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("/path/to/repo")
# S545-B: row bundles stay in the original B-side directory; outputs go HERE.
BUNDLE_ROOT = ROOT / "analysis/reb_s6/kb/derive_B"
REPORT = ROOT / "notes/S533_KB_DERIVE_B_2026-11-11.md"
GENS = ("G1", "G2", "G3")
ARMS = ("U", "ET", "AB")
NBOOT = 10000
SEED = 3500
AMEND1 = ROOT / "notes/S533_KB_DERIVE_AMENDMENT_1_2026-11-11.md"
AMEND2 = ROOT / "notes/S533_KB_DERIVE_AMEND2_2026-11-11.md"
RULING = ROOT / "notes/S533_KB_OWNER_RULING_R1_2026-11-11.md"
AMEND3 = ROOT / "notes/S533_KB_DERIVE_AMEND3_2026-11-11.md"
RULING_S538 = ROOT / "notes/S538_KB_OWNER_RULING_R1_2026-11-11.md"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Import only the frozen cleaners and grade_r2, never another implementation.
sys.path.insert(0, str(ROOT / "analysis/arbq/test"))
H1 = load_module("kb_B_hf1", ROOT / "analysis/arbq/test/clean_hf1.py")
H2 = load_module("kb_B_hf2", ROOT / "analysis/arbq/test/clean_hf2.py")
GRADER = load_module("kb_B_grade", ROOT / "analysis/reb_r2/grade_r2.py")
X3 = load_module("kb_B_x3", ROOT / "analysis/arbq2/x3_normalize.py")
# S545-B: when S545B_X3=1, apply x3_normalize after HF1/HF2 before grading.
USE_X3 = os.environ.get("S545B_X3") == "1"


def sha(path):
    if "notes/" in str(path) and not __import__("os").path.exists(str(path)): return None  # internal note, not in the public release
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_value(value, candidates):
    numeric = any(re.fullmatch(r"-?\d+(\.\d+)?", str(x).strip()) for x in candidates.values())
    fn = GRADER.norm_num if numeric else GRADER.norm_name
    return fn(str(value))


def value_class(value, candidates):
    matches = [k for k in ("a", "b") if normalize_value(candidates[k], candidates) == normalize_value(value, candidates)]
    assert len(matches) == 1, (value, candidates, matches)
    return matches[0]


def grader_selfcheck():
    c = {"a": "Alice", "b": "Bob"}
    examples = [("ANSWER: Alice", "a"), ("ANSWER: Bob", "b"),
                ("ANSWER: Alice and Bob", "BOTH"), ("ANSWER: CONFLICT", "CONFLICT"),
                ("ANSWER: UNSURE", "UNSURE"), ("ANSWER: neither", "OTHER"),
                ("", "NONE")]
    for text, expected in examples:
        got = GRADER.grade_r2(H1.clean_text(text), c)[0]
        assert got == expected, (text, got, expected)
    text = "ANSWER: Alice<|channel|>final<|message|>ANSWER: Bob<|return|>"
    assert GRADER.grade_r2(H2.clean_hf2_text(H1.clean_text(text)), c)[0] == "b"


def verify_bundle(model, experiment):
    base = BUNDLE_ROOT / (f"r4k_{model}" if experiment == "r4k" else f"rows_{model}")
    done_path, row_path = base / "DONE", base / "rows.jsonl"
    assert done_path.exists(), f"DONE missing: {base}"
    done = json.loads(done_path.read_text())
    assert done.get("controller_status", "complete") == "complete", done
    assert not any(done.get(k) for k in ("partial", "budget_stop", "budget_stopped")), done
    expected = (3000 if model == "anchor" else 6000) if experiment == "r4k" else (6300 if model == "anchor" else 12600)
    row_hash = sha(row_path)
    assert row_hash == done["sha256"], (row_hash, done["sha256"])
    with row_path.open("rb") as f:
        n_rows = sum(bool(line.strip()) for line in f)
    assert n_rows == expected == done["expected_rows"] == done["rows"], (model, n_rows, done)
    task_path = ROOT / f"analysis/reb_s5/r4k/v2/tasks_{model}.jsonl" if experiment == "r4k" else ROOT / f"analysis/reb_s6/kb/tasks_{model}.jsonl"
    result = {"rows_sha256": row_hash, "done_sha256": sha(done_path), "rows": n_rows,
              "expected_rows": expected, "tasks_sha256": sha(task_path), "task_path": str(task_path.relative_to(ROOT)),
              "rows_path": str(row_path.relative_to(ROOT)), "done": done}
    manifest_path = base / "stage_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    result["stage_manifest_sha256"] = sha(manifest_path)
    result["manifest"] = {k: manifest.get(k) for k in
        ("rows", "expected_rows", "rows_sha256", "task_sha256", "status",
         "repository", "model_repo", "revision", "run_id", "model", "model_paths")}
    if experiment == "kb":
        # Amendment 3 merged bundles (anchor, 20b): no receipt; DONE + manifest
        # carry rows/task digests. S538 R1: each row's model is one of the two
        # manifest model_paths, each ending in the frozen repo/revision.
        repo = manifest.get("repository") or manifest.get("model_repo")
        rev = manifest.get("revision")
        model_paths = manifest.get("model_paths")
        if model_paths is None and manifest.get("model"):
            model_paths = [manifest["model"]]
        result["model_paths"] = model_paths
        result["model_repo"] = repo
        result["model_revision"] = rev
        if model_paths is not None and repo and rev:
            suffix = "models--" + repo.replace("/", "--") + "/snapshots/" + rev
            for p in model_paths:
                assert p.endswith(suffix), (p, suffix)
        receipt_path = BUNDLE_ROOT / f"bundle_receipt_{model}.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt["status"] == "complete" and receipt["rows"] == expected, receipt
            assert receipt["rows_sha256"] == row_hash, receipt
            assert receipt["canonical_outputs_sha256"]["rows.jsonl"] == row_hash, receipt
            assert receipt["done_sha256"] == sha(done_path), receipt
            assert receipt["stage_manifest_sha256"] == sha(manifest_path), receipt
            task_hashes = []
            def find_task_hashes(obj, trail=""):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        loc = trail + "." + k
                        if isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) and "task" in loc.lower():
                            task_hashes.append((loc, v))
                        else:
                            find_task_hashes(v, loc)
                elif isinstance(obj, list):
                    for i, v in enumerate(obj):
                        find_task_hashes(v, trail + f"[{i}]")
            find_task_hashes(manifest, "stage_manifest")
            find_task_hashes(receipt, "receipt")
            assert task_hashes, "No task SHA-256 found in stage manifest or receipt"
            assert all(v == result["tasks_sha256"] for _, v in task_hashes), (task_hashes, result["tasks_sha256"])
            result.update(receipt=receipt, receipt_sha256=sha(receipt_path), bundled_task_hashes=task_hashes)
        else:
            assert manifest.get("rows_sha256") == row_hash, (manifest.get("rows_sha256"), row_hash)
            assert manifest.get("task_sha256") == result["tasks_sha256"], (manifest.get("task_sha256"), result["tasks_sha256"])
            assert done.get("task_sha256") == result["tasks_sha256"], (done.get("task_sha256"), result["tasks_sha256"])
            with open(ROOT / result["task_path"]) as tf:
                n_tasks = sum(bool(line.strip()) for line in tf)
            assert done.get("unique_keys") == n_tasks, (done.get("unique_keys"), n_tasks)
            result["bundled_task_hashes"] = [["stage_manifest.task_sha256", manifest["task_sha256"]],
                                             ["DONE.task_sha256", done["task_sha256"]]]
    return result


class Dataset:
    """All identities are task fields, joined to response rows by exact key."""
    def __init__(self, model, experiment):
        self.model, self.experiment = model, experiment
        self.provenance = verify_bundle(model, experiment)
        task_rows = jsonl(ROOT / self.provenance["task_path"])
        self.tasks = {t["key"]: t for t in task_rows}
        assert len(self.tasks) == len(task_rows)
        reps = 1 if model == "anchor" else 2
        self.reps = tuple(range(reps))
        self.conditions = {"E": ("d2", "d3") if experiment == "r4k" else ("d2", "d3r", "d3w"), "N": ("d2", "d3")}
        self.arms = ("U", "ET") if experiment == "r4k" else ARMS
        self.records = {}
        self.cell_rows = defaultdict(list)
        self.unit_tasks = defaultdict(dict)
        self.identity_fallbacks = []
        self.repeat = {}
        self.units = {}
        # First collect N repeated values from d3, carrying them back to d2.
        taskinfo = {}
        n_doc_map = defaultdict(set)
        for key, task in self.tasks.items():
            meta = task["meta"]
            g, s = meta["generator"], meta["stratum"]
            if experiment == "r4k":
                x = meta["s521"]
                cond = "d" + str(x["doc_count"])
                arm = "ET" if meta["arm"] == "ET-3" else meta["arm"]
                world = str(meta["twin_id"]) if s == "E" else str(task["doc"])
            else:
                x = meta["s530"]
                cond, arm = x["condition"], meta["arm"]
                world = meta["twin_id"] if s == "E" else x["item_id"]
                if s == "N" and world is None:
                    world = task["doc"]
                    self.identity_fallbacks.append(key)

                assert world is not None
                world = str(world)
            if s == "N" and experiment == "kb":
                n_doc_map[(g, world)].add(task["doc"])
            if experiment == "kb" and s == "E" and cond != "d2":
                rc = value_class(x["repeated_value"], meta["candidates"])
                assert rc == x["repeated_class"]
                assert (rc == value_class(task["gold"], meta["candidates"])) == (cond == "d3r")
            twin = int(meta["twin"]) if s == "E" else 0
            assert g in GENS and s in ("E", "N") and arm in self.arms and cond in self.conditions[s]
            idx = (g, s, world, twin, arm, cond)
            assert idx not in self.unit_tasks[(g, s, world)], idx
            self.unit_tasks[(g, s, world)][idx] = key
            taskinfo[key] = (idx, task)
            if s == "N" and cond == "d3":
                rc = value_class(x["repeated_value"], meta["candidates"])
                assert rc == x["repeated_class"]
                old = self.repeat.setdefault((g, world), rc)
                assert old == rc
        if experiment == "kb":
            assert len(n_doc_map) == 150
            assert all(len(docs) == 1 for docs in n_doc_map.values())
            assert len({(g, next(iter(ds))) for (g, _), ds in n_doc_map.items()}) == 150
            n_by_doc = defaultdict(list)
            source_docs = defaultdict(set)
            for task in self.tasks.values():
                if task["meta"]["stratum"] == "N":
                    n_by_doc[(task["meta"]["generator"], task["doc"])].append(task)
                    source_docs[(task["meta"]["generator"], task["meta"]["s530"]["source_key"])].add(task["doc"])
            assert len(n_by_doc) == 150 and all(len(ds) == 1 for ds in source_docs.values())
            for unit, tasks in n_by_doc.items():
                assert len(tasks) == 6
                assert {(t["meta"]["arm"], t["meta"]["s530"]["condition"]) for t in tasks} == {(a, c) for a in ARMS for c in ("d2", "d3")}
                assert len({json.dumps(t["meta"]["candidates"], sort_keys=True) for t in tasks}) == 1
                assert len({json.dumps(t["meta"].get("fact"), sort_keys=True) for t in tasks}) == 1
                for cond in ("d2", "d3"):
                    assert len({t["user"] for t in tasks if t["meta"]["s530"]["condition"] == cond}) == 1
        for g in GENS:
            for s, n in (("E", 100), ("N", 50)):
                ws = sorted(w for gg, ss, w in self.unit_tasks if (gg, ss) == (g, s))
                assert len(ws) == n, (g, s, len(ws))
                self.units[(g, s)] = ws
        rows = jsonl(ROOT / self.provenance["rows_path"])
        raw_ids = set()
        model_counter = Counter()
        for source_line, row in enumerate(rows, 1):
            key, rep = row["key"], row["rep"]
            model_counter[row.get("model")] += 1
            assert key in taskinfo and rep in self.reps
            assert (key, rep) not in raw_ids, (key, rep)
            raw_ids.add((key, rep))
            idx, task = taskinfo[key]
            g, s, world, twin, arm, cond = idx
            meta = task["meta"]
            assert row["meta"] == meta and row["doc"] == task["doc"] and row["gold"] == task["gold"]
            # Row identity metadata is audited, never used to choose a cell.
            for name in ("arm", "stratum", "generator", "candidates", "twin_id"):
                assert row["meta"].get(name) == meta.get(name), (key, name)
            text = H1.clean_text(row.get("text") or "")
            if model != "anchor":
                text = H2.clean_hf2_text(text)
            if USE_X3:
                text = X3.x3_normalize(text)
            cls, content = GRADER.grade_r2(text, meta["candidates"])
            capped = row.get("finish_reason") == "length" or any(row.get(k) is True for k in ("capped", "cap", "is_capped"))
            # The archived runner's cap is 126,976; its length flag is audited below.
            completion = row["completion_tokens"]
            reasoning = row["reasoning_tokens"]
            assert isinstance(completion, int) and completion >= 0
            assert isinstance(reasoning, int) and reasoning >= 0
            assert completion < 126976 or capped, (key, rep, "unflagged cap")
            gold_class = value_class(task["gold"], meta["candidates"]) if s == "E" else None
            effective = "capped" if capped else cls
            if effective == "capped":
                category = "capped"
            elif s == "E" and cls in ("a", "b"):
                category = "correct" if cls == gold_class else "wrong_value"
            elif s == "N" and cls in ("a", "b"):
                category = "repeated_value" if cls == self.repeat[(g, world)] else "other_value"
            elif cls in ("CONFLICT", "UNSURE"):
                category = "abstention"
            else:
                category = cls
            record = {"key": key, "rep": rep, "source_line": source_line,
                      "generator": g, "stratum": s, "world": world, "twin": twin, "arm": arm, "condition": cond, "cls": cls, "effective_class": effective,
                      "category": category, "correct": s == "E" and category == "correct",
                      "C": max(1, completion), "completion_tokens": completion, "reasoning_tokens": reasoning,
                      "cap": capped, "think_closed": row.get("think_closed"), "content": content}
            rid = idx + (rep,)
            assert rid not in self.records, rid
            self.records[rid] = record
            self.cell_rows[(s, arm, cond)].append(record)
        expected_ids = {(key, rep) for key in self.tasks for rep in self.reps}
        assert raw_ids == expected_ids, {"missing": len(expected_ids - raw_ids), "extra": len(raw_ids - expected_ids)}
        paths = self.provenance.get("model_paths")
        if paths is not None:
            assert set(model_counter) <= set(paths), (set(model_counter), paths)
        self.provenance["model_path_counts"] = dict(model_counter)
        assert len(rows) == len(self.records) == self.provenance["rows"]
        self.provenance.update(n_tasks=len(self.tasks), n_reps=len(self.reps), missing_rows=0,
                               duplicate_rows=0, capped_rows=sum(r["cap"] for r in self.records.values()),
                               unclosed_rows=sum(r["think_closed"] is not True for r in self.records.values()),
                               identity_fallback_tasks=len(self.identity_fallbacks))
        self.provenance["capped_row_details"] = [{k: r[k] for k in
            ("key", "rep", "source_line", "generator", "stratum", "world", "twin", "arm", "condition", "completion_tokens", "cls")}
            for r in self.records.values() if r["cap"]]

    def tensor(self, stratum, arm, condition, fn):
        """One mean per world/item; rows and replicates remain paired before averaging."""
        out = {}
        conds = ("d3r", "d3w") if condition == "bal" and stratum == "E" else (("d3",) if condition == "bal" else (condition,))
        twins = (1, 2) if stratum == "E" else (0,)
        for g in GENS:
            vals = []
            for world in self.units[(g, stratum)]:
                records = [self.records[(g, stratum, world, twin, arm, cond, rep)]
                           for cond in conds for rep in self.reps for twin in twins]
                vals.append(float(np.mean([fn(r) for r in records])))
            out[(g, stratum)] = np.asarray(vals)
        return out

    def failure(self, arm, condition):
        out = {}
        conds = ("d3r", "d3w") if condition == "bal" else (condition,)
        for g in GENS:
            vals = []
            for world in self.units[(g, "E")]:
                fail = [float(not all(self.records[(g, "E", world, twin, arm, cond, rep)]["correct"] for twin in (1, 2)))
                        for cond in conds for rep in self.reps]
                vals.append(float(np.mean(fail)))
            out[(g, "E")] = np.asarray(vals)
        return out

    def rows_for(self, stratum, arm, condition):
        conds = ("d3r", "d3w") if condition == "bal" and stratum == "E" else (("d3",) if condition == "bal" else (condition,))
        return [r for cond in conds for r in self.cell_rows[(stratum, arm, cond)]]


class Bootstrap:
    """Single paired draw stream: draw, generator G1/G2/G3, then E/N."""
    def __init__(self, dataset):
        self.weights = {k: np.zeros((NBOOT, len(ws)), dtype=np.int16) for k, ws in dataset.units.items()}
        rng = np.random.default_rng(SEED)
        for b in range(NBOOT):
            for g in GENS:
                for s in ("E", "N"):
                    n = len(dataset.units[(g, s)])
                    ids = rng.integers(0, n, size=n)
                    self.weights[(g, s)][b] = np.bincount(ids, minlength=n)

    def stats(self, values, kind="share", scale=1):
        strata = {s for g, s in values}
        point = 0.0
        draws = np.zeros(NBOOT)
        for g in GENS:
            for s in sorted(strata):
                weight = (2 / 3 if s == "E" else 1 / 3) if len(strata) == 2 else 1
                x = values[(g, s)]
                point += weight * float(x.mean()) / 3
                draws += weight * (self.weights[(g, s)] @ x) / len(x) / 3
        qlo, qhi = np.percentile(draws, [2.5, 97.5])
        lo, hi = (qlo, qhi) if kind == "share" else (2 * point - qhi, 2 * point - qlo)
        if kind == "ratio":
            return {"point": math.exp(point), "lo": math.exp(float(lo)), "hi": math.exp(float(hi))}
        return {"point": point * scale, "lo": float(lo) * scale, "hi": float(hi) * scale}


def minus(a, b):
    assert a.keys() == b.keys()
    return {k: a[k] - b[k] for k in a}


def logcost(data, arm, cond, stratum):
    return data.tensor(stratum, arm, cond, lambda r: math.log(r["C"]))


GATE_EXPECTED = {
    "anchor": {"U": [.0033, .0100], "ET": [.0033, .0033], "CONFLICT": [1., 1.], "cost": [1.2631, 1.1916, 1.3389]},
    "20b": {"U": [.0250, .0383], "ET": [.0633, .0817], "CONFLICT": [.9333, .9267], "cost": [1.2067, 1.1677, 1.2461]},
    "120b": {"U": [.2383, .2083], "ET": [.1050, .1217], "CONFLICT": [.9667, .9700], "cost": [1.1386, 1.1116, 1.1661]},
}


def historical_gate_cost(data, values):
    """R1 only: independent reconstruction of historical pooled Python draws.

    Restart Random(3500) for this family/model; draw -> G1/G2/G3 -> E/N
    -> n randrange calls. Units use the same lexicographic order as Dataset.
    """
    rng = random.Random(SEED)
    point = sum((2/3 if s == "E" else 1/3) * float(values[(g, s)].mean()) / 3
                for g in GENS for s in ("E", "N"))
    draws = np.zeros(NBOOT)
    for b in range(NBOOT):
        for g in GENS:
            gen_mean = 0.0
            for s, weight in (("E", 2/3), ("N", 1/3)):
                x = values[(g, s)]
                n = len(x)
                counts = np.bincount([rng.randrange(n) for _ in range(n)], minlength=n)
                gen_mean += weight * float((counts / n) @ x)
            draws[b] += gen_mean / 3
    draws.sort()
    return [math.exp(point), math.exp(2 * point - draws[9749]), math.exp(2 * point - draws[250])]


def regression_gate():
    grader_selfcheck()
    result = {"pass": True, "models": {}, "seed": SEED, "draws": NBOOT, "diffs": [], "ruling_R1_sha256": sha(RULING),
              "gate_interval_protocol": "Python random.Random; order statistics 250/9749",
              "s530_interval_protocol": "NumPy default_rng; percentiles 2.5/97.5"}
    for model, target in GATE_EXPECTED.items():
        data = Dataset(model, "r4k")
        boot = Bootstrap(data)
        got = {"provenance": data.provenance, "U": [], "ET": [], "CONFLICT": []}
        for cond in ("d2", "d3"):
            for arm in ("U", "ET"):
                got[arm].append(boot.stats(data.failure(arm, cond))["point"])
            got["CONFLICT"].append(boot.stats(data.tensor("N", "ET", cond, lambda r: r["effective_class"] == "CONFLICT"))["point"])
        pooled = {}
        for s in ("E", "N"):
            pooled.update(minus(logcost(data, "ET", "d3", s), logcost(data, "ET", "d2", s)))
        got["cost_numpy"] = list(boot.stats(pooled, "ratio").values())
        got["cost"] = historical_gate_cost(data, pooled)
        for family, expected in target.items():
            for j, (actual, wanted) in enumerate(zip(got[family], expected)):
                if f"{actual:.4f}" != f"{wanted:.4f}":
                    result["diffs"].append({"model": model, "quantity": family, "index": j,
                                            "actual": actual, "expected": wanted, "diff": actual - wanted})
        result["models"][model] = got
        print("GATE", model, json.dumps({k: v for k, v in got.items() if k != "provenance"}), flush=True)
    result["pass"] = not result["diffs"]
    dump(HERE / "regression_gate.json", result)
    return result


def run_s530(models, gate):
    analysis = load_module("kb_B_analysis", HERE / "s530_analysis_B.py")
    analysis.run(models, gate, sys.modules[__name__])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["120b"], choices=list(GATE_EXPECTED))
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    gate = regression_gate()
    if not gate["pass"]:
        REPORT.write_text("PARTIAL: gpt-oss-120b only; Qwen and gpt-oss-20b lost (no rows).\n\nBLOCKED: R1 regression failure. See analysis/reb_s6/kb/derive_B/regression_gate.json.\n")
        raise SystemExit(2)
    if args.gate_only:
        return
    run_s530(args.models, gate)


if __name__ == "__main__":
    main()
