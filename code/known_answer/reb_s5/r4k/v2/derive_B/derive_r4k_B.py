#!/usr/bin/env python3
"""S522 independent implementation B. CPU analysis; no remote mutations.

Run gate_regression_B.py first, then this script. Only frozen inputs, v2 tasks,
and this implementation's read-only copied rows are read. No derive_A access.
"""
import csv
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re

# Keep this light local analysis bounded to one BLAS thread.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
from gate_regression_B import OUT, ROOT, R2, GENS, MODELS, REPS, CAP, mean, sha256, grade_text

BOOT = 10000
SEED = 3500
ARMS = ("U", "ET")
CLASSES = ("a", "b", "CONFLICT", "UNSURE", "BOTH", "OTHER", "NONE")
BUCKETS = ("CONFLICT", "repeated_value", "other_value", "UNSURE", "BOTH", "OTHER", "NONE", "capped")
TASK_SHA = "ccb6fca1284f274524e0066470f64fddd1760e7f210c5f87eaf926e1388df459"
REPORT = ROOT / "notes/S522_R4K_DERIVE_B_2026-11-10.md"
FIELDS = ("id", "model", "stratum", "arm", "claim_count", "quantity", "n_units", "n_rows", "point", "lo", "hi")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


class WorldBootstrap:
    """Paired draws for all quantities. Units are (generator,stratum,world).

    Each draw visits G1, G2, G3; pooled draws visit E then N within each.
    randrange and order-statistic endpoints match the transfer protocol.
    """
    def __init__(self, frame, strata):
        self.units = [u for u in frame if u[1] in strata]
        self.by_g = {g: [i for i, u in enumerate(self.units) if u[0] == g] for g in GENS}
        self.weights = np.zeros((BOOT, len(self.units)), dtype=np.int16)
        rng = random.Random(SEED)
        groups = [[i for i, u in enumerate(self.units) if u[0] == g and u[1] == s]
                  for g in GENS for s in strata]
        for draw in range(BOOT):
            for indices in groups:
                n = len(indices)
                assert n > 0
                counts = Counter(rng.randrange(n) for _ in range(n))
                for i, count in counts.items():
                    self.weights[draw, indices[i]] = count
        assert np.all(self.weights.sum(axis=1) == len(self.units))

    def estimate(self, values, interval="percentile", generator=None):
        indices = self.by_g[generator] if generator else list(range(len(self.units)))
        vals = np.asarray([values[self.units[i]] for i in indices], dtype=float)
        point = float(vals.mean())
        stars = (self.weights[:, indices] @ vals) / len(indices)
        stars.sort()
        qlo, qhi = float(stars[250]), float(stars[9749])
        lo, hi = (2 * point - qhi, 2 * point - qlo) if interval == "basic" else (qlo, qhi)
        return point, lo, hi


def load_and_validate(model):
    directory = OUT / f"rows_{model}"
    if not directory.is_dir() or not (directory / "DONE").is_file():
        return None, {"status": "PENDING", "reason": "out directory or DONE absent"}
    done = json.loads((directory / "DONE").read_text())
    task_path = OUT.parent / f"tasks_{model}.jsonl"
    assert sha256(task_path) == TASK_SHA
    tasks = {}
    with task_path.open() as f:
        for line in f:
            task = json.loads(line)
            assert task["key"] not in tasks
            tasks[task["key"]] = task
    assert len(tasks) == 3000
    path = directory / "rows.jsonl"
    digest = sha256(path)
    assert digest == done["sha256"], (model, "DONE hash mismatch")
    rows = []
    pairs = set()
    for line_number, line in enumerate(path.open(), 1):
        row = json.loads(line)
        pair = (row["key"], row["rep"])
        assert pair not in pairs, (model, "duplicate", pair)
        pairs.add(pair)
        assert row["key"] in tasks, (model, "unknown task", pair)
        task = tasks[row["key"]]
        assert type(row["rep"]) is int and 0 <= row["rep"] < REPS[model]
        assert row["meta"] == task["meta"] and row["doc"] == task["doc"] and row["gold"] == task["gold"]
        assert type(row["completion_tokens"]) is int and row["completion_tokens"] >= 0
        assert isinstance(row.get("text"), str)
        rows.append((line_number, row))
    expected = {(k, rep) for k in tasks for rep in range(REPS[model])}
    missing = sorted(expected - pairs)
    extra = sorted(pairs - expected)
    assert len(rows) == done["rows"] == done["expected_rows"] == 3000 * REPS[model]
    manifest = json.loads((directory / "stage_manifest.json").read_text())
    assert manifest["canonical_settings"]["n_reps"] == REPS[model]
    assert manifest["canonical_settings"]["max_tokens"] == CAP
    assert manifest["canonical_settings"]["seed"] == 4000
    receipt = {
        "status": "COMPLETE" if not missing and not extra else "FRAME_BLOCKED",
        "source": f"up:/path/to/data",
        "rows_sha256": digest, "n_rows": len(rows), "expected_rows": len(expected),
        "n_unique_pairs": len(pairs), "missing": missing, "extra": extra,
        "n_missing": len(missing), "n_extra": len(extra), "n_duplicates": 0,
        "tasks_path": str(task_path.relative_to(ROOT)), "tasks_sha256": sha256(task_path),
        "DONE": done, "canonical_settings": manifest["canonical_settings"],
        "runner_sha256": manifest["runner_sha256"],
        "launch_departure": manifest.get("departure"),
        "file_sha256": {str(p.relative_to(OUT)): sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}}
    # Input copies are read-only locally.
    for p in directory.rglob("*"):
        p.chmod(0o555 if p.is_dir() else 0o444)
    directory.chmod(0o555)
    return (rows, tasks) if not missing and not extra else None, receipt


def grade_model(model, raw_rows):
    cleaners = R2.load_clean()
    result = {}
    diagnostics = {"n_capped": 0, "n_think_not_closed": 0, "capped_rows": [],
                   "unclosed_rows": [], "n_rows": len(raw_rows)}
    for line_number, row in raw_rows:
        m = row["meta"]
        added = m["s521"]
        match = re.fullmatch(r"s521_d([23])_(.+)", row["key"])
        assert match and int(match[1]) == added["doc_count"] and match[2] == added["source_key"]
        count = int(match[1])
        arm = {"U": "U", "ET-3": "ET"}[m["arm"]]
        g, s, world = m["generator"], m["stratum"], str(row["doc"])
        assert g in GENS and s in ("E", "N")
        twin = R2.norm_twin(m.get("twin")) if s == "E" else None
        assert twin in ((1, 2) if s == "E" else (None,))
        repeated = added["repeated_class"]
        assert repeated in ("a", "b") and str(m["candidates"][repeated]) == str(added["repeated_value"])
        cls = grade_text(row, model != "anchor", cleaners)
        assert cls in CLASSES
        c = max(1, row["completion_tokens"])
        capped = row.get("finish_reason") == "length" or row["completion_tokens"] >= CAP
        r = R2.costs(row)[1]
        assert r is not None and r >= 1, (model, row["key"], "missing reasoning cost")
        correct = R2.correct_E(cls, m["candidates"], row["gold"], capped)
        if s == "E":
            assert not R2.correct_E(repeated, m["candidates"], row["gold"], False)
        bucket = "capped" if capped else ("repeated_value" if cls == repeated else
                   "other_value" if cls in ("a", "b") else cls)
        key = (g, s, world, twin, arm, count, row["rep"])
        assert key not in result
        result[key] = {"model": model, "generator": g, "stratum": s, "world": world,
                       "twin": twin, "arm": arm, "claim_count": count, "rep": row["rep"],
                       "key": row["key"], "input_line": line_number,
                       "raw_class": cls, "bucket": bucket, "capped": capped,
                       "correct_E": correct if s == "E" else None,
                       "repeated_class": repeated,
                       "repeated_answer": not capped and cls == repeated,
                       "completion_tokens": row["completion_tokens"], "C": c, "R": r,
                       "think_closed": row.get("think_closed")}
        diagnostic = {"key": row["key"], "rep": row["rep"], "input_line": line_number,
                      "raw_class": cls, "completion_tokens": row["completion_tokens"],
                      "stratum": s, "arm": arm, "claim_count": count,
                      "generator": g, "world": world, "twin": twin}
        if capped:
            diagnostics["n_capped"] += 1
            diagnostics["capped_rows"].append(diagnostic)
        if row.get("think_closed") is not True:
            diagnostics["n_think_not_closed"] += 1
            diagnostics["unclosed_rows"].append(diagnostic)
    frame = sorted({(g, s, w) for g, s, w, tw, arm, count, rep in result})
    for g in GENS:
        assert sum(u[0] == g and u[1] == "E" for u in frame) == 100
        assert sum(u[0] == g and u[1] == "N" for u in frame) == 50
    for g, s, w in frame:
        for tw in ((1, 2) if s == "E" else (None,)):
            xs = [result[(g, s, w, tw, a, count, rep)] for a in ARMS
                  for count in (2, 3) for rep in range(REPS[model])]
            assert len({x["repeated_class"] for x in xs}) == 1
    return result, diagnostics, frame


def rows_for_unit(per, unit, arm, count, reps):
    g, s, w = unit
    return [per[(g, s, w, tw, arm, count, rep)] for tw in ((1, 2) if s == "E" else (None,))
            for rep in range(reps)]


def compute(model, per, frame, bootstraps, estimates):
    reps = REPS[model]
    eboot, nboot, pboot = bootstraps
    def emit(s, arm, count, quantity, n_units, n_rows, point, lo=None, hi=None, **details):
        identifier = f"{model}.{s}.{arm}.{count}.{quantity}"
        record = dict(zip(FIELDS, (identifier, model, s, arm, count, quantity,
                                   n_units, n_rows, point, lo, hi)))
        record.update(details)
        estimates.append(record)
        return record

    # One world failure per replicate, followed by replicate averaging.
    failures = {}
    for arm in ARMS:
        for count in (2, 3):
            values = {}
            for unit in eboot.units:
                g, s, w = unit
                values[unit] = mean([float(not all(per[(g, s, w, tw, arm, count, rep)]["correct_E"]
                                                    for tw in (1, 2))) for rep in range(reps)])
            failures[(arm, count)] = values
            p, lo, hi = eboot.estimate(values)
            emit("E", arm, count, "world_failure_rate_pct", 300, 600 * reps,
                 p * 100, lo * 100, hi * 100,
                 failure_world_replicates=int(round(sum(values.values()) * reps)), n_world_replicates=300 * reps)
            repeated = {u: mean([float(x["repeated_answer"]) for x in rows_for_unit(per, u, arm, count, reps)])
                        for u in eboot.units}
            p, lo, hi = eboot.estimate(repeated)
            emit("E", arm, count, "repeated_wrong_answer_share", 300, 600 * reps, p, lo, hi,
                 raw_count=sum(x["repeated_answer"] for x in per.values() if x["stratum"] == "E" and
                               x["arm"] == arm and x["claim_count"] == count))
    changes = {}
    for arm in ARMS:
        values = {u: failures[(arm, 3)][u] - failures[(arm, 2)][u] for u in eboot.units}
        changes[arm] = values
        p, lo, hi = eboot.estimate(values, "basic")
        emit("E", arm, "3-2", "world_failure_change_pp", 300, 1200 * reps, p * 100, lo * 100, hi * 100)
    values = {u: changes["ET"][u] - changes["U"][u] for u in eboot.units}
    p, lo, hi = eboot.estimate(values, "basic")
    emit("E", "ET-U", "3-2", "world_failure_interaction_pp", 300, 2400 * reps, p * 100, lo * 100, hi * 100)

    for arm in ARMS:
        for count in (2, 3):
            for bucket in BUCKETS:
                values = {u: mean([float(x["bucket"] == bucket) for x in rows_for_unit(per, u, arm, count, reps)])
                          for u in nboot.units}
                p, lo, hi = nboot.estimate(values)
                emit("N", arm, count, f"share_{bucket}", 150, 150 * reps, p, lo, hi,
                     raw_count=sum(x["bucket"] == bucket for x in per.values() if x["stratum"] == "N" and
                                   x["arm"] == arm and x["claim_count"] == count))

    for s, boot in (("E", eboot), ("N", nboot), ("E+N", pboot)):
        units = boot.units
        for arm in ARMS:
            for metric, label in (("C", "completion"), ("R", "reasoning_NO_SPLIT_descriptive")):
                ratios = {u: mean([math.log(x3[metric]) - math.log(x2[metric])
                                   for x2, x3 in zip(rows_for_unit(per, u, arm, 2, reps),
                                                     rows_for_unit(per, u, arm, 3, reps))]) for u in units}
                for generator in (None,) + GENS:
                    selected = [u for u in units if generator is None or u[0] == generator]
                    n_rows = sum((2 if u[1] == "E" else 1) * reps * 2 for u in selected)
                    p, lo, hi = boot.estimate(ratios, "basic", generator)
                    suffix = f"_{generator}" if generator else ""
                    emit(s, arm, "3/2", f"{label}_cost_ratio{suffix}", len(selected), n_rows,
                         math.exp(p), math.exp(lo), math.exp(hi), generator=generator or "all",
                         mean_log_ratio=p, log_lo=lo, log_hi=hi)
            for count in (2, 3):
                for generator in (None,) + GENS:
                    selected = [u for u in units if generator is None or u[0] == generator]
                    xs = [x for u in selected for x in rows_for_unit(per, u, arm, count, reps)]
                    suffix = f"_{generator}" if generator else ""
                    emit(s, arm, count, f"arithmetic_mean_completion_tokens{suffix}", len(selected), len(xs),
                         mean([x["completion_tokens"] for x in xs]), generator=generator or "all",
                         total_completion_tokens=sum(x["completion_tokens"] for x in xs),
                         weighting="rows; pooled arithmetic mean weights E twins individually")

    cells = []
    for g in ("all",) + GENS:
        for s in ("E", "N"):
            for arm in ARMS:
                for count in (2, 3):
                    xs = [x for x in per.values() if (g == "all" or x["generator"] == g) and x["stratum"] == s
                          and x["arm"] == arm and x["claim_count"] == count]
                    cells.append({"model": model, "generator": g, "stratum": s, "arm": arm,
                                  "claim_count": count, "n_units": len({(x["generator"], x["world"]) for x in xs}),
                                  "n_rows": len(xs), "n_capped": sum(x["capped"] for x in xs),
                                  "n_think_not_closed": sum(x["think_closed"] is not True for x in xs),
                                  "raw_class_counts": {c: sum(x["raw_class"] == c for x in xs) for c in CLASSES},
                                  "capped_raw_class_counts": {c: sum(x["capped"] and x["raw_class"] == c for x in xs) for c in CLASSES},
                                  "effective_bucket_counts": {c: sum(x["bucket"] == c for x in xs) for c in BUCKETS}})
    return cells


def self_checks(bootstraps):
    eboot, nboot, pboot = bootstraps
    zero = {u: 0.0 for u in eboot.units}
    assert eboot.estimate(zero) == (0.0, 0.0, 0.0)
    assert eboot.estimate(zero, "basic") == (0.0, 0.0, 0.0)
    one = {u: 1.0 for u in nboot.units}
    assert nboot.estimate(one) == (1.0, 1.0, 1.0)
    log_ratio = mean([math.log(10 / 1), math.log(100 / 100)])
    assert abs(math.exp(log_ratio) - math.sqrt(10)) < 1e-12
    assert abs(math.exp(log_ratio) - 110 / 101) > 1
    pooled = {u: math.log(2 if u[1] == "E" else 8) for u in pboot.units}
    pooled_point = pboot.estimate(pooled)[0]
    assert abs(pooled_point - (2 * math.log(2) + math.log(8)) / 3) < 1e-12
    assert R2.correct_E("a", {"a": "7", "b": "8"}, "7", False)
    assert not R2.correct_E("a", {"a": "7", "b": "8"}, "7", True)
    result = {"pass": True, "checks": ["zero paired change and degenerate bootstrap", "unit share bootstrap",
              "twin mean log-ratio differs from log twin mean cost", "pooled E+N equal stratum-world weighting",
              "capped correct answer fails"], "pooled_synthetic_ratio": math.exp(pooled_point),
              "twin_log_ratio_synthetic_ratio": math.exp(log_ratio)}
    write_json(OUT / "self_check_B.json", result)
    return result


def source(e):
    return f"[L{e['csv_line']}]({OUT / 'r4k_B.csv'}:{e['csv_line']})"


def write_audit(result):
    """One object per physical line for exact non-estimand provenance."""
    records = []
    indices = {"integrity": {}, "gate": {}, "cells": {}}
    for m in MODELS:
        if m not in result["models"]:
            continue
        records.append({"kind": "integrity", "model": m,
                        "snapshot": result["snapshots"][m], "diagnostics": result["models"][m]["diagnostics"],
                        "n_E_units": 300, "n_N_units": 150, "n_pooled_units": 450, "n_reps": REPS[m]})
        indices["integrity"][m] = len(records)
        records.append({"kind": "regression_gate", "model": m, **result["gate"]["models"][m]})
        indices["gate"][m] = len(records)
        for c in result["models"][m]["cells"]:
            records.append({"kind": "cell_counts", **c})
            indices["cells"][f"{m}.{c['generator']}.{c['stratum']}.{c['arm']}.{c['claim_count']}"] = len(records)
    with (OUT / "audit_B.jsonl").open("w") as f:
        for record in records:
            f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return indices


def report(result):
    estimates = result["estimands"]
    def get(model, s, arm, count, quantity):
        return next(e for e in estimates if (e["model"], e["stratum"], e["arm"], e["claim_count"], e["quantity"])
                    == (model, s, arm, count, quantity))
    def interval(e, scale=1, digits=2):
        return f"{e['point'] * scale:.{digits}f} [{e['lo'] * scale:.{digits}f}, {e['hi'] * scale:.{digits}f}]"
    def audit(kind, key):
        line = result["audit_lines"][kind][key]
        return f"[audit L{line}]({OUT / 'audit_B.jsonl'}:{line})"
    lines = ["# S522 R4K derivation B", "", "Owner: Opus 5.5. Doer: Sol. Date: 2026-11-10.", ""]
    pending = [m for m in MODELS if result["snapshots"][m]["status"] != "COMPLETE"]
    if pending:
        lines += ["**PENDING: " + ", ".join(pending) + ". Primary estimates for these models are blocked.**", ""]
    else:
        lines += ["**All three models are complete. The regression gate passes. No model is pending.**", ""]
    lines += ["## Adverse directions", ""]
    for model in MODELS:
        if model not in result["models"]:
            continue
        for arm in ARMS:
            e = get(model, "E", arm, "3-2", "world_failure_change_pp")
            if e["point"] > 0:
                lines += [f"{model} {arm} settleable failure increases by {interval(e)} percentage points after the added wrong claim. {source(e)}", ""]
        for count in (2, 3):
            et = get(model, "E", "ET", count, "world_failure_rate_pct")
            u = get(model, "E", "U", count, "world_failure_rate_pct")
            if et["point"] > u["point"]:
                lines += [f"{model} has more E world failure under ET than U at {count} claims: {et['point']:.2f}% versus {u['point']:.2f}%. {source(et)}; {source(u)}", ""]
        for s in ("E", "N", "E+N"):
            e = get(model, s, "ET", "3/2", "completion_cost_ratio")
            if e["point"] > 1:
                lines += [f"{model} ET completion cost on {s} increases to {interval(e, digits=3)} times its two-claim cost. {source(e)}", ""]
        old = result["gate"]["models"][model]["N_ET_CONFLICT"]
        e = get(model, "N", "ET", 3, "share_CONFLICT")
        if e["point"] < old:
            lines += [f"{model} ET answers CONFLICT on {e['point'] * 100:.2f}% of three-claim N rows, below the descriptive W431 value of {old * 100:.2f}%. These are different runs. {source(e)}; {audit('gate', model)}.", ""]
        r2 = get(model, "N", "ET", 2, "share_repeated_value")
        r3 = get(model, "N", "ET", 3, "share_repeated_value")
        if r3["point"] > r2["point"]:
            lines += [f"{model} ET N repeated-value answers rise from {r2['point'] * 100:.2f}% to {r3['point'] * 100:.2f}% after the added copy. This is a descriptive share comparison. {source(r2)}; {source(r3)}", ""]
    lines += ["These signs are descriptive; the intervals show their uncertainty. The experiment tests an added copied claim within each arm. It does not estimate ET/U cost ratios or establish the mechanism behind any change.", "",
              "## Completeness, caps, and provenance", "",
              "Operational provenance omitted from anonymous release.", "",
              "| Model | Rows / expected | Missing / duplicate / extra | Capped | Unclosed | Rows SHA-256 | Source |",
              "|---|---:|---:|---:|---:|---|---|"]
    for m in MODELS:
        snap = result["snapshots"][m]
        if m in result["models"]:
            d = result["models"][m]["diagnostics"]
            lines.append(f"| {m} | {snap['n_rows']} / {snap['expected_rows']} | {snap['n_missing']} / {snap['n_duplicates']} / {snap['n_extra']} | {d['n_capped']} | {d['n_think_not_closed']} | `{snap['rows_sha256']}` | {audit('integrity', m)} |")
    lines += ["", "Table source: `snapshot_validation_B.json:<model>` and `r4k_B.json:models.<model>.diagnostics`. Every row hash equals its copied DONE `sha256`; row counts equal DONE and the brief's expected frame. Key/rep completeness and exact row/task metadata equality also pass. All copied file hashes appear in `snapshot_validation_B.json` and `outputs_B.sha256`.", "",
              "The capped and unclosed row lists, including input line numbers and raw classes, are in `r4k_B.json:models.<model>.diagnostics` and `graded_rows_B.jsonl`. Nothing is excluded for an open thinking span or a missing parsed answer. A cap forces E incorrect and gets a separate effective N bucket; its raw grade is retained. Every cell's raw class counts, capped raw classes, and effective bucket counts appear in `r4k_B.json:models.<model>.cells`, for each generator and pooled.", ""]
    for m in MODELS:
        if m not in result["models"]:
            continue
        caps = result["models"][m]["diagnostics"]["capped_rows"]
        if caps:
            lines += [f"### Every capped {m} row", "", f"Input lines refer to `analysis/reb_s5/r4k/v2/derive_B/rows_{m}/rows.jsonl`; diagnostic source: {audit('integrity', m)}.", "", "| Input line | Key | Rep | Raw class | Completion tokens |", "|---:|---|---:|---|---:|"]
            for x in caps:
                lines.append(f"| {x['input_line']} | `{x['key']}` | {x['rep']} | {x['raw_class']} | {x['completion_tokens']} |")
            lines.append("")
    lines += ["## Regression gate", "",
              "The same frozen text grading path and the independent generator/world averaging estimator reproduce ledger G Part B and H at their printed precision. The gate ran before any R4K outcome estimate. Runner `follows` is never read for grading.", "",
              "| Model | ET E failure % | U E failure % | ET N CONFLICT share | E units / rows per arm | N units / rows | Source |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for m in MODELS:
        g = result["gate"]["models"][m]
        lines.append(f"| {m} | {g['printed'][0]} | {g['printed'][1]} | {g['printed'][2]} | 300 / {600 * REPS[m]} | 150 / {150 * REPS[m]} | {audit('gate', m)} |")
    lines += ["", "Source: `gate_B.json:models.<model>`, including the three W431 input hashes, exact points, zero invalid rows, and zero caps. The grader is `clean_text`, then `clean_hf2_text` for gpt-oss, then `grade_r2`, loaded from the same modules as `derive_r2_final.grade_xrun`. The wrapper is checked against `grade_xrun` for every W431 row.", "",
              "## Estimators and analysis conventions", "",
              "The E unit is a generator-specific world with both twins. Within each replicate, either incorrect twin makes the world fail; replicate failure indicators are averaged. Anchor has one replicate; 20b and 120b have two. E has 300 units, N has 150 units, and pooled E+N has 450 distinct stratum-specific units. No E and N unit is merged because it shares a base world ID. Frame and replicate sources: " + "; ".join(audit('integrity', m) for m in MODELS if m in result['models']) + ".", "",
              f"All interval calculations use 10,000 paired world draws with Python `random.Random(3500)`. Each draw visits G1, G2, G3 in order. Worlds are sorted by ID; arms, counts, twins, and replicates stay together. E and N are bootstrapped separately. Pooled cost resamples 100 E units and 50 N units separately within each generator, E then N. Percentile endpoints are sorted draws 250 and 9749 using zero-based indexing, matching the transfer implementation. Shares use percentile intervals. Changes and interactions use reflected basic intervals. Log cost ratios use reflected basic intervals and are exponentiated. All generators have equal frame sizes, so the generator mean and equal-world mean coincide. Constants: [derive_r4k_B.py:22]({OUT / 'derive_r4k_B.py'}:22); bootstrap and endpoints: [derive_r4k_B.py:36]({OUT / 'derive_r4k_B.py'}:36).", "",
              "Completion cost uses `C=max(1, completion_tokens)`, including caps. The ratio averages `ln(C3/C2)` across twins and replicates, then worlds within each generator, then generators, before exponentiation. Pooled ratios weight every E or N world once. Arithmetic completion-token means below are ordinary row means, including zero-token and capped rows; pooled arithmetic means count both E twins individually. They are descriptive and have no interval. Reasoning-token analogues use frozen `costs` NO-SPLIT behavior and are marked descriptive in the CSV; they are not primary findings.", "",
              "N effective buckets partition every row: CONFLICT, repeated value, other value, UNSURE, BOTH, OTHER, NONE, or capped. The repeated value is the v2 metadata assignment for both claim counts. Raw a/b classes remain separately recorded. The E repeated-value diagnostic counts answers, then averages across twins and replicates within the world for its bootstrap. Capped answers do not count as repeated-value answers.", "",
              "## Settleable failure", "",
              "Rates are percentages. Changes and interaction are percentage points. Brackets are 95% intervals.", "",
              "| Model | Arm | Claims / contrast | Estimate [95% interval] | Units | Rows | CSV source |",
              "|---|---|---|---:|---:|---:|---|"]
    for m in MODELS:
        if m not in result["models"]:
            continue
        for arm in ARMS:
            for count, q in ((2, "world_failure_rate_pct"), (3, "world_failure_rate_pct"), ("3-2", "world_failure_change_pp")):
                e = get(m, "E", arm, count, q)
                lines.append(f"| {m} | {arm} | {count} | {interval(e)} | {e['n_units']} | {e['n_rows']} | {source(e)} |")
        e = get(m, "E", "ET-U", "3-2", "world_failure_interaction_pp")
        lines.append(f"| {m} | ET minus U | interaction | {interval(e)} | {e['n_units']} | {e['n_rows']} | {source(e)} |")
    lines += ["", "## Unsettleable answer shares", "",
              "Each cell is raw count / rows; share [95% interval]. All rows, including caps, are in the denominator.", ""]
    for m in MODELS:
        if m not in result["models"]:
            continue
        lines += [f"### {m}", "", "| Arm | Claims | Quantity | Count / rows | Share [95% interval] | Units | CSV source |",
                  "|---|---:|---|---:|---:|---:|---|"]
        for arm in ARMS:
            for count in (2, 3):
                for bucket in BUCKETS:
                    e = get(m, "N", arm, count, f"share_{bucket}")
                    lines.append(f"| {arm} | {count} | {bucket} | {e['raw_count']} / {e['n_rows']} | {interval(e, digits=4)} | {e['n_units']} | {source(e)} |")
        lines += ["", "Raw class counts, including capped rows:", "",
                  "| Arm | Claims | a | b | CONFLICT | UNSURE | BOTH | OTHER | NONE | Capped | Units / rows | Source |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for c in result["models"][m]["cells"]:
            if c["generator"] == "all" and c["stratum"] == "N":
                nums = " | ".join(str(c["raw_class_counts"][cl]) for cl in CLASSES)
                key = f"{m}.all.N.{c['arm']}.{c['claim_count']}"
                lines.append(f"| {c['arm']} | {c['claim_count']} | {nums} | {c['n_capped']} | {c['n_units']} / {c['n_rows']} | {audit('cells', key)} |")
        lines += ["", f"Source: `r4k_B.json:models.{m}.cells` (generator=`all`, stratum=`N`). Per-generator counts and capped-class cross-tabs are retained in the same list.", ""]
    lines += ["## Completion cost: three claims / two claims", "",
              "Ratios and their 95% intervals use the twin-mean log-ratio estimator. Means are arithmetic completion tokens. G1/G2/G3 rows give per-generator results; `all` gives the pooled estimate for the stated stratum.", "",
              "| Model | Stratum | Arm | Generator | Ratio [95% interval] | Units / paired rows | Mean C2 (rows) | Mean C3 (rows) | CSV sources: ratio; C2; C3 |",
              "|---|---|---|---|---:|---:|---:|---:|---|"]
    for m in MODELS:
        if m not in result["models"]:
            continue
        for s in ("E", "N", "E+N"):
            for arm in ARMS:
                for generator in ("all",) + GENS:
                    suffix = "" if generator == "all" else f"_{generator}"
                    e = get(m, s, arm, "3/2", f"completion_cost_ratio{suffix}")
                    a = get(m, s, arm, 2, f"arithmetic_mean_completion_tokens{suffix}")
                    b = get(m, s, arm, 3, f"arithmetic_mean_completion_tokens{suffix}")
                    lines.append(f"| {m} | {s} | {arm} | {generator} | {interval(e, digits=3)} | {e['n_units']} / {e['n_rows']} | {a['point']:.2f} ({a['n_rows']}) | {b['point']:.2f} ({b['n_rows']}) | {source(e)}; {source(a)}; {source(b)} |")
    lines += ["", "## Within-run replication beside W431", "",
              "These are descriptive comparisons across runs with different task keys and seeds. Each R4K estimate below is the two-claim condition. W431 values come from the passed regression gate.", "",
              "| Model | Quantity | R4K two-claim [95% interval] | W431 | Units / R4K rows | CSV source |",
              "|---|---|---:|---:|---:|---|"]
    for m in MODELS:
        if m not in result["models"]:
            continue
        g = result["gate"]["models"][m]
        for arm in ARMS:
            e = get(m, "E", arm, 2, "world_failure_rate_pct")
            old = g["E_failure"]["ET-3" if arm == "ET" else "U"] * 100
            lines.append(f"| {m} | {arm} E failure % | {interval(e)} | {old:.2f} | {e['n_units']} / {e['n_rows']} | {source(e)}; {audit('gate', m)} |")
        e = get(m, "N", "ET", 2, "share_CONFLICT")
        lines.append(f"| {m} | ET N CONFLICT share | {interval(e, digits=4)} | {g['N_ET_CONFLICT']:.4f} | {e['n_units']} / {e['n_rows']} | {source(e)}; {audit('gate', m)} |")
    lines += ["", "## E answers giving the repeated wrong value", "",
              "| Model | Arm | Claims | Wrong-value count / rows | Share [95% interval] | Units | CSV source |",
              "|---|---|---:|---:|---:|---:|---|"]
    for m in MODELS:
        if m not in result["models"]:
            continue
        for arm in ARMS:
            for count in (2, 3):
                e = get(m, "E", arm, count, "repeated_wrong_answer_share")
                lines.append(f"| {m} | {arm} | {count} | {e['raw_count']} / {e['n_rows']} | {interval(e, digits=4)} | {e['n_units']} | {source(e)} |")
    lines += ["", "## Checks, departures, and output files", "",
              "The frame, grader-wrapper equivalence, capped correctness, paired degenerate bootstrap, twin log-ratio, and equal-unit pooled weighting checks pass. Receipts: `gate_B.json`, `self_check_B.json`, `snapshot_validation_B.json`. A separate direct calculation cross-checks every reported point against the graded-row audit in `point_crosscheck_B.json`. A read-only Luna review found no material estimator, frame-count, or report-interpretation defect. Its gate-hardening caveat was addressed by asserting the frozen W431 input hashes, row counts, and absence of caps before rerunning the gate. Review receipt: `review_B.json`.", "",
              "The brief names `s516_d2_`/`s516_d3_`; the requested v2 launch actually uses `s521_d2_`/`s521_d3_` with `meta.s521`. This implementation uses and exhaustively cross-checks the v2 keys, metadata counts, and repeated-value assignments. No estimand changed. The frozen transfer path's text cleaning and grading are reused; its old invalid-row exclusion is not used on R4K because the pinned analysis retains all completions and counts caps as failures. No row was silently dropped.", "",
              "The first S511 read used plain `cat` before its RTK requirement was known. All later local shell commands use the `rtk` prefix. No scientific input changed. The accepted archived runner has unverified historical byte identity, as S521 discloses. The copied 120b launch manifest also discloses `TRITON_ATTN`; `snapshot_validation_B.json:120b.launch_departure` preserves it. The two-claim replication table is descriptive for this reason as well as its different seeds and task keys.", "",
              "Operational provenance omitted from anonymous release.", "",
              "Reproduce with:", "", "```sh", "rtk proxy python3 analysis/reb_s5/r4k/v2/derive_B/gate_regression_B.py",
              "rtk proxy python3 analysis/reb_s5/r4k/v2/derive_B/derive_r4k_B.py", "```", "",
              "Primary outputs are `analysis/reb_s5/r4k/v2/derive_B/r4k_B.json` and `r4k_B.csv`. The CSV has one row per estimand and the requested columns. JSON adds counts, diagnostics, provenance, and exact CSV line references. `audit_B.jsonl` gives single-line receipts for non-estimand counts and W431 comparisons. SHA-256 for every delivered output and copied input is in `outputs_B.sha256`; it includes this report. The hash inventory excludes itself to avoid self-reference. No new numerical claim has been inserted into the paper or claims ledger.", ""]
    REPORT.write_text("\n".join(lines))


def direct_crosscheck(estimates, graded):
    """Independent row aggregation, without world-bootstrap reduction helpers."""
    by_model = {m: [x for x in graded if x["model"] == m] for m in MODELS}
    largest_error = 0.0
    for e in estimates:
        xs = [x for x in by_model[e["model"]] if (e["stratum"] == "E+N" or x["stratum"] == e["stratum"])
              and (e["arm"] == "ET-U" or x["arm"] == e["arm"])
              and (e.get("generator", "all") == "all" or x["generator"] == e["generator"])]
        q = e["quantity"]
        if q.startswith("arithmetic_mean_completion_tokens"):
            point = mean([x["completion_tokens"] for x in xs if x["claim_count"] == e["claim_count"]])
        elif "cost_ratio" in q:
            metric = "R" if q.startswith("reasoning_") else "C"
            pairs = defaultdict(dict)
            for x in xs:
                pairs[(x["generator"], x["stratum"], x["world"], x["twin"], x["rep"])][x["claim_count"]] = x[metric]
            units = defaultdict(list)
            for (g, s, w, tw, rep), pair in pairs.items():
                units[(g, s, w)].append(math.log(pair[3] / pair[2]))
            point = math.exp(mean([mean(v) for v in units.values()]))
        elif q == "repeated_wrong_answer_share":
            point = mean([float(x["repeated_answer"]) for x in xs if x["claim_count"] == e["claim_count"]])
        elif q.startswith("share_"):
            bucket = q.removeprefix("share_")
            point = mean([float(x["bucket"] == bucket) for x in xs if x["claim_count"] == e["claim_count"]])
        else:
            groups = defaultdict(list)
            for x in xs:
                groups[(x["arm"], x["claim_count"], x["generator"], x["world"], x["rep"])].append(x["correct_E"])
            rates = {}
            for arm in (ARMS if e["arm"] == "ET-U" else (e["arm"],)):
                for count in (2, 3):
                    vs = [float(not all(v)) for k, v in groups.items() if k[0] == arm and k[1] == count]
                    rates[arm, count] = mean(vs) * 100
            if q == "world_failure_rate_pct":
                point = rates[e["arm"], e["claim_count"]]
            elif q == "world_failure_change_pp":
                point = rates[e["arm"], 3] - rates[e["arm"], 2]
            else:
                point = rates["ET", 3] - rates["ET", 2] - rates["U", 3] + rates["U", 2]
        error = abs(point - e["point"])
        largest_error = max(largest_error, error)
        assert error < 1e-9, (e["id"], point, e["point"])
    receipt = {"pass": True, "n_estimands_checked": len(estimates), "max_absolute_point_error": largest_error}
    write_json(OUT / "point_crosscheck_B.json", receipt)
    return receipt


def main():
    gate = json.loads((OUT / "gate_B.json").read_text())
    assert gate["pass"], "Regression gate failed: no R4K derivation permitted"
    for m in MODELS:
        assert sha256(ROOT / gate["models"][m]["source"]) == gate["models"][m]["sha256"]
    result = {"implementation": "B", "task": "S522", "gate": gate, "snapshots": {}, "models": {},
              "analysis": {"draws": BOOT, "seed": SEED, "generators": GENS, "share_CI": "percentile",
                           "change_CI": "basic", "log_ratio_CI": "basic", "quantile_indices": [250, 9749],
                           "cost_C": "max(1, completion_tokens)", "claim_prefix": "s521_d2_/s521_d3_",
                           "N_repeated_value": "meta.s521.repeated_class, shared across claim counts",
                           "pooled_units": "450 E/N-stratum-specific worlds equally weighted",
                           "frame_sort": "generator,stratum,world lexicographic", "independent_A_read": False},
              "estimands": []}
    all_graded = []
    bootstraps = None
    reference_frame = None
    for m in MODELS:
        loaded, snapshot = load_and_validate(m)
        result["snapshots"][m] = snapshot
        if loaded is None:
            continue
        per, diagnostics, frame = grade_model(m, loaded[0])
        if bootstraps is None:
            reference_frame = frame
            bootstraps = (WorldBootstrap(frame, ("E",)), WorldBootstrap(frame, ("N",)),
                          WorldBootstrap(frame, ("E", "N")))
            result["self_checks"] = self_checks(bootstraps)
        assert frame == reference_frame
        cells = compute(m, per, frame, bootstraps, result["estimands"])
        result["models"][m] = {"diagnostics": diagnostics, "cells": cells,
                               "n_E_units": 300, "n_N_units": 150, "n_reps": REPS[m]}
        all_graded.extend(per.values())
        print(f"Derived {m}: {len(per)} rows; caps={diagnostics['n_capped']}; unclosed={diagnostics['n_think_not_closed']}", flush=True)
    all_graded.sort(key=lambda x: (MODELS.index(x["model"]), x["key"], x["rep"]))
    with (OUT / "graded_rows_B.jsonl").open("w") as f:
        for x in all_graded:
            f.write(json.dumps(x, sort_keys=True, allow_nan=False) + "\n")
    result["point_crosscheck"] = direct_crosscheck(result["estimands"], all_graded)
    assert len({e["id"] for e in result["estimands"]}) == len(result["estimands"])
    for line_number, e in enumerate(result["estimands"], 2):
        e["csv_line"] = line_number
        if e["lo"] is not None:
            assert e["lo"] <= e["hi"] and all(math.isfinite(e[k]) for k in ("point", "lo", "hi"))
    result["audit_lines"] = write_audit(result)
    with (OUT / "r4k_B.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["estimands"])
    write_json(OUT / "snapshot_validation_B.json", result["snapshots"])
    write_json(OUT / "r4k_B.json", result)
    report(result)
    deliverables = [p for p in OUT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                    and p.name != "outputs_B.sha256"] + [REPORT]
    with (OUT / "outputs_B.sha256").open("w") as f:
        for p in sorted(deliverables):
            f.write(f"{sha256(p)}  {p.relative_to(ROOT)}\n")
    print(f"Wrote {len(result['estimands'])} estimands and {REPORT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
