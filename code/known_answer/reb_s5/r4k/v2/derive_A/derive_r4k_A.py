#!/usr/bin/env python3
"""S522 independent implementation A. CPU derivation; never reads derive_B."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "analysis/reb_r2"))
import derive_r2_final as transfer

GENS = ("G1", "G2", "G3")
MODELS = ("anchor", "20b", "120b")
REPS = {"anchor": 1, "20b": 2, "120b": 2}
CAP = 126976
H12 = transfer.load_clean()
FIELDS = ["id", "model", "stratum", "arm", "claim_count", "quantity",
          "n_units", "n_rows", "point", "lo", "hi"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_unique(path):
    rows = {}
    with Path(path).open() as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise AssertionError(f"blank row {path}:{line_no}")
            row = json.loads(line)
            key = (row["key"], row["rep"])
            assert key not in rows, ("duplicate", path, key)
            rows[key] = row
    return rows


def mean(xs):
    return sum(xs) / len(xs)


def world_failure(records, arm, count=None):
    """Average replicate OR-of-twin failure, then equally weight worlds."""
    grouped = defaultdict(list)
    for key, row in records.items():
        if count is None:
            g, s, w, twin, a, rep = key
        else:
            g, s, w, twin, a, d, rep = key
            if d != count:
                continue
        if s == "E" and a == arm:
            grouped[(g, w, rep)].append((twin, row))
    out = {g: {} for g in GENS}
    for (g, w, rep), twins in grouped.items():
        assert sorted(t for t, _ in twins) == [1, 2]
        fail = float(not all(transfer.correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                             for _, x in twins))
        out[g].setdefault(w, []).append(fail)
    return {g: {w: mean(v) for w, v in worlds.items()} for g, worlds in out.items()}


def regression_gate():
    expected = {"anchor": ("0.0", "0.0", "1.00"),
                "20b": ("7.5", "0.8", "0.94"),
                "120b": ("10.0", "23.7", "0.95")}
    result = {"status": "PASS", "models": {}}
    for model in MODELS:
        alias = "qwen" if model == "anchor" else model
        path = ROOT / f"analysis/reb_r2/xrun/legs_{alias}.jsonl"
        rows = load_unique(path)
        per, invalid = transfer.grade_xrun(rows, model != "anchor", CAP, H12)
        failures = {}
        for arm in ("U", "ET-3"):
            fw = world_failure(per, arm)
            assert all(len(fw[g]) == 100 for g in GENS)
            failures[arm] = mean([mean(list(fw[g].values())) for g in GENS])
        ns = [x for k, x in per.items() if k[1] == "N" and k[4] == "ET-3"]
        assert len(ns) == 150 * REPS[model]
        conflict = mean([float(x["cls"] == "CONFLICT" and not x["cap"]) for x in ns])
        printed = (f"{100 * failures['ET-3']:.1f}", f"{100 * failures['U']:.1f}", f"{conflict:.2f}")
        result["models"][model] = {
            "source": str(path.relative_to(ROOT)), "sha256": sha(path),
            "n_rows": len(rows), "n_invalid": invalid,
            "ET_failure": failures["ET-3"], "U_failure": failures["U"],
            "ET_N_CONFLICT": conflict, "printed_ET_U_CONFLICT": list(printed),
            "expected": list(expected[model]), "pass": printed == expected[model] and invalid == 0,
            "n_E_units": 300, "n_E_rows_per_arm": 600 * REPS[model],
            "n_N_units": 150, "n_N_rows_per_arm": len(ns),
        }
        if not result["models"][model]["pass"]:
            result["status"] = "FAIL"
    dump(HERE / "regression_gate.json", result)
    print(json.dumps(result, indent=2))
    assert result["status"] == "PASS", "Regression gate failed: STOP before R4K derivation"
    return result


def verify_bundle(model):
    folder = HERE / f"rows_{model}"
    if not (folder / "DONE").is_file():
        return {"status": "PENDING", "reason": "local copied DONE absent"}
    done = json.loads((folder / "DONE").read_text())
    rows_path = folder / "rows.jsonl"
    digest = sha(rows_path)
    rows = load_unique(rows_path)
    expected = 3000 * REPS[model]
    assert digest == done["sha256"], (model, "DONE SHA mismatch")
    assert len(rows) == done["rows"] == done["expected_rows"] == expected
    assert done["n_reps"] == REPS[model]
    files = {str(p.relative_to(ROOT)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    return {"status": "VERIFIED", "n_rows": len(rows), "expected_rows": expected,
            "rows_sha256": digest, "files": files}


class Bootstrap:
    """Frozen Python RNG, shared draws across all columns of a family.

    E and N each restart Random(3500), matching the transfer bootstrap.
    The pooled family restarts it too and draws E then N within G1/G2/G3.
    Worlds are sorted by ID. Replicates/twins/conditions never resample alone.
    """
    def __init__(self):
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
        import numpy as np
        self.np = np
        self.weights = {}
        for family in ("E", "N", "E+N"):
            strata = ("E", "N") if family == "E+N" else (family,)
            mats = {(g, s): np.zeros((10000, 100 if s == "E" else 50))
                    for g in GENS for s in strata}
            rng = random.Random(3500)
            for b in range(10000):
                for g in GENS:
                    for s in strata:
                        mat = mats[(g, s)]
                        n = mat.shape[1]
                        for _ in range(n):
                            mat[b, rng.randrange(n)] += 1.0 / n
            self.weights[family] = mats

    def estimate(self, values, family, generator="ALL", kind="share"):
        """values keyed by (generator,stratum) -> sorted world values."""
        np = self.np
        gs = GENS if generator == "ALL" else (generator,)
        point_parts, draws_parts = [], []
        for g in gs:
            if family == "E+N":
                parts = [("E", 2 / 3), ("N", 1 / 3)]
            else:
                parts = [(family, 1.0)]
            p, d = 0.0, np.zeros(10000)
            for s, weight in parts:
                vec = np.asarray(values[(g, s)], dtype=float)
                assert len(vec) == (100 if s == "E" else 50)
                p += weight * float(vec.mean())
                d += weight * (self.weights[family][(g, s)] @ vec)
            point_parts.append(p)
            draws_parts.append(d)
        point = mean(point_parts)
        draws = np.mean(draws_parts, axis=0)
        draws.sort()
        qlo, qhi = float(draws[250]), float(draws[9749])
        lo, hi = (qlo, qhi) if kind == "share" else (2 * point - qhi, 2 * point - qlo)
        if kind == "ratio":
            return tuple(math.exp(x) for x in (point, lo, hi))
        if kind == "pp":
            return tuple(100 * x for x in (point, lo, hi))
        if kind == "share":
            lo, hi = max(0.0, lo), min(1.0, hi)
        return point, lo, hi


def grade_model(model):
    task_path = HERE.parent / f"tasks_{model}.jsonl"
    tasks = transfer.load_tasks(task_path)
    assert len(tasks) == 3000
    rows = load_unique(HERE / f"rows_{model}/rows.jsonl")
    stage = json.loads((HERE / f"rows_{model}/stage_manifest.json").read_text())
    assert sha(task_path) == stage["task_sha256"]
    expected = {(k, rep) for k in tasks for rep in range(REPS[model])}
    missing, extra = sorted(expected - rows.keys()), sorted(rows.keys() - expected)
    audit = {"task_file": str(task_path.relative_to(ROOT)), "task_sha256": sha(task_path),
             "missing_rows": missing, "extra_rows": extra, "missing_n": len(missing),
             "extra_n": len(extra), "n_rows": len(rows), "capped_rows": [],
             "unclosed_rows": [], "cells": {}, "key_prefix": "s521_d{2,3}_"}
    if missing or extra:
        audit["status"] = "BLOCKED_INCOMPLETE_FRAME"
        return {}, audit, []
    per, graded = {}, []
    cell_counts = Counter()
    cells = defaultdict(list)
    # Prove exact equality to grade_xrun on every row it accepts.
    legacy = {}
    legacy_invalid = 0
    for count in (2, 3):
        sub = {k: r for k, r in rows.items() if tasks[k[0]]["meta"]["s521"]["doc_count"] == count}
        old, invalid = transfer.grade_xrun(sub, model != "anchor", CAP, H12)
        legacy[count] = old
        legacy_invalid += invalid
    for line_no, ((key, rep), row) in enumerate(rows.items(), 1):
        task = tasks[key]
        meta = task["meta"]
        assert row["meta"] == meta and row["doc"] == task["doc"] and row["gold"] == task["gold"]
        count = meta["s521"]["doc_count"]
        assert key.startswith(f"s521_d{count}_") and count in (2, 3)
        g, s, w = meta["generator"], meta["stratum"], str(task["doc"])
        a = "ET" if meta["arm"] == "ET-3" else meta["arm"]
        assert a in ("U", "ET") and g in GENS and s in ("E", "N")
        twin = transfer.norm_twin(meta.get("twin")) if s == "E" else None
        assert twin in ((1, 2) if s == "E" else (None,))
        assert type(row["completion_tokens"]) is int and row["completion_tokens"] >= 0
        cap = row.get("finish_reason") == "length" or row["completion_tokens"] >= CAP
        text = H12[0].clean_text(row.get("text") or "")
        if model != "anchor":
            text = H12[1].clean_hf2_text(text)
        cls, content = transfer.G2.grade_r2(text, meta["candidates"])
        assert cls in ("a", "b", "CONFLICT", "UNSURE", "BOTH", "OTHER", "NONE")
        repeated = meta["s521"]["repeated_class"]
        assert meta["candidates"][repeated] == meta["s521"]["repeated_value"]
        if s == "E":
            assert not transfer.correct_E(repeated, meta["candidates"], task["gold"], False)
        record = {"cls": cls, "cap": cap, "C": max(1, row["completion_tokens"]),
                  "tokens": row["completion_tokens"], "cands": meta["candidates"],
                  "gold": task["gold"], "repeated": repeated,
                  "effective": "CAPPED" if cap else ("REPEATED" if cls == repeated else
                               "OTHER_VALUE" if cls in ("a", "b") else cls)}
        unitkey = (g, s, w, twin, a, count, rep)
        assert unitkey not in per
        per[unitkey] = record
        oldkey = (g, s, w, twin, meta["arm"], rep)
        if oldkey in legacy[count]:
            assert legacy[count][oldkey]["cls"] == cls and legacy[count][oldkey]["cap"] == cap
        detail = {"key": key, "rep": rep, "source_line": line_no, "generator": g,
                  "stratum": s, "world": w, "twin": twin, "arm": a, "claim_count": count,
                  "raw_class": cls, "capped": cap, "completion_tokens": row["completion_tokens"],
                  "think_closed": row.get("think_closed"), "repeated_class": repeated,
                  "effective_class": record["effective"], "correct_E":
                  transfer.correct_E(cls, meta["candidates"], task["gold"], cap) if s == "E" else None}
        graded.append(detail)
        if cap:
            audit["capped_rows"].append(detail)
        if row.get("think_closed") is not True:
            audit["unclosed_rows"].append(detail)
        cells[(g, s, a, count)].append(record)
        cell_counts[(g, s, a, count)] += 1
    for g in GENS:
        for s in ("E", "N"):
            for a in ("U", "ET"):
                for d in (2, 3):
                    xs = cells[(g, s, a, d)]
                    assert len(xs) == (200 if s == "E" else 50) * REPS[model]
                    audit["cells"][f"{g}.{s}.{a}.{d}"] = {
                        "n_units": 100 if s == "E" else 50, "n_rows": len(xs),
                        "n_capped": sum(x["cap"] for x in xs),
                        "raw_class_counts": dict(Counter(x["cls"] for x in xs)),
                        "effective_class_counts": dict(Counter(x["effective"] for x in xs))}
    for k, x in per.items():
        other = per[(k[0], k[1], k[2], k[3], k[4], 5-k[5], k[6])]
        assert x["repeated"] == other["repeated"]
    audit.update(status="COMPLETE", n_capped=len(audit["capped_rows"]),
                 n_unclosed=len(audit["unclosed_rows"]), n_legacy_invalid=legacy_invalid,
                 retained_legacy_invalid=True)
    return per, audit, graded


def derive_model(model, per, boot):
    records = []
    worlds = {(g, s): sorted({k[2] for k in per if k[0] == g and k[1] == s})
              for g in GENS for s in ("E", "N")}
    for (g, s), ws in worlds.items():
        assert len(ws) == (100 if s == "E" else 50)
    reps = range(REPS[model])

    def add(s, a, count, quantity, values=None, kind="share", gen="ALL", point=None,
            n_rows=None, n_units=None):
        if n_units is None:
            n_units = (450 if s == "E+N" else 300 if s == "E" else 150) // (3 if gen != "ALL" else 1)
        if values is None:
            lo = hi = None
        else:
            point, lo, hi = boot.estimate(values, s, gen, kind)
        identifier = f"{model}.{gen}.{s}.{a}.{count}.{quantity}"
        records.append(dict(zip(FIELDS, [identifier, model, s, a, count, quantity,
                                        n_units, n_rows, point, lo, hi])))

    def row_values(s, a, d, fn):
        out = {}
        for g in GENS:
            out[(g, s)] = []
            for w in worlds[(g, s)]:
                twins = (1, 2) if s == "E" else (None,)
                out[(g, s)].append(mean([fn(per[(g, s, w, tw, a, d, rep)])
                                         for rep in reps for tw in twins]))
        return out

    failure = {}
    for a in ("U", "ET"):
        for d in (2, 3):
            fw = world_failure(per, a, d)
            values = {(g, "E"): [fw[g][w] for w in worlds[(g, "E")]] for g in GENS}
            failure[(a, d)] = values
            add("E", a, d, "world_failure_share", values, n_rows=600*REPS[model])
            add("E", a, d, "repeated_wrong_answer_share", row_values("E", a, d,
                lambda x: float(not x["cap"] and x["cls"] == x["repeated"])), n_rows=600*REPS[model])
        change = {k: [x-y for x, y in zip(failure[(a, 3)][k], failure[(a, 2)][k])]
                  for k in failure[(a, 2)]}
        add("E", a, "3-2", "world_failure_change_pp", change, kind="pp", n_rows=1200*REPS[model])
    interaction = {k: [et3-et2-u3+u2 for et3, et2, u3, u2 in
                      zip(failure[("ET", 3)][k], failure[("ET", 2)][k],
                          failure[("U", 3)][k], failure[("U", 2)][k])]
                   for k in failure[("U", 2)]}
    add("E", "ET-U", "3-2", "world_failure_interaction_pp", interaction,
        kind="pp", n_rows=2400*REPS[model])
    for a in ("U", "ET"):
        for d in (2, 3):
            ns = [x for k, x in per.items() if k[1] == "N" and k[4:6] == (a, d)]
            for cls in ("CONFLICT", "REPEATED", "OTHER_VALUE", "UNSURE", "BOTH", "OTHER", "NONE", "CAPPED"):
                vals = row_values("N", a, d, lambda x, c=cls: float(x["effective"] == c))
                add("N", a, d, f"share_{cls}", vals, n_rows=len(ns))
                add("N", a, d, f"count_{cls}", point=sum(x["effective"] == cls for x in ns), n_rows=len(ns))
            for cls in ("a", "b", "CONFLICT", "UNSURE", "BOTH", "OTHER", "NONE"):
                vals = row_values("N", a, d, lambda x, c=cls: float(x["cls"] == c))
                add("N", a, d, f"raw_share_{cls}", vals, n_rows=len(ns))
                add("N", a, d, f"raw_count_{cls}", point=sum(x["cls"] == cls for x in ns), n_rows=len(ns))
    for a in ("U", "ET"):
        logs = {}
        for s in ("E", "N"):
            for g in GENS:
                twins = (1, 2) if s == "E" else (None,)
                logs[(g, s)] = [mean([math.log(per[(g, s, w, tw, a, 3, rep)]["C"] /
                                                           per[(g, s, w, tw, a, 2, rep)]["C"])
                                                     for rep in reps for tw in twins])
                                  for w in worlds[(g, s)]]
        for s in ("E", "N", "E+N"):
            for gen in ("ALL",) + GENS:
                selected = [x for k, x in per.items() if k[4] == a and
                            (s == "E+N" or k[1] == s) and (gen == "ALL" or k[0] == gen)]
                add(s, a, "3/2", "completion_cost_ratio", logs, kind="ratio", gen=gen, n_rows=len(selected))
                for d in (2, 3):
                    xs = [x["tokens"] for k, x in per.items() if k[4:6] == (a, d) and
                          (s == "E+N" or k[1] == s) and (gen == "ALL" or k[0] == gen)]
                    add(s, a, d, "mean_completion_tokens", point=mean(xs), gen=gen, n_rows=len(xs))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    gate = regression_gate()
    if args.gate_only:
        return
    receipts = {m: verify_bundle(m) for m in MODELS}
    dump(HERE / "row_integrity.json", receipts)
    boot = Bootstrap()
    all_records, model_audits = [], {}
    for model in MODELS:
        if receipts[model]["status"] != "VERIFIED":
            model_audits[model] = receipts[model]
            continue
        per, audit, graded = grade_model(model)
        model_audits[model] = audit
        with (HERE / f"graded_{model}.jsonl").open("w") as f:
            for row in graded:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        if audit["status"] == "COMPLETE":
            all_records.extend(derive_model(model, per, boot))
        print(model, audit["status"], "rows", audit["n_rows"], "caps", audit.get("n_capped"), flush=True)
    with (HERE / "r4k_A.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(all_records)
    assert len({r["id"] for r in all_records}) == len(all_records)
    dump(HERE / "r4k_A.json", {
        "task": "S522 R4K known-answer third claim; independent implementation A",
        "status": "COMPLETE" if all(a["status"] == "COMPLETE" for a in model_audits.values()) else "PARTIAL",
        "regression_gate": gate, "integrity": receipts, "audits": model_audits,
        "analysis": {"bootstrap_draws": 10000, "seed": 3500, "generator_order": list(GENS),
                     "world_order": "lexicographic IDs within generator/stratum",
                     "bootstrap_rng": "Python random.Random.randrange; restart seed per E, N, E+N family",
                     "pooled_draw_order": "G1 E then N, G2 E then N, G3 E then N",
                     "percentile_indices_zero_based": [250, 9749],
                     "intervals": "percentile shares; basic for changes and log ratios; exponentiate log-ratio bounds",
                     "cost": "max(1,completion_tokens); twin-mean then replicate-mean log(C3/C2)",
                     "pooled_cost_weights": "450 equal E/N stratum-worlds; E:N=2:1, generators=1:1:1",
                     "arithmetic_token_mean": "raw completion tokens, row-weighted, including caps",
                     "grader": "HF1 clean_text; HF2 clean_hf2_text on gpt-oss; grade_r2; follows ignored",
                     "inclusion": "all rows retained, including unclosed and capped; cap overrides effective answer class",
                     "n_units": "unique stratum-specific worlds; replicates never count as new units",
                     "n_rows": "all source responses supporting this estimand, across relevant counts/arms",
                     "ET_mapping": "ET-3 stored arm maps to ET; count independently read from meta.s521.doc_count"},
        "estimands": all_records,
    })
    print("wrote", len(all_records), "estimands", flush=True)


if __name__ == "__main__":
    main()
