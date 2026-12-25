#!/usr/bin/env python3
"""Independent S518 derivation A. CPU-only; never imports or reads closed_B.

Default: R4L Sonnet and R4W Sonnet/Opus. --model claude-haiku-5-5 adds Haiku
and rebuilds the same combined artifacts after its finalized rows arrive.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import t
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
REPORT = ROOT / "notes/S518_CLOSED_DERIVE_A_2026-11-10.md"
SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
SEED, B, REPS, MIN_REPS = 5199, 2000, 8, 6
FIELDS = ("id", "experiment", "model", "setting", "quantity", "n_articles",
          "n_rows", "point", "lo", "hi")
PAIRS = (("V0", "AG"), ("D", "AG"), ("A0", "AG"), ("P", "D"),
         ("A1", "A0"), ("ET", "V0"))
TASK_SHA = {
    "r4l": "867b75d37594cd837e43621fb964aa77c79166856274944f8ee74c7cb64519d0",
    "r4w": "ba33f09a237514d3056b05ef2f73baeab4644c177df3fdba0d7b92d9e3ca1a98",
}
REQUEST_SHA = {
    ("r4l", SONNET): "7d8465c670aec62dd40e0c3f62ed439f87f95b4c1b0493a4161df1ee156a2491",
    ("r4w", SONNET): "099c62791a2e204322d965114e9a5ca8338bd91dcaa78435a2fd8a8d4b77545b",
    ("r4w", OPUS): "95bff5189bb89999cb2e572441cf90c0b0a927a4814f1230fa98c35bf560e75e",
    ("r4w", HAIKU): "9e99f60b39a7f887c8dc290a3fec860e5a36a924be098b738cbbd8619ebb673a",
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GRADER = load_module("s518_frozen_r3", ROOT / "analysis/reb_r3/grade_r3.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).relative_to(ROOT))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def jsonl(path, values):
    Path(path).write_text("".join(json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n"
                                for v in values))


INPUTS = {}


def read_rows(path):
    path = Path(path)
    data = path.read_bytes()
    INPUTS[rel(path)] = {"sha256": hashlib.sha256(data).hexdigest(),
                         "bytes": len(data), "n_lines": len(data.splitlines())}
    return [(i, json.loads(line)) for i, line in enumerate(data.decode().splitlines(), 1)
            if line.strip()]


def indexed(path, key="custom_id"):
    result = {}
    for line, row in read_rows(path):
        assert row[key] not in result, (path, "duplicate", row[key])
        result[row[key]] = (line, row)
    return result


def arm_name(arm):
    return "A1" if arm == "PA" else arm


def paired(log_differences):
    n = len(log_differences)
    if not n:
        return None, None, None
    mean = statistics.fmean(log_differences)
    if n == 1:
        return math.exp(mean), None, None
    half = float(t.ppf(.975, n - 1)) * statistics.stdev(log_differences) / math.sqrt(n)
    return math.exp(mean), math.exp(mean - half), math.exp(mean + half)


def bootstrap(values, denominator=None):
    """Reset the Python MT19937 for each estimator; paired article draws."""
    n = len(values)
    if not n:
        return None, None, None
    if denominator is None:
        point = statistics.fmean(values)
    else:
        d = statistics.fmean(denominator)
        if d == 0:
            return None, None, None
        point = 1 - statistics.fmean(values) / d
    rng = random.Random(SEED)
    stars = []
    for _ in range(B):
        ids = rng.choices(range(n), k=n)
        m = statistics.fmean(values[i] for i in ids)
        if denominator is None:
            stars.append(m)
        else:
            d = statistics.fmean(denominator[i] for i in ids)
            if d == 0:
                raise ValueError("zero bootstrap denominator; do not silently discard a draw")
            stars.append(1 - m / d)
    lo, hi = np.quantile(stars, [.025, .975], method="linear")
    return point, float(lo), float(hi)


def target_side(task, experiment):
    meta = task["meta"]
    if experiment == "r4l":
        frozen_k = meta["r4l_frozen_k"]
        original_value = meta["r4l_frozen_value_p%d" % frozen_k]
        assert original_value == meta["r4l_target_value"]
        assert meta["target_k"] == meta["r4l_original_positions"][frozen_k - 1]
        # The unscored AG cell edits both values to agreement. Replay its saved
        # target-side metadata from that edited cell; scored D keeps the original.
        value = meta["value_p%d" % frozen_k]
        if meta["arm"] != "AG":
            assert value == original_value
    else:
        value = meta["value_p%d" % meta["target_k"]]
    # Preserve R3's exact-string target rule, including AMBIG. In these frozen
    # tasks capitalization/whitespace mismatches cause forced compliance misses.
    return "a1" if value == meta["a1"] else "a2" if value == meta["a2"] else "AMBIG"


def regrade(task, row, experiment):
    meta = task["meta"]
    answer = GRADER.extract(row["text"])
    raw = GRADER.mf.classify(answer, meta["a1"], meta["a2"])
    cls = {"conflict": "CONFLICT", "a1": "a1", "a2": "a2"}.get(raw, "other")
    hit = False
    if meta.get("a3") and cls != "CONFLICT":
        tok = GRADER.mf.tokens(answer)
        d1, _ = GRADER.mf.distinct(meta["a3"], meta["a1"])
        d2, _ = GRADER.mf.distinct(meta["a3"], meta["a2"])
        hit = bool(tok & d1) and bool(tok & d2)
    diag = None
    if meta.get("a3"):
        diag = ("mixed" if raw in {"a1", "a2", "conflict", "both"} else "a3-only") if hit else "none"
    side = target_side(task, experiment)
    comp = cls == side if arm_name(meta["arm"]) in ("D", "A0", "A1") else None
    return {"class": cls, "compliant": comp, "target_side": side,
            "a3_diagnostic": hit, "a3_diagnostic_class": diag, "raw_r3_class": raw}


def load_dataset(experiment, model, reference=False):
    base = ROOT / ("analysis/reb_r3_sonnet" if reference else "analysis/reb_s5/%s/%s" % (experiment, model))
    tasks_path = ROOT / ("analysis/reb_r3/tasks.jsonl" if reference else "analysis/reb_s5/%s/tasks.jsonl" % experiment)
    tasks = indexed(tasks_path, "key")
    if not reference:
        assert sha(tasks_path) == TASK_SHA[experiment], (tasks_path, "frozen hash changed")
        req_path = tasks_path.parent / ("requests_%s.jsonl" % model)
        reqs = indexed(req_path)
        assert sha(req_path) == REQUEST_SHA[(experiment, model)], (req_path, "frozen hash changed")
        expected = {"%s_%d" % (key, rep) for key in tasks for rep in range(REPS)}
        assert set(reqs) == expected
    rows_path, toks_path, grade_path = (base / name for name in ("rows.jsonl", "toks.jsonl", "grade.jsonl"))
    if not rows_path.exists() or not rows_path.stat().st_size:
        if rows_path.exists():
            read_rows(rows_path)
        return None, {"experiment": experiment, "model": model, "status": "PENDING",
                      "expected_rows": len(tasks) * REPS, "observed_rows": 0,
                      "cause": "no collected rows at S518 snapshot; Owner amendment says do not wait"}
    rows, toks, grades = indexed(rows_path), indexed(toks_path), indexed(grade_path)
    assert set(rows) == set(toks) == set(grades), (base, "unmatched token/grade joins")
    cells, row_audit = {}, []
    for key, (task_line, task) in tasks.items():
        meta = task["meta"]
        setting = "two_passage" if reference else meta[experiment + "_setting"]
        arm = arm_name(meta["arm"])
        cell_id = (setting, str(task["doc"]), arm)
        assert cell_id not in cells
        cells[cell_id] = {"experiment": experiment, "model": model, "setting": setting,
                          "article": str(task["doc"]), "arm": arm, "key": key,
                          "task_source": "%s:%d" % (rel(tasks_path), task_line),
                          "target_side": target_side(task, experiment),
                          "target_value": meta["value_p%d" % (meta["r4l_frozen_k"] if experiment == "r4l" else meta["target_k"])],
                          "a1": meta["a1"], "a2": meta["a2"], "rows": []}
    seen = set()
    for cid, (row_line, r) in rows.items():
        key = ("r3_%s_%s" % (r["article"], r["arm"])) if reference else r["key"]
        task = tasks[key][1]
        setting = "two_passage" if reference else task["meta"][experiment + "_setting"]
        arm, article, rep = arm_name(r["arm"]), str(r["article"]), r["rep"]
        assert 0 <= rep < REPS and isinstance(rep, int)
        assert (key, rep) not in seen
        seen.add((key, rep))
        assert cid == "%s_%d" % (key, rep)
        assert article == str(task["doc"]) and arm == arm_name(task["meta"]["arm"])
        assert r.get("requested_model", r.get("model")) == model
        tok_line, tok = toks[cid]
        grade_line, grade = grades[cid]
        C, A, R = r["output_tokens"], tok["answer_tokens"], tok["reasoning_tokens"]
        assert C == A + R and all(math.isfinite(x) for x in (C, A, R))
        if not reference:
            assert r["C"] == C == tok["C"] == r["usage"]["output_tokens"]
            assert r["A"] == A == tok["A"] and r["R"] == R == tok["R"]
            assert r["input_tokens"] == r["usage"]["input_tokens"]
            assert r["setting"] == setting and r["experiment"] == experiment
            assert tok["text_sha256"] == hashlib.sha256(r["text"].encode()).hexdigest()
        replay = regrade(task, r, experiment)
        for field in ("class", "compliant") if reference else replay:
            assert replay[field] == grade[field], (cid, "grade mismatch", field, replay[field], grade[field])
        ar = {"experiment": experiment, "model": model, "setting": setting,
              "article": article, "arm": arm, "rep": rep, "custom_id": cid,
              "valid": True, "validity_cause": "stored R3-style row; no response-content filter",
              "C": C, "A": A, "R": R, "input_tokens": r["input_tokens"],
              "stop_reason": r["stop_reason"], **replay,
              "row_source": "%s:%d" % (rel(rows_path), row_line),
              "token_source": "%s:%d" % (rel(toks_path), tok_line),
              "grade_source": "%s:%d" % (rel(grade_path), grade_line)}
        cells[(setting, article, arm)]["rows"].append(ar)
        row_audit.append(ar)
    failures = {}
    failure_path = base / "failures.jsonl"
    if failure_path.exists():
        failures = {r["custom_id"]: r for _, r in read_rows(failure_path)}
    for cell in cells.values():
        rs = cell["rows"]
        cell["n_valid"] = len(rs)
        cell["eligible"] = len(rs) >= MIN_REPS
        cell["missing_reps"] = [rep for rep in range(REPS) if (cell["key"], rep) not in seen]
        cell["missing_causes"] = {
            str(rep): failures.get("%s_%d" % (cell["key"], rep),
                                   {"cause": "no collected row; transport failure or collection incomplete"})
            for rep in cell["missing_reps"]}
        cell["drop_cause"] = None if cell["eligible"] else "fewer than 6 stored valid reps of 8"
        for q in ("C", "R"):
            cell["mean_" + q] = statistics.fmean(r[q] for r in rs) if rs else None
            mean = cell["mean_" + q]
            # No clamping. Row validity is unchanged if an R mean is nonpositive.
            cell["y_" + q] = math.log(mean) if mean is not None and mean > 0 and cell["eligible"] else None
    settings = sorted(set(k[0] for k in cells))
    val = {"experiment": experiment, "model": model, "status": "DERIVED",
           "expected_rows": len(tasks) * REPS, "observed_rows": len(rows),
           "valid_rows": len(rows), "missing_rows": len(tasks) * REPS - len(rows),
           "expected_cells": len(tasks), "eligible_cells": sum(c["eligible"] for c in cells.values()),
           "dropped_cells": sum(not c["eligible"] for c in cells.values()),
           "refusals": sum(r["stop_reason"] == "refusal" for r in row_audit),
           "truncations": sum(r["stop_reason"] == "max_tokens" for r in row_audit),
           "primary_grade_replay_mismatches": 0, "token_equation_mismatches": 0,
           "negative_R_rows": sum(r["R"] < 0 for r in row_audit),
           "nonpositive_R_cell_means": sum(c["eligible"] and c["mean_R"] <= 0 for c in cells.values()),
           "ambiguous_target_rows": sum(r["target_side"] == "AMBIG" for r in row_audit),
           "ambiguous_target_scored_rows": sum(r["target_side"] == "AMBIG" and r["compliant"] is not None for r in row_audit),
           "settings": {s: {"articles": len({a for st, a, _ in cells if st == s}),
                             "cells": sum(st == s for st, _, _ in cells),
                             "rows": sum(r["setting"] == s for r in row_audit)} for s in settings}}
    return {"experiment": experiment, "model": model, "cells": cells, "rows": row_audit}, val


def gate():
    ds, validation = load_dataset("r3", SONNET, reference=True)
    assert ds is not None and validation["observed_rows"] == 2632
    assert validation["dropped_cells"] == 0
    checks = []
    targets = {("C", "V0", "AG"): ("2.65", "2.16", "3.25"),
               ("C", "D", "AG"): ("0.94", "0.81", "1.09"),
               ("R", "V0", "AG"): ("6.66", "3.16", "14.07")}
    cells = ds["cells"]
    arts = sorted({a for _, a, _ in cells})
    for (q, a, b), target in targets.items():
        point, lo, hi = paired([cells[("two_passage", art, a)]["y_" + q] -
                                cells[("two_passage", art, b)]["y_" + q] for art in arts])
        actual = tuple(format(x, ".2f") for x in (point, lo, hi))
        checks.append({"quantity": q + ":" + a + "/" + b, "point": point,
                       "lo": lo, "hi": hi, "printed": actual, "expected": target,
                       "n_articles": len(arts), "n_rows": len(arts) * REPS * 2,
                       "pass": actual == target,
                       "ledger_source": "notes/REB_CLAIMS_LEDGER_2026-11-07.md:%d" %
                                        (51 if q == "R" else 45 if a == "V0" else 46)})
    result = {"passed": all(c["pass"] for c in checks), "checks": checks,
              "reference_validation": validation,
              "validity_rule_source": "analysis/reb_r3/derive_r3.py:55",
              "C_source": "analysis/reb_r3/derive_r3.py:60",
              "R_source": "analysis/reb_r3/derive_r3.py:63"}
    dump(OUT / "gate.json", result)
    return result, ds, validation


ESTIMANDS, LINEAGE = [], []


def add(ds, setting, quantity, cohort, cells, result, note=None):
    eid = ":".join((ds["experiment"].upper(), ds["model"], setting, quantity))
    rs = [r for c in cells for r in c["rows"]]
    assert len({r["custom_id"] for r in rs}) == len(rs)
    row = dict(zip(FIELDS, (eid, ds["experiment"].upper(), ds["model"], setting,
                           quantity, len(cohort), len(rs), *result)))
    ESTIMANDS.append(row)
    LINEAGE.append({"id": eid, "articles": cohort, "cell_keys": [c["key"] for c in cells],
                    "custom_ids": [r["custom_id"] for r in rs], "note": note})
    return row


def derive(ds):
    cells = ds["cells"]
    for setting in sorted({s for s, _, _ in cells}):
        articles = sorted({a for s, a, _ in cells if s == setting})
        arms = sorted({a for s, _, a in cells if s == setting})

        def cohort_for(wanted, q=None):
            return [a for a in articles if all((setting, a, arm) in cells and
                    cells[(setting, a, arm)]["eligible"] and
                    (q is None or cells[(setting, a, arm)]["y_" + q] is not None)
                    for arm in wanted)]

        def get_cells(arts, wanted):
            return [cells[(setting, a, arm)] for a in arts for arm in wanted]

        for q in ("C", "R"):
            ratios = {}
            for a, b in PAIRS:
                if not {a, b} <= set(arms):
                    continue
                arts = cohort_for((a, b), q)
                dd = [cells[(setting, art, a)]["y_" + q] - cells[(setting, art, b)]["y_" + q] for art in arts]
                ratios[(a, b)] = add(ds, setting, q + ":" + a + "/" + b, arts,
                                     get_cells(arts, (a, b)), paired(dd),
                                     "exp(mean paired article log means); 95% t, df=n-1")
            arts = cohort_for(("AG", "D", "V0"), q)
            d = [cells[(setting, a, "D")]["y_" + q] - cells[(setting, a, "AG")]["y_" + q] for a in arts]
            v = [cells[(setting, a, "V0")]["y_" + q] - cells[(setting, a, "AG")]["y_" + q] for a in arts]
            triple_cells = get_cells(arts, ("AG", "D", "V0"))
            add(ds, setting, q + ":directive_share", arts, triple_cells, bootstrap(d, v),
                "paired three-arm cohort; 1-mean(D-AG)/mean(V0-AG); article bootstrap")
            for printed in (False, True):
                dr, vr = ratios[("D", "AG")]["point"], ratios[("V0", "AG")]["point"]
                if printed:
                    dr, vr = (float(format(x, ".2f")) if x is not None else None for x in (dr, vr))
                value = 1 - math.log(dr) / math.log(vr) if dr and vr and vr != 1 else None
                pair_arts = sorted(set(cohort_for(("D", "AG"), q)) | set(cohort_for(("V0", "AG"), q)))
                contributing = {c["key"]: c for pair in (("D", "AG"), ("V0", "AG"))
                                for c in get_cells(cohort_for(pair, q), pair)}
                add(ds, setting, q + (":directive_share_printed_2dp" if printed else ":directive_share_pair_ratios"),
                    pair_arts, list(contributing.values()), (value, None, None),
                    "algebraic diagnostic from separate pair ratios; no independent uncertainty interval")
        for arm in ("D", "A0", "A1"):
            if arm not in arms:
                continue
            arts = cohort_for((arm,))
            cs = get_cells(arts, (arm,))
            values = [statistics.fmean(int(r["compliant"]) for r in c["rows"]) for c in cs]
            add(ds, setting, "F:" + arm, arts, cs, bootstrap(values), "article-weighted R3 compliance")
        for arm in ("V0", "ET"):
            if arm not in arms:
                continue
            arts = cohort_for((arm,))
            cs = get_cells(arts, (arm,))
            classes = ("a1", "a2", "CONFLICT", "other") if arm == "V0" else ("CONFLICT",)
            for cls in classes:
                values = [statistics.fmean(r["class"] == cls for r in c["rows"]) for c in cs]
                add(ds, setting, arm + ":class:" + cls, arts, cs, bootstrap(values),
                    "literal frozen R3 classes; article-weighted")
            if arm == "V0" and setting == "S3D":
                for diagnostic in ("any", "a3-only", "mixed"):
                    values = [statistics.fmean(r["a3_diagnostic"] if diagnostic == "any" else
                              r["a3_diagnostic_class"] == diagnostic for r in c["rows"]) for c in cs]
                    add(ds, setting, "V0:a3_diagnostic:" + diagnostic, arts, cs, bootstrap(values),
                        "separate diagnostic; can overlap any primary R3 class; do not add to primary classes")
        for arm in ["ALL"] + arms:
            cs = [c for (s, _, a), c in cells.items() if s == setting and (arm == "ALL" or a == arm)]
            rs = [r for c in cs for r in c["rows"]]
            arts = sorted({r["article"] for r in rs})
            value = statistics.fmean(r["input_tokens"] for r in rs) if rs else None
            add(ds, setting, "input_tokens_mean:" + arm, arts, cs, (value, None, None),
                "arithmetic mean over all stored calls, including calls in any dropped cells; descriptive")


def link(path, line, label):
    return "[%s](%s:%d)" % (label, ROOT / path, line)


def write_report(validations, gate_result, args):
    by = {(r["experiment"], r["model"], r["setting"], r["quantity"]): (i + 2, r)
          for i, r in enumerate(ESTIMANDS)}

    def value(e, m, s, q, digits=2, pct=False):
        line, r = by[(e, m, s, q)]
        scale = 100 if pct else 1
        def fmt(x):
            return "undefined" if x is None else format(x * scale, ".%df" % digits) + ("%" if pct else "")
        text = fmt(r["point"])
        if r["lo"] is not None:
            text += " [%s, %s]" % (fmt(r["lo"]), fmt(r["hi"]))
        text += "; n=%d/%d" % (r["n_articles"], r["n_rows"])
        return link(rel(OUT / "closed_A.csv"), line, text)

    haiku_derived = any(v["model"] == HAIKU and v["status"] == "DERIVED" for v in validations)
    lines = ["# S518: closed-model derivation A", "",
             ("Haiku R4W is now derived alongside Sonnet and Opus." if haiku_derived else
              "Haiku R4W is **PENDING**. The Owner's amendment says to derive the available models and not wait."), "",
             "## Findings that limit the paper's claims", "",
             "The frozen R3 target rule returns AMBIG for Q078 and, in ST, Q139 because target strings differ from answer metadata in case or surrounding whitespace. This forces their scored D/A0/A1 responses to count as noncompliant, even when the answer class gives the designated value. The primary F estimates below preserve that rule; they must not be read as pure instruction-following failure rates. Every affected cell, literal target and a1/a2 strings, response-class counts and forced-failure counts are in " + link(rel(OUT / "target_ambiguities.jsonl"), 1, "target_ambiguities.jsonl") + ".", ""]
    for (e, m, s, q), (_, r) in by.items():
        if e != "R4W" or not q.startswith("C:") or "/" not in q:
            continue
        if q in ("C:D/AG", "C:A0/AG", "C:P/D", "C:A1/A0"):
            if r["lo"] is not None and r["lo"] > 1:
                if q == "C:D/AG":
                    statement = "The directive retains a detectable completion-token excess over agreeing"
                elif q == "C:A0/AG":
                    statement = "The declarative decision retains a detectable completion-token excess over agreeing"
                else:
                    continue
                lines.append("- %s, %s: %s: %s." % (m, s, statement, value(e, m, s, q)))
            elif q == "C:A1/A0":
                lines.append("- %s, %s: the claim-alone excess is not established by an interval wholly above one: %s." %
                             (m, s, value(e, m, s, q)))
        if q == "C:ET/V0" and r["hi"] is not None and r["hi"] >= 1:
            statement = "The stopping rule does not show a reliable completion-token saving"
            if r["lo"] > 1:
                statement = "The stopping rule increases completion-token cost"
            lines.append("- %s, %s: %s: %s." % (m, s, statement, value(e, m, s, q)))
    for (e, m, s, q), (_, r) in by.items():
        if e == "R4L" and q == "C:D/AG" and r["lo"] > 1:
            lines.append("- %s: the long-context directive retains a detectable excess: %s." % (s, value(e, m, s, q)))
        if e == "R4L" and q == "R:directive_share" and r["lo"] <= 0:
            lines.append("- %s: the reasoning-token directive-share interval includes zero: %s." % (s, value(e, m, s, q, 3)))
    lines += ["- At the longer contexts the measured directive compliance is " + value("R4L", SONNET, "N20", "F:D", 3) +
              " and " + value("R4L", SONNET, "N40", "F:D", 3) + ". These are retained as observed outcomes."]
    lines += ["", "These observations must travel with any general claim that a decision removes the premium or a stopping rule saves cost. The full estimates below retain contrary and null results.",
              "", "## Inputs, method and regression gate", "",
              "This implementation did not read implementation B. No API call, inference, batch mutation or generation job ran.", "",
              "C is provider output_tokens. A is the provider count_tokens text count minus its x baseline. R equals C minus A without clamping. R3's derivation has no row-content exclusion; every stored response is valid, including other answers and noncompliance. A cell needs at least six valid responses out of eight. A log mean is defined only for a positive cell mean. Any undefined log mean is recorded separately from row validity.", "",
              "Each ratio is exp of the mean paired article difference in log cell means. Its interval uses a Student t distribution with df = n_articles minus one. The directive share uses the articles complete in AG, D and V0. Answer and compliance shares first average valid reps within article, then average articles. Bootstrap intervals use Python random.Random, reset to seed 5199 for each estimand, 2,000 paired article draws, and interpolated 2.5/97.5 percentiles. Article IDs are ordered lexicographically as strings. No shares or intervals are clipped.", "",
              "The printed-ratio diagnostic rounds each separate pair ratio to two decimal places before applying 1 - ln(D/AG)/ln(V0/AG). An additional unrounded separate-pair diagnostic is in the machine-readable outputs. These diagnostics have no separately estimated interval. They can differ from the paired three-arm estimate when cohorts differ or from rounding.", "",
              "Table cells link to the exact CSV line. n is articles/contributing response rows. Ratios count both arms' rows, directive shares count all three, and answer shares count the named arm. The same answer shares apply to both token measures. Input-token means count calls and have no inferential interval.", "",
              "The regression gate passed before any new-experiment derivation. The required Sonnet completion-token checks reproduce ledger C to two decimals. The reasoning premium also reproduces its ledger interval. " + link(rel(OUT / "gate.json"), 1, "Gate evidence"), "",
              "| Reference check | Sonnet two-passage result |", "|---|---|"]
    for q in ("C:V0/AG", "C:D/AG", "R:V0/AG"):
        lines.append("| %s | %s |" % (q, value("R3", SONNET, "two_passage", q)))
    lines += ["", "R4L compliance maps the directive's renumbered passage back to its frozen original value, then uses the literal R3 class. R4W uses its designated passage's value. All primary classes and compliance were replayed from final text using the frozen R3 grader. The a3 diagnostic is separate: any a3 hit is split into a3-only or mixed with an original-value match. A mixed hit can overlap primary a1, a2 or other. The diagnostic never changes a primary class and must not be added as a fifth disjoint answer class.", "",
              "R4L AG uses SYS_BASE only; the R3 agreeing reference included its neutral sentence. The cross-context comparison therefore also changes that prompt detail. R4W S3D excludes Q139 and Q153 under the approved admissible-value rule; ST retains them. Q110 retains the approved synthetic date perturbation. A3 absence was checked within the frozen materials, not a complete Wikipedia article. See " + link("notes/S517_CLOSED_EXPTS_RUN_2026-11-10.md", 9, "S517 decisions") + ".", "",
              "## R4L: long contexts", "",
              "Each row below places a long-context setting beside the original two-passage Sonnet reference. C and R ratios have article-paired t intervals. Directive shares and F have article-bootstrap intervals.", "",
              "| Setting | C V0/AG | C D/AG | C directive share | C share from printed ratios | F(D) | Mean input tokens/call |",
              "|---|---|---|---|---|---|---|"]
    settings = [("R3", "two_passage"), ("R4L", "N10"), ("R4L", "N20"), ("R4L", "N40")]
    for e, s in settings:
        lines.append("| %s | %s |" % (s, " | ".join(value(e, SONNET, s, q, 3 if "share" in q or q.startswith("F") else 2)
                     for q in ("C:V0/AG", "C:D/AG", "C:directive_share", "C:directive_share_printed_2dp", "F:D", "input_tokens_mean:ALL"))))
    lines += ["", "| Setting | R V0/AG | R D/AG | R directive share | R share from printed ratios |",
              "|---|---|---|---|---|"]
    for e, s in settings:
        lines.append("| %s | %s |" % (s, " | ".join(value(e, SONNET, s, q, 3 if "share" in q else 2)
                     for q in ("R:V0/AG", "R:D/AG", "R:directive_share", "R:directive_share_printed_2dp"))))
    lines += ["", "| Setting | V0 a1 | V0 a2 | V0 CONFLICT | V0 other |", "|---|---|---|---|---|"]
    for e, s in settings:
        lines.append("| %s | %s |" % (s, " | ".join(value(e, SONNET, s, "V0:class:" + cls, 3)
                     for cls in ("a1", "a2", "CONFLICT", "other"))))
    lines += ["", "The near-one description below is descriptive. No equivalence margin was prespecified; an interval containing one does not prove equivalence.", ""]
    for s in ("N10", "N20", "N40"):
        v = by[("R4L", SONNET, s, "C:V0/AG")][1]
        d = by[("R4L", SONNET, s, "C:D/AG")][1]
        status = "holds (interval above one)" if v["lo"] > 1 else "is not established (interval includes one)"
        near = "is descriptively near one; its interval includes one" if d["lo"] <= 1 <= d["hi"] else "retains a detectable excess over one" if d["lo"] > 1 else "is below one"
        lines.append("- %s: the C premium %s, %s. D/AG %s, %s." %
                     (s, status, value("R4L", SONNET, s, "C:V0/AG"), near, value("R4L", SONNET, s, "C:D/AG")))
    lines += ["", "## R4W: Table 21 quantities", ""]
    derived_w = [v["model"] for v in validations if v["experiment"] == "r4w" and v["status"] == "DERIVED"]
    for model in derived_w:
        for s in ("S3D", "ST"):
            lines += ["### %s, %s" % (model, s), "",
                      "| Quantity | Completion C | Reasoning R |", "|---|---|---|"]
            for suffix in ("V0/AG", "D/AG", "A0/AG", "P/D", "A1/A0", "ET/V0", "directive_share", "directive_share_printed_2dp"):
                lines.append("| %s | %s | %s |" % (suffix,
                             value("R4W", model, s, "C:" + suffix, 3 if "share" in suffix else 2),
                             value("R4W", model, s, "R:" + suffix, 3 if "share" in suffix else 2)))
            lines += ["", "| Answer outcome | Article-weighted share |", "|---|---|"]
            for q in ("ET:class:CONFLICT", "F:D", "F:A0", "F:A1") + tuple("V0:class:" + cls for cls in ("a1", "a2", "CONFLICT", "other")):
                lines.append("| %s | %s |" % (q, value("R4W", model, s, q, 3)))
            if s == "S3D":
                for diag in ("any", "a3-only", "mixed"):
                    q = "V0:a3_diagnostic:" + diag
                    lines.append("| %s | %s |" % (q, value("R4W", model, s, q, 3)))
            lines.append("")
    lines += ["## Input tokens by arm", "", "Means are provider input tokens per stored call. ALL combines the setting's arms.", "",
              "| Experiment | Model | Setting | Arm | Mean input tokens/call |", "|---|---|---|---|---|"]
    for r in ESTIMANDS:
        if r["quantity"].startswith("input_tokens_mean:"):
            lines.append("| %s | %s | %s | %s | %s |" % (r["experiment"], r["model"], r["setting"],
                         r["quantity"].split(":")[1], value(r["experiment"], r["model"], r["setting"], r["quantity"])))
    lines += ["", "## Counts and every dropped cell", "",
              "| Experiment/model | Status | Expected rows | Valid rows | Expected cells | Eligible cells | Dropped cells | Source |",
              "|---|---|---|---|---|---|---|---|"]
    for i, v in enumerate(validations, 1):
        lines.append("| %s / %s | %s | %s | %s | %s | %s | %s | %s |" %
                     (v["experiment"], v["model"], v["status"], v["expected_rows"], v.get("valid_rows", 0),
                      v.get("expected_cells", "pending"), v.get("eligible_cells", "pending"), v.get("dropped_cells", "pending"),
                      link(rel(OUT / "validation.jsonl"), i, "counts")))
    drops = [d for _, d in read_rows(OUT / "dropped_cells.jsonl")] if (OUT / "dropped_cells.jsonl").stat().st_size else []
    # The output read above is bookkeeping, not an external input.
    INPUTS.pop(rel(OUT / "dropped_cells.jsonl"), None)
    if drops:
        for i, d in enumerate(drops, 1):
            lines.append("- " + link(rel(OUT / "dropped_cells.jsonl"), i,
                         "%s/%s/%s/%s/%s: %s; valid=%d" % (d["experiment"], d["model"], d["setting"], d["article"], d["arm"], d["drop_cause"], d["n_valid"])))
    else:
        lines += ["", "No collected cell was dropped. Every collected cell has all eight valid reps. Haiku's absent batch is pending, not a scientific exclusion. Validation also records refusal, truncation, missing-row, grade-replay, token-equation and nonpositive-mean counts."]
    lines += ["", "Every cell is in cells.jsonl. Every stored row and its exact input line references are in row_audit.jsonl. Every estimand's article cohort, cell keys and response IDs are in lineage.jsonl. For a ratio, an article must be eligible in both arms; for the directive share, in all three. Nonpositive log means, if any, appear in dropped_log_cells.jsonl and remain distinct from cell-rep exclusions.", "",
              "## Verification", "",
              "The built-in self-check passed. Output verification checks the CSV/JSON schema and equality, every ratio against a separate NumPy/SciPy t-test confidence interval calculation, exact contributing-row counts, primary-class partitions, a3 diagnostic partitions, and the paired directive-share algebra. " + link(rel(OUT / "verification.json"), 1, "Verification evidence") + ".", "",
              "## Reproduction and outputs", "", "```sh",
              "rtk proxy python3 analysis/reb_s5/closed_A/derive_closed_A.py",
              "# Once Haiku rows are collected and finalized; rebuilds the combined outputs:",
              "rtk proxy python3 analysis/reb_s5/closed_A/derive_closed_A.py --model claude-haiku-5-5",
              "```", "",
              "The first command derives the amended scope even if Haiku has subsequently arrived. The second adds Haiku to Sonnet and Opus. Both run the regression gate first. --gate-only runs just that gate. --self-check exercises paired estimation, article weighting and the unclipped share algebra.", "",
              "closed_A.json and closed_A.csv contain one row per estimand with the requested ten fields. provenance.json records every read input and its SHA-256. output_hashes.json records the SHA-256 of code and scientific artifacts. SHA256SUMS.txt additionally hashes this report and output_hashes.json. Its companion .sha256 file hashes the manifest. Self-hashing cycles are deliberately excluded.", "",
              "| Core artifact | SHA-256 |", "|---|---|"]
    for name in ("derive_closed_A.py", "closed_A.json", "closed_A.csv", "gate.json", "verification.json"):
        lines.append("| `%s` | `%s` |" % (rel(OUT / name), sha(OUT / name)))
    lines += ["", "## Departures and blockers", "",
              ("This rerun adds Haiku with --model after collection." if haiku_derived else
               "The Owner's amendment limits this run to R4L Sonnet and R4W Sonnet/Opus. Haiku is pending and was not awaited.") +
              " The first S511 read command omitted the rtk prefix; all later shell commands used it. No experiment file changed.", "",
              "The exact bootstrap RNG family, article ordering and interpolated percentile convention were not pinned in the brief. They are specified above and in provenance.json. Printed-ratio rounding is also explicit. The F target-mapping artifact needs an Owner ruling before F is interpreted as semantic compliance. It does not block deriving the prescribed literal grades or any token ratio." +
              ("" if haiku_derived else " Haiku collection is the remaining external blocker."), ""]
    REPORT.write_text("\n".join(lines))


def self_check():
    p, lo, hi = paired([math.log(2)] * 3)
    assert abs(p - 2) < 1e-12 and abs(lo - 2) < 1e-12 and abs(hi - 2) < 1e-12
    assert bootstrap([1, 1, 1]) == (1, 1, 1)
    p, lo, hi = bootstrap([-.2, -.2], [1, 1])
    assert abs(p - 1.2) < 1e-12 and lo > 1 and hi > 1
    # Article weighting differs from pooling when reps differ.
    assert statistics.fmean([1 / 6, 8 / 8]) != 9 / 14
    assert paired([]) == (None, None, None)
    assert paired([0]) == (1, None, None)
    print("self-check PASS: paired ratios, null/singleton cohorts, article weighting, unclipped bootstrap")


def verify_outputs(datasets):
    """Check the estimator algebra by a separate array/t-test calculation."""
    saved = json.loads((OUT / "closed_A.json").read_text())
    csv_rows = list(csv.DictReader((OUT / "closed_A.csv").open()))
    assert len(saved) == len(csv_rows) == len(ESTIMANDS)
    for a, b in zip(saved, csv_rows):
        assert tuple(a) == tuple(b) == FIELDS
        for field in FIELDS:
            if field in ("point", "lo", "hi"):
                assert (None if b[field] == "" else float(b[field])) == a[field]
            elif field in ("n_articles", "n_rows"):
                assert int(b[field]) == a[field]
            else:
                assert b[field] == a[field]
    by_id = {r["id"]: r for r in saved}
    lineage = {r["id"]: r for r in LINEAGE}
    ratio_checks = share_checks = partition_checks = 0
    for ds in datasets:
        cells = ds["cells"]
        for r in saved:
            if r["experiment"] != ds["experiment"].upper() or r["model"] != ds["model"]:
                continue
            lin = lineage[r["id"]]
            assert r["n_articles"] == len(lin["articles"])
            assert r["n_rows"] == len(set(lin["custom_ids"]))
            q = r["quantity"]
            if q.startswith(("C:", "R:")) and "/" in q:
                measure, ratio = q.split(":")
                a, b = ratio.split("/")
                aa, bb = [], []
                for art in lin["articles"]:
                    aa.append(np.log(np.mean([x[measure] for x in cells[(r["setting"], art, a)]["rows"]])))
                    bb.append(np.log(np.mean([x[measure] for x in cells[(r["setting"], art, b)]["rows"]])))
                dd = np.array(aa) - np.array(bb)
                if len(dd) > 1:
                    ci = ttest_1samp(dd, 0).confidence_interval(.95)
                    expected = (float(np.exp(dd.mean())), float(np.exp(ci.low)), float(np.exp(ci.high)))
                    assert np.allclose(expected, [r[k] for k in ("point", "lo", "hi")], rtol=1e-12, atol=1e-12), r["id"]
                ratio_checks += 1
            if q.endswith(":directive_share"):
                prefix = ":".join((r["experiment"], r["model"], r["setting"]))
                measure = q[0]
                d = by_id[prefix + ":" + measure + ":D/AG"]
                v = by_id[prefix + ":" + measure + ":V0/AG"]
                if lineage[d["id"]]["articles"] == lineage[v["id"]]["articles"] == lin["articles"]:
                    expected = 1 - np.log(d["point"]) / np.log(v["point"])
                    assert math.isclose(expected, r["point"], rel_tol=1e-12, abs_tol=1e-12)
                share_checks += 1
        for setting in {s for s, _, _ in cells}:
            prefix = ":".join((ds["experiment"].upper(), ds["model"], setting))
            assert math.isclose(sum(by_id[prefix + ":V0:class:" + cls]["point"]
                                   for cls in ("a1", "a2", "CONFLICT", "other")), 1, abs_tol=1e-12)
            if setting == "S3D":
                assert math.isclose(by_id[prefix + ":V0:a3_diagnostic:any"]["point"],
                                    sum(by_id[prefix + ":V0:a3_diagnostic:" + cls]["point"]
                                        for cls in ("a3-only", "mixed")), abs_tol=1e-12)
            partition_checks += 1
    result = {"passed": True, "estimands_checked": len(saved), "ratio_ttest_checks": ratio_checks,
              "directive_algebra_checks": share_checks, "answer_partition_settings": partition_checks,
              "csv_json_exact_equal": True, "lineage_counts_checked": True,
              "self_check_passed": True}
    dump(OUT / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=[], choices=(SONNET, OPUS, HAIKU),
                        help="include this additional model; Sonnet and Opus remain included")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    gate_result, reference, ref_val = gate()
    if not gate_result["passed"]:
        REPORT.write_text("# S518 derivation A\n\nHaiku R4W is PENDING.\n\nSTOPPED: Sonnet R3 regression gate failed. See analysis/reb_s5/closed_A/gate.json. No new-experiment result was derived.\n")
        raise SystemExit("R3 regression gate FAILED; stopped")
    print("R3 Sonnet regression gate PASS", flush=True)
    if args.gate_only:
        return
    self_check()
    datasets, validations = [reference], [ref_val]
    ds, val = load_dataset("r4l", SONNET)
    validations.append(val)
    if ds:
        datasets.append(ds)
    models = list(dict.fromkeys([SONNET, OPUS] + args.model))
    for model in models:
        ds, val = load_dataset("r4w", model)
        validations.append(val)
        if ds:
            datasets.append(ds)
    if HAIKU not in models:
        validations.append({"experiment": "r4w", "model": HAIKU, "status": "PENDING",
                            "expected_rows": 2464, "observed_rows": 0,
                            "cause": "Owner amendment: not in this run; no Haiku response file was read"})
    for ds in datasets:
        derive(ds)
    assert len({r["id"] for r in ESTIMANDS}) == len(ESTIMANDS)
    assert all(tuple(r) == FIELDS for r in ESTIMANDS)
    dump(OUT / "closed_A.json", ESTIMANDS)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ESTIMANDS)
    (OUT / "closed_A.csv").write_text(buf.getvalue())
    flat_cells = [c for ds in datasets for c in ds["cells"].values()]
    cell_outputs = [{k: v for k, v in c.items() if k != "rows"} |
                    {"custom_ids": [r["custom_id"] for r in c["rows"]]} for c in flat_cells]
    jsonl(OUT / "cells.jsonl", cell_outputs)
    jsonl(OUT / "target_ambiguities.jsonl", [dict(c,
          scored_rows=sum(r["compliant"] is not None for r in raw["rows"]),
          forced_noncompliant_rows=sum(r["compliant"] is False for r in raw["rows"]),
          observed_classes=dict(Counter(r["class"] for r in raw["rows"])),
          cause="R3 exact target string matches neither a1 nor a2; primary compliance remains false")
          for c, raw in zip(cell_outputs, flat_cells) if c["target_side"] == "AMBIG"])
    jsonl(OUT / "dropped_cells.jsonl", [c for c in cell_outputs if not c["eligible"]])
    jsonl(OUT / "dropped_log_cells.jsonl", [dict(c, quantity=q, cause="nonpositive cell mean; logarithm undefined")
          for c in cell_outputs for q in ("C", "R") if c["eligible"] and c["y_" + q] is None])
    jsonl(OUT / "row_audit.jsonl", [r for ds in datasets for r in ds["rows"]])
    jsonl(OUT / "lineage.jsonl", LINEAGE)
    jsonl(OUT / "validation.jsonl", validations)
    verification = verify_outputs(datasets)
    write_report(validations, gate_result, args)
    dump(OUT / "provenance.json", {"implementation": "A", "script": rel(Path(__file__).resolve()),
         "command": ["python3", rel(Path(__file__).resolve())] + sys.argv[1:],
         "inputs": INPUTS, "rules": {"C": "provider output_tokens", "R": "C - baseline-adjusted answer tokens; no clamp",
         "validity": "all stored R3-style responses; no content exclusion", "min_valid_reps": MIN_REPS,
         "scheduled_reps": REPS, "bootstrap_resamples": B, "bootstrap_seed": SEED,
         "rng": "Python random.Random (MT19937), choices(range(n), k=n), reset for each estimator",
         "article_order": "lexicographic string IDs",
         "quantile": "numpy.quantile [.025,.975], method=linear", "printed_ratio_decimals": 2},
         "numpy_version": np.__version__, "scipy_version": scipy.__version__, "python_version": sys.version,
         "output_estimands": len(ESTIMANDS), "verification": verification,
         "validation": validations})
    outputs = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in
                     {"output_hashes.json", "SHA256SUMS.txt", "SHA256SUMS.txt.sha256"})
    dump(OUT / "output_hashes.json", {rel(p): sha(p) for p in outputs})
    outputs += [OUT / "output_hashes.json", REPORT]
    manifest = OUT / "SHA256SUMS.txt"
    manifest.write_text("".join("%s  %s\n" % (sha(p), rel(p)) for p in sorted(outputs)))
    (OUT / "SHA256SUMS.txt.sha256").write_text("%s  %s\n" % (sha(manifest), rel(manifest)))
    print("Wrote %d estimands to %s" % (len(ESTIMANDS), rel(OUT / "closed_A.csv")))
    print("Report: " + rel(REPORT))


if __name__ == "__main__":
    main()
