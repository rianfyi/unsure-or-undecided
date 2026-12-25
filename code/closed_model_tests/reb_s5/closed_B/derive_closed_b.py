#!/usr/bin/env python3
"""S518B: independent, offline article-level R4L/R4W derivation.

No imports from any existing derivation or implementation A. R3 rows are an
executable regression gate. Saved frozen-R3 grades are inputs, not redefined.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
REPORT = ROOT / "notes/S518_CLOSED_DERIVE_B_2026-11-10.md"
SEED, BOOT, REPS, MIN_REPS = 5199, 2000, 8, 6
MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5")
FIELDS = ("id", "experiment", "model", "setting", "quantity", "n_articles",
          "n_rows", "point", "lo", "hi")
PAIRS = ("V0/AG", "D/AG", "A0/AG", "P/D", "A1/A0", "ET/V0")


def rel(path):
    return str(path.relative_to(ROOT))


def sha(path):
    if "notes/" in str(path) and not __import__("os").path.exists(str(path)): return None  # internal note, not in the public release
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_lines(path):
    return [(i, json.loads(s)) for i, s in enumerate(path.read_text().splitlines(), 1)
            if s.strip()]


def unique(path, key):
    out = {}
    for line, row in read_lines(path):
        k = row[key]
        if k in out:
            raise ValueError(f"duplicate {key}={k!r} in {rel(path)}:{line}")
        out[k] = (line, row)
    return out


def arm_name(arm):
    return "A1" if arm == "PA" else arm


def article_order(article):
    # R3 has integer article identifiers. Preserve numeric order for its gate.
    return (0, int(article)) if str(article).isdigit() else (1, str(article))


_RESAMPLES = {}


def resamples(n):
    if n not in _RESAMPLES:
        rng = random.Random(SEED)
        _RESAMPLES[n] = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOT)]
    return _RESAMPLES[n]


def boot_interval(n, func):
    values = sorted(func(indices) for indices in resamples(n))
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite bootstrap statistic; no resamples discarded")
    # Explicit order-statistic convention, consistent with the R3 share code.
    return values[50], values[1949]


def paired_ratio(differences):
    n = len(differences)
    if n < 2:
        raise ValueError("a paired t interval requires at least two articles")
    center = mean(differences)
    half = float(t.ppf(0.975, n - 1)) * stdev(differences) / math.sqrt(n)
    return math.exp(center), math.exp(center - half), math.exp(center + half)


class Dataset:
    def __init__(self, experiment, model, folder, tasks_path):
        self.experiment, self.model = experiment, model
        self.folder, self.tasks_path = folder, tasks_path
        self.inputs = [tasks_path] + [folder / n for n in
                                     ("rows.jsonl", "toks.jsonl", "grade.jsonl")]
        tasks = unique(tasks_path, "key")
        rows = unique(folder / "rows.jsonl", "custom_id")
        tokens = unique(folder / "toks.jsonl", "custom_id")
        grades = unique(folder / "grade.jsonl", "custom_id")
        self.cells, self.row_issues, self.audit, self.target_issues = {}, [], [], []
        self.metric_drops = []
        self.n_rows, self.n_expected = len(rows), len(tasks) * REPS
        expected_ids = set()
        for key, (task_line, task) in tasks.items():
            meta = task["meta"]
            arm = arm_name(meta["arm"])
            setting = ("two_passage" if experiment == "R3" else
                       meta["r4l_setting"] if experiment == "R4L" else meta["r4w_setting"])
            article = str(task["doc"])
            cell_key = (setting, article, arm)
            if cell_key in self.cells:
                raise ValueError(f"duplicate task cell {cell_key}")
            if experiment == "R4L":
                k = meta["r4l_frozen_k"]
                target_value = meta["r4l_target_value"]
                if arm == "D":
                    assert meta["r4l_original_positions"][k - 1] == meta["target_k"]
                    assert target_value == meta[f"value_p{k}"]
            else:
                k = meta["target_k"]
                target_value = meta[f"value_p{k}"]
            target_side = ("a1" if target_value == meta["a1"] else
                           "a2" if target_value == meta["a2"] else "AMBIG")
            normalized_side = ("a1" if target_value.strip().casefold() == meta["a1"].strip().casefold() else
                               "a2" if target_value.strip().casefold() == meta["a2"].strip().casefold() else "AMBIG")
            if arm in ("D", "A0", "A1") and target_side == "AMBIG":
                self.target_issues.append({"experiment": experiment, "model": model,
                    "setting": setting, "article": article, "arm": arm,
                    "target_value": target_value, "a1": meta["a1"], "a2": meta["a2"],
                    "frozen_target_side": target_side, "normalized_target_side": normalized_side,
                    "task_source": f"{rel(tasks_path)}:{task_line}"})
            valid, source_rows, issues = [], [], []
            for rep in range(REPS):
                cid = f"{key}_{rep}"
                expected_ids.add(cid)
                reasons = []
                for name, index in (("provider row", rows), ("token row", tokens),
                                    ("frozen grade", grades)):
                    if cid not in index:
                        reasons.append(f"missing {name}")
                if reasons:
                    issue = {"custom_id": cid, "causes": reasons,
                             "experiment": experiment, "model": model,
                             "setting": setting, "article": article, "arm": arm}
                    self.row_issues.append(issue)
                    issues.append(issue)
                    continue
                row_line, row = rows[cid]
                tok_line, tok = tokens[cid]
                grade_line, grade = grades[cid]
                assert str(row["article"]) == article and arm_name(row["arm"]) == arm
                assert row["rep"] == rep
                assert row.get("model", model) == model
                assert grade["rep"] == rep and str(grade["article"]) == article
                assert arm_name(grade["arm"]) == arm
                assert grade["class"] in ("a1", "a2", "CONFLICT", "other")
                c, a, r = row["output_tokens"], tok["answer_tokens"], tok["reasoning_tokens"]
                assert all(isinstance(x, (int, float)) and math.isfinite(x) for x in (c, a, r))
                assert c == a + r, (cid, c, a, r)
                assert row["input_tokens"] >= 0
                if "usage" in row:
                    assert c == row["usage"]["output_tokens"]
                    assert row["input_tokens"] == row["usage"]["input_tokens"]
                for field, value in (("C", c), ("A", a), ("R", r)):
                    if field in row:
                        assert row[field] == value
                    if field in tok:
                        assert tok[field] == value
                if arm in ("D", "A0", "A1"):
                    # F is value compliance, never an instruction-wording score.
                    assert grade["compliant"] == (grade["class"] == target_side), cid
                    if "target_side" in grade:
                        assert grade["target_side"] == target_side
                grade_with_diagnostic = dict(grade)
                grade_with_diagnostic["normalized_target_compliant"] = grade["class"] == normalized_side
                valid.append({"id": cid, "C": c, "R": r,
                              "input": row["input_tokens"], "grade": grade_with_diagnostic,
                              "stop": row["stop_reason"]})
                source_rows.append({"custom_id": cid, "rows_line": row_line,
                                    "toks_line": tok_line, "grade_line": grade_line})
            cell = {"rows": valid, "complete": len(valid) >= MIN_REPS}
            for measure in ("C", "R"):
                m = mean(v[measure] for v in valid) if valid else None
                cell[measure] = math.log(m) if cell["complete"] and m > 0 else None
            self.cells[cell_key] = cell
            if arm in ("D", "A0", "A1") and target_side == "AMBIG":
                self.target_issues[-1]["n_valid_rows"] = len(valid)
                self.target_issues[-1]["changed_false_to_true"] = [v["id"] for v in valid
                    if not v["grade"]["compliant"] and v["grade"]["normalized_target_compliant"]]
            self.audit.append({"experiment": experiment, "model": model,
                "setting": setting, "article": article, "arm": arm,
                "n_valid": len(valid), "n_expected": REPS,
                "included": cell["complete"],
                "drop_cause": None if cell["complete"] else
                    f"only {len(valid)} valid reps; minimum {MIN_REPS}; " +
                    "; ".join(sorted({c for x in issues for c in x["causes"]})),
                "mean_C": mean(v["C"] for v in valid) if valid else None,
                "mean_R": mean(v["R"] for v in valid) if valid else None,
                "y_C": cell["C"], "y_R": cell["R"],
                "target_value": target_value, "target_side": target_side,
                "target_passage": meta["target_k"],
                "original_target_passage": k,
                "task_source": f"{rel(tasks_path)}:{task_line}",
                "row_sources": {name: rel(folder / f"{name}.jsonl")
                                for name in ("rows", "toks", "grade")},
                "source_lines": source_rows})
        for label, index in (("rows", rows), ("toks", tokens), ("grade", grades)):
            assert not set(index) - expected_ids, (folder, label, "unexpected custom IDs")
        self.valid_rows = [v for cell in self.cells.values() for v in cell["rows"]]

    def articles(self, setting, arms, measure=None):
        universe = sorted({a for s, a, _ in self.cells if s == setting}, key=article_order)
        kept = []
        for article in universe:
            causes = []
            for arm in arms:
                cell = self.cells.get((setting, article, arm))
                if cell is None or not cell["complete"]:
                    causes.append(f"{arm}: fewer than {MIN_REPS} valid reps")
                elif measure and cell[measure] is None:
                    causes.append(f"{arm}: nonpositive mean {measure}; log undefined, no clamping")
            if causes:
                self.metric_drops.append({"experiment": self.experiment, "model": self.model,
                    "setting": setting, "article": article, "arms": list(arms),
                    "measure": measure, "causes": causes})
            else:
                kept.append(article)
        return kept


class Estimands:
    def __init__(self):
        self.rows, self.cohorts = [], {}

    def add(self, data, setting, quantity, articles, arms, values):
        point, lo, hi = values
        rid = f"{data.experiment}|{data.model}|{setting}|{quantity}"
        assert rid not in self.cohorts, rid
        record = dict(zip(FIELDS, (rid, data.experiment, data.model, setting,
            quantity, len(articles), sum(len(data.cells[(setting, a, arm)]["rows"])
            for a in articles for arm in arms), point, lo, hi)))
        assert all(x is None or math.isfinite(x) for x in (point, lo, hi))
        self.rows.append(record)
        self.cohorts[rid] = {"articles": articles, "arms": list(arms)}
        return record

    def ratios(self, data, setting, pairs):
        for measure in ("C", "R"):
            for pair in pairs:
                arms = pair.split("/")
                arts = data.articles(setting, arms, measure)
                diffs = [data.cells[(setting, a, arms[0])][measure] -
                         data.cells[(setting, a, arms[1])][measure] for a in arts]
                self.add(data, setting, f"{measure}:{pair}", arts, arms, paired_ratio(diffs))
            arts = data.articles(setting, ("AG", "V0", "D"), measure)
            numer = [data.cells[(setting, a, "D")][measure] -
                     data.cells[(setting, a, "AG")][measure] for a in arts]
            denom = [data.cells[(setting, a, "V0")][measure] -
                     data.cells[(setting, a, "AG")][measure] for a in arts]

            def share(indices):
                # Ratio of mean paired log differences, not mean article ratios.
                return 1 - mean(numer[i] for i in indices) / mean(denom[i] for i in indices)

            point = share(range(len(arts)))
            self.add(data, setting, f"{measure}:directive_share", arts,
                     ("AG", "V0", "D"), (point, *boot_interval(len(arts), share)))
            by_q = {r["quantity"]: r for r in self.rows if r["experiment"] == data.experiment
                    and r["model"] == data.model and r["setting"] == setting}
            d = by_q[f"{measure}:D/AG"]["point"]
            v = by_q[f"{measure}:V0/AG"]["point"]
            pair_arts = sorted(set(self.cohorts[by_q[f"{measure}:D/AG"]["id"]]["articles"]) |
                               set(self.cohorts[by_q[f"{measure}:V0/AG"]["id"]]["articles"]),
                               key=article_order)
            self.add(data, setting, f"{measure}:directive_share_ratio_form", pair_arts,
                     ("AG", "V0", "D"), (1 - math.log(d) / math.log(v), None, None))
            self.add(data, setting, f"{measure}:directive_share_printed_2dp", pair_arts,
                     ("AG", "V0", "D"),
                     (1 - math.log(round(d, 2)) / math.log(round(v, 2)), None, None))

    def answer_share(self, data, setting, arm, name, predicate):
        arts = data.articles(setting, (arm,))
        per_article = [mean(float(predicate(r["grade"]))
                            for r in data.cells[(setting, a, arm)]["rows"]) for a in arts]
        self.add(data, setting, name, arts, (arm,),
                 (mean(per_article), *boot_interval(len(arts),
                    lambda idx: mean(per_article[i] for i in idx))))

    def derive(self, data):
        for setting in sorted({s for s, _, _ in data.cells}):
            self.ratios(data, setting, PAIRS[:2] if data.experiment == "R4L" else PAIRS)
            for arm in (("D",) if data.experiment == "R4L" else ("D", "A0", "A1")):
                self.answer_share(data, setting, arm, f"F:{arm}", lambda g: g["compliant"])
                if data.experiment == "R4W":
                    self.answer_share(data, setting, arm, f"F_normalized_target:{arm}",
                                      lambda g: g["normalized_target_compliant"])
            for cls in ("a1", "a2", "CONFLICT", "other"):
                self.answer_share(data, setting, "V0", f"V0:{cls}",
                                  lambda g, cls=cls: g["class"] == cls)
            if setting == "S3D":
                for diagnostic in ("any", "a3-only", "mixed"):
                    self.answer_share(data, setting, "V0", f"V0:a3_diagnostic:{diagnostic}",
                        lambda g, d=diagnostic: bool(g.get("a3_diagnostic")) if d == "any"
                        else g.get("a3_diagnostic_class") == d)
            if data.experiment != "R4L":
                self.answer_share(data, setting, "ET", "ET:CONFLICT",
                                  lambda g: g["class"] == "CONFLICT")
            arms = sorted({arm for s, _, arm in data.cells if s == setting})
            for selected in [arms] + [[arm] for arm in arms]:
                arts = data.articles(setting, selected)
                rows = [v for a in arts for arm in selected
                        for v in data.cells[(setting, a, arm)]["rows"]]
                q = "input_tokens:all" if len(selected) > 1 else f"input_tokens:{selected[0]}"
                self.add(data, setting, q, arts, selected,
                         (mean(r["input"] for r in rows), None, None))


def regression_gate():
    data = Dataset("R3", "claude-sonnet-5-5", ROOT / "analysis/reb_r3_sonnet",
                   ROOT / "analysis/reb_r3_sonnet/tasks.jsonl")
    observed = {}
    expected = {"V0/AG": ("2.65", "2.16", "3.25"),
                "D/AG": ("0.94", "0.81", "1.09")}
    for pair in expected:
        arms = pair.split("/")
        arts = data.articles("two_passage", arms, "C")
        values = paired_ratio([data.cells[("two_passage", a, arms[0])]["C"] -
                               data.cells[("two_passage", a, arms[1])]["C"] for a in arts])
        observed[pair] = {"point": values[0], "lo": values[1], "hi": values[2],
            "n_articles": len(arts), "n_rows": sum(len(data.cells[("two_passage", a, arm)]["rows"])
            for a in arts for arm in arms), "rounded": [f"{v:.2f}" for v in values],
            "ledger_expected": list(expected[pair])}
    passed = all(v["rounded"] == v["ledger_expected"] for v in observed.values())
    gate = {"passed": passed, "observed": observed,
            "source": "notes/REB_CLAIMS_LEDGER_2026-11-07.md:45-46",
            "n_rows": data.n_rows, "n_expected": data.n_expected}
    dump(OUT / "regression_gate.json", gate)
    if not passed:
        REPORT.write_text("# S518B closed derivation\n\nHaiku is PENDING under the Owner amendment.\n\n"
                          "STOPPED: the R3 Sonnet regression gate failed. See "
                          "`analysis/reb_s5/closed_B/regression_gate.json`. No R4 estimands derived.\n")
        raise SystemExit("R3 regression gate FAILED; stopped")
    return data, gate


def write_report(est, datasets, gate, pending, artifacts):
    locations = {r["id"]: i for i, r in enumerate(est.rows, 2)}
    lookup = {(r["experiment"], r["model"], r["setting"], r["quantity"]): r for r in est.rows}

    def get(exp, model, setting, q):
        return lookup[(exp, model, setting, q)]

    def cite(r):
        n = locations[r["id"]]
        return f"[csv:{n}]({OUT / 'closed_B.csv'}:{n})"

    def fmt(r):
        p = f"{r['point']:.4f}"
        return p if r["lo"] is None else f"{p} [{r['lo']:.4f}, {r['hi']:.4f}]"

    text = ["# S518B: R4L and R4W closed-model derivation", "",
            ("Haiku is PENDING under the Owner amendment. No Haiku result is inferred."
             if "claude-haiku-5-5" in pending else "Haiku rows are present and derived."), "",
            "## Results that limit the paper's claims", ""]
    text += ["R4W compliance has frozen-metadata artifacts. For Q078 the designated passage "
             "stores `three`, while a1 is `Three`. R3's exact target-side lookup returns AMBIG, "
             "so the frozen F score marks even an a1 answer noncompliant. Q139 in ST also "
             "returns AMBIG because its a2 metadata has a trailing space that the passage "
             "value lacks. These calls remain included. `F_normalized_target` is a separate "
             "diagnostic that strips whitespace and ignores case only when mapping the "
             "target value to a1 or a2; primary `F` remains the frozen R3 score. "
             "Sources: `audit.json`, `target_ambiguities`, with frozen-task line citations; "
             "`cell_audit.jsonl` gives every saved-grade line.", ""]
    # Put contrary evidence before methodological detail and full tables.
    for data in datasets:
        if data.experiment == "R3":
            continue
        for setting in sorted({s for s, _, _ in data.cells}):
            model = data.model.replace("claude-", "").replace("-5-5", " 5.5").title()
            d = get(data.experiment, data.model, setting, "C:D/AG")
            v = get(data.experiment, data.model, setting, "C:V0/AG")
            if d["lo"] > 1:
                text += [f"{data.experiment} {model} {setting}: the directive retains a completion-token premium: "
                         f"D/AG = {fmt(d)}. {cite(d)}", ""]
            elif d["hi"] < 1:
                text += [f"{data.experiment} {model} {setting}: directive cost is below agreeing cost: "
                         f"D/AG = {fmt(d)}. {cite(d)}", ""]
            if v["lo"] <= 1:
                text += [f"{data.experiment} {model} {setting}: the unresolved completion-token premium "
                         f"does not clear one: V0/AG = {fmt(v)}. {cite(v)}", ""]
            if data.experiment == "R4W":
                a0 = get(data.experiment, data.model, setting, "C:A0/AG")
                if a0["lo"] > 1:
                    text += [f"{data.experiment} {model} {setting}: the declarative decision also "
                             f"retains a completion-token premium: A0/AG = {fmt(a0)}. {cite(a0)}", ""]
                et = get(data.experiment, data.model, setting, "C:ET/V0")
                if et["lo"] > 1:
                    text += [f"{data.experiment} {model} {setting}: the stopping rule increases "
                             f"completion cost: ET/V0 = {fmt(et)}. {cite(et)}", ""]
                elif et["lo"] <= 1 <= et["hi"]:
                    text += [f"{data.experiment} {model} {setting}: the stopping-rule cost interval "
                             f"includes one: ET/V0 = {fmt(et)}. {cite(et)}", ""]
            for arm in (("D",) if data.experiment == "R4L" else ("D", "A0", "A1")):
                    f = get(data.experiment, data.model, setting, f"F:{arm}")
                    if f["point"] < .95:
                        text += [f"{data.experiment} {model} {setting}: frozen {arm} compliance has a point estimate below 95%: "
                                 f"{fmt(f)}. {cite(f)}", ""]
            rd = get(data.experiment, data.model, setting, "R:D/AG")
            if rd["lo"] > 1:
                text += [f"{data.experiment} {model} {setting}: the reasoning-token directive premium "
                         f"also remains: R D/AG = {fmt(rd)}. {cite(rd)}", ""]
            rshare = get(data.experiment, data.model, setting, "R:directive_share")
            if rshare["lo"] <= 0:
                text += [f"{data.experiment} {model} {setting}: the reasoning-token removal-share "
                         f"interval includes zero: {fmt(rshare)}. {cite(rshare)}", ""]
    text += ["## Other primary outcomes", ""]
    for data in datasets:
        if data.experiment != "R4W":
            continue
        for setting in ("S3D", "ST"):
            model = data.model.replace("claude-", "").replace("-5-5", " 5.5").title()
            d = get(data.experiment, data.model, setting, "C:D/AG")
            if d["lo"] <= 1 <= d["hi"]:
                text += [f"R4W {model} {setting}: D/AG is compatible with one: "
                         f"{fmt(d)}. {cite(d)} This interval is not an equivalence test.", ""]
            et = get(data.experiment, data.model, setting, "C:ET/V0")
            if et["hi"] < 1:
                text += [f"R4W {model} {setting}: the stopping rule reduces completion cost: "
                         f"ET/V0 = {fmt(et)}. {cite(et)}", ""]
    text += ["R4W uses the held-out article cohort. It does not establish a within-article increase "
             "over original Study 3. R4L reuses the original article cohort. "
             "AG here omits the neutral V0 sentence, as approved "
             "in S517; R3's AG contained it. A cost difference cannot be attributed solely to context "
             "length or the number of distinct values.", "",
             "## Regression gate", "",
             "The gate passed before R4 derivation. R3 Sonnet reproduces ledger C at two decimals. "
             "The gate artifact is `analysis/reb_s5/closed_B/regression_gate.json`.", ""]
    for pair in ("V0/AG", "D/AG"):
        r = get("R3", "claude-sonnet-5-5", "two_passage", "C:" + pair)
        text += [f"{pair}: {fmt(r)}. {cite(r)} It uses {r['n_articles']} articles and "
                 f"{r['n_rows']} rows. {cite(r)}", ""]
    text += ["## Definitions and reproducibility", "",
        "C is provider output tokens. R is C minus the API-counted answer-token measure, "
        "without clamping. It is not the provider's `thinking_tokens` field. R3's derivation "
        "has no refusal, truncation, noncompliance or answer-class exclusion. All structurally "
        "present rows with a matching token record and frozen grade are retained; malformed "
        "identities or inconsistent token equations stop this implementation. Missing records "
        "are audited. A cell needs at least six of the eight scheduled reps.", "",
        "For each complete cell, y is ln(mean tokens over valid reps). Every A/B ratio is "
        "exp(mean paired article differences), with a 95% t interval and df = n minus one. "
        "Directive share is 1 minus mean(y_D minus y_AG) divided by mean(y_V0 minus y_AG), "
        "on the common three-arm cohort. Answer and compliance shares first average valid "
        "reps within an article, then average articles equally. F uses the frozen R3 answer "
        "class and the designated passage's value. R4L uses its remapped original passage.", "",
        "Share intervals resample articles 2,000 times using Python `random.Random(5199)`. "
        "Article IDs are sorted numerically for R3/R4L and lexically for R4W. Each statistic "
        "uses the same resample indices for its article count. Interval endpoints are sorted "
        "resamples at zero-based indices 50 and 1949. No bootstrap resample is discarded. "
        "Shares and intervals are not clipped to [0,1]. Input tokens are arithmetic means "
        "per valid call; their interval fields are null.", "",
        "`directive_share_ratio_form` evaluates 1 - ln(D/AG)/ln(V0/AG) using full-precision "
        "separately paired ratios. `directive_share_printed_2dp` uses their two-decimal printed "
        "ratios. These descriptive forms have null interval fields. The bootstrap interval "
        "belongs to the paired three-arm share. They coincide before rounding when the "
        "ratio cohorts coincide. `n_rows` counts contributing valid source calls once per arm; "
        "the exact article and arm lists are stored in `closed_B.json` under `cohorts`.", "",
        "The primary V0 classes remain a1, a2, CONFLICT and other. The a3 diagnostic overlaps "
        "those classes and is not a fifth mutually exclusive primary class. Its a3-only and "
        "mixed components are reported separately. No raw answer is reclassified.", "",
        "## R4L and the two-passage Sonnet reference", "",
        "Each cell below shows estimate [95% interval], n articles, n source rows and its CSV line. "
        "R3 is the ledger-C reference; its share intervals use this brief's seed rather than "
        "R3's historical share-bootstrap seed.", "",
        "| Quantity | R3 two passages | N10 | N20 | N40 |",
        "|---|---|---|---|---|"]
    r4l_q = ["C:V0/AG", "C:D/AG", "C:directive_share", "C:directive_share_ratio_form",
             "C:directive_share_printed_2dp", "R:V0/AG", "R:D/AG", "R:directive_share",
             "R:directive_share_ratio_form", "R:directive_share_printed_2dp", "F:D",
             "V0:a1", "V0:a2", "V0:CONFLICT", "V0:other", "input_tokens:all",
             "input_tokens:AG", "input_tokens:V0", "input_tokens:D"]
    for q in r4l_q:
        cells = []
        for exp, setting in [("R3", "two_passage"), ("R4L", "N10"), ("R4L", "N20"), ("R4L", "N40")]:
            r = get(exp, "claude-sonnet-5-5", setting, q)
            cells.append(f"{fmt(r)}; {r['n_articles']}, {r['n_rows']}; {cite(r)}")
        text.append("| " + q + " | " + " | ".join(cells) + " |")
    text += ["", "The all-arm R3 input mean includes all seven arms. The R4L all-arm input mean "
             "includes AG, V0 and D. Per-arm means provide the matched comparison.", ""]
    for setting in ("N10", "N20", "N40"):
        v = get("R4L", "claude-sonnet-5-5", setting, "C:V0/AG")
        d = get("R4L", "claude-sonnet-5-5", setting, "C:D/AG")
        verdict = "yes, its interval is above one" if v["lo"] > 1 else "no, its interval includes or crosses one"
        near = ("its interval includes one" if d["lo"] <= 1 <= d["hi"] else
                "its interval is wholly above one" if d["lo"] > 1 else "its interval is wholly below one")
        text += [f"{setting}: premium holds: {verdict}. {cite(v)} D/AG = {fmt(d)}; "
                 f"{near}. {cite(d)} Near-one is descriptive; no equivalence margin was prespecified.", ""]
    text += ["## R4W Table 21 quantities", ""]
    for data in datasets:
        if data.experiment != "R4W":
            continue
        for setting in ("S3D", "ST"):
            text += [f"### {data.model}, {setting}", "",
                "| Quantity | Estimate [95% interval] | Articles | Rows | Source |",
                "|---|---:|---:|---:|---|"]
            for r in est.rows:
                if (r["experiment"], r["model"], r["setting"]) != ("R4W", data.model, setting):
                    continue
                text.append(f"| {r['quantity']} | {fmt(r)} | {r['n_articles']} | {r['n_rows']} | {cite(r)} |")
            text.append("")
    text += ["## Completeness, exclusions and audit", "",
             "`cell_audit.jsonl` enumerates every scheduled cell with valid reps, inclusion "
             "status, target value, cell means and the input file line for every contributing "
             "row/token/grade. `audit.json` lists every invalid row, dropped cell and metric-level "
             "article exclusion with its cause.", "",
             "| Experiment/model | Expected rows | Present rows | Valid rows | Complete cells | Dropped cells | Source |",
             "|---|---:|---:|---:|---:|---:|---|"]
    audit_lines = (OUT / "audit.json").read_text().splitlines()
    for data in datasets:
        audit_line = next(i for i, line in enumerate(audit_lines, 1)
                          if f'"input_directory": "{rel(data.folder)}"' in line)
        text.append(f"| {data.experiment}/{data.model} | {data.n_expected} | {data.n_rows} | "
                    f"{len(data.valid_rows)} | {sum(c['complete'] for c in data.cells.values())} | "
                    f"{sum(not c['complete'] for c in data.cells.values())} | "
                    f"[audit:{audit_line}]({OUT / 'audit.json'}:{audit_line}) |")
    any_drops = any(not c["complete"] for d in datasets for c in d.cells.values())
    any_metric_drops = any(d.metric_drops for d in datasets)
    text += ["", "Count source: `audit.json`, `datasets` entries; cell source: `cell_audit.jsonl`. " +
             ("Every dropped cell and metric-level exclusion is listed with its cause in `audit.json`. "
              if any_drops or any_metric_drops else
              "There are no dropped cells or metric-level exclusions among the derived datasets. ") +
             "The pending Haiku dataset is not treated as dropped cells.", "",
             "S3D's design has 21 articles after the Owner-approved exclusion of Q139 and Q153, "
             "whose questions offer only two answers. ST keeps both and has 23 articles. "
             "These are design exclusions, not failed derived cells. Q110 remains with the "
             "Owner's historical-knowledge caveat. Sources: S517 status report and the "
             "frozen R4W task file in the input hash manifest.", "",
             "### Target-label sensitivity counts", "",
             "The primary F rule is unchanged. Counts below cover only D, A0 and A1 calls "
             "whose exact target label is AMBIG. The changed-call column counts frozen-false "
             "scores that become true under the separate normalized-target diagnostic. "
             "Source: `audit.json`, `target_ambiguities`, including each changed custom ID.", "",
             "| Model | Setting | Affected articles | Ambiguous target cells | Valid calls | Changed calls |",
             "|---|---|---:|---:|---:|---:|"]
    for data in datasets:
        if data.experiment != "R4W":
            continue
        for setting in ("S3D", "ST"):
            issues = [x for x in data.target_issues if x["setting"] == setting]
            text.append(f"| {data.model} | {setting} | {len({x['article'] for x in issues})} | "
                        f"{len(issues)} | {sum(x['n_valid_rows'] for x in issues)} | "
                        f"{sum(len(x['changed_false_to_true']) for x in issues)} |")
    text += ["",
             "## Commands and checks", "",
             "```sh", "rtk proxy python3 analysis/reb_s5/closed_B/derive_closed_b.py",
             "# Once Haiku's finalized rows, token records and grades exist:",
             "rtk proxy python3 analysis/reb_s5/closed_B/derive_closed_b.py --model claude-haiku-5-5",
             "```", "",
             "The model option adds the requested model while regenerating available Sonnet/Opus "
             "results and the combined report. An explicitly requested model with no rows fails "
             "without replacing the derived R4 outputs. The R3 gate always runs first. "
             "The script makes no API calls and performs no model inference.", "",
             "Checks: exact custom-ID uniqueness and expected coverage; row/token/grade joins; "
             "provider usage reconciliation; C = A + R; source-to-arm identity; designated-value "
        "compliance replay (including AMBIG targets); minimum valid reps; primary V0 classes sum to one; duplicate "
             "estimand IDs absent; intervals contain their points; saved CSV/JSON agreement. "
             "Details are in `validation.json`. A second numerical calculation from raw inputs "
             "uses NumPy reductions and vectorized article bootstraps. It checks every numeric "
             "estimate and interval in the CSV. Synthetic checks cover missing reps, refusals, "
             "capped responses, negative R, unequal-rep article weighting and duplicate IDs. "
             "The pending-model command is tested to preserve existing outputs. "
             "Results are in `verification.json`; its code is `verify_closed_b.py`.", "",
             "## Output hashes and source provenance", "",
             "Input paths and SHA-256 values are in `inputs_sha256.json`. "
             "`SHA256SUMS` includes this report and every output below. "
             "`SHA256SUMS.sha256` contains the checksum manifest's own hash; this avoids "
             "a self-referential report hash.", "",
             "| Output | SHA-256 |", "|---|---|"]
    for path in artifacts:
        text.append(f"| `{rel(path)}` | `{sha(path)}` |")
    text += ["", "## Departures and blockers", "",
             "Haiku is pending under the explicit Owner amendment. It was not polled or awaited. "
             "The first binding-protocol read omitted the rtk prefix; every subsequent shell "
             "command used rtk. The Sonnet-specific R3 derivation was inspected only to confirm "
             "its validity/token conventions; no derivation code was imported. "
             "Implementation A and its report were never read. No other blocker.", ""]
    REPORT.write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", choices=MODELS,
                        help="require and add this R4W model; available models are retained")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reference, gate = regression_gate()  # Must precede every R4 derivation.
    datasets = [reference, Dataset("R4L", "claude-sonnet-5-5",
                ROOT / "analysis/reb_s5/r4l/claude-sonnet-5-5",
                ROOT / "analysis/reb_s5/r4l/tasks.jsonl")]
    assert {a for _, a, _ in reference.cells} == {a for _, a, _ in datasets[1].cells}
    pending = []
    for model in MODELS:
        folder = ROOT / "analysis/reb_s5/r4w" / model
        rows_path = folder / "rows.jsonl"
        if not rows_path.exists() or not rows_path.stat().st_size:
            if model in (args.model or []):
                raise SystemExit(f"requested {model} has no finalized rows; existing R4 outputs retained")
            pending.append(model)
            continue
        datasets.append(Dataset("R4W", model, folder, ROOT / "analysis/reb_s5/r4w/tasks.jsonl"))
    est = Estimands()
    for data in datasets:
        est.derive(data)
    for data in datasets:
        for setting in sorted({s for s, _, _ in data.cells}):
            rows = [r for r in est.rows if (r["experiment"], r["model"], r["setting"]) ==
                    (data.experiment, data.model, setting)]
            primary = [r["point"] for r in rows if r["quantity"] in
                       ("V0:a1", "V0:a2", "V0:CONFLICT", "V0:other")]
            assert math.isclose(sum(primary), 1, abs_tol=1e-12)
    for record in est.rows:
        if record["lo"] is not None:
            assert record["lo"] <= record["point"] <= record["hi"], record
    payload = {"schema": list(FIELDS), "implementation": "B", "seed": SEED,
        "bootstrap_resamples": BOOT, "bootstrap_order_indices": [50, 1949],
        "minimum_valid_reps": MIN_REPS, "pending_models": pending,
        "regression_gate": gate, "estimands": est.rows, "cohorts": est.cohorts}
    dump(OUT / "closed_B.json", payload)
    with (OUT / "closed_B.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(est.rows)
    audit = {"datasets": [], "invalid_rows": [], "dropped_cells": [], "metric_exclusions": [],
             "target_ambiguities": []}
    cells = []
    for data in datasets:
        cells.extend(data.audit)
        audit["datasets"].append({"experiment": data.experiment, "model": data.model,
            "n_expected_rows": data.n_expected, "n_present_rows": data.n_rows,
            "n_valid_rows": len(data.valid_rows), "n_cells": len(data.cells),
            "n_complete_cells": sum(c["complete"] for c in data.cells.values()),
            "stops": dict(Counter(v["stop"] for v in data.valid_rows)),
            "input_directory": rel(data.folder)})
        audit["invalid_rows"].extend(data.row_issues)
        audit["dropped_cells"].extend(c for c in data.audit if not c["included"])
        audit["metric_exclusions"].extend(data.metric_drops)
        audit["target_ambiguities"].extend(data.target_issues)
    dump(OUT / "audit.json", audit)
    with (OUT / "cell_audit.jsonl").open("w") as stream:
        for cell in cells:
            stream.write(json.dumps(cell, sort_keys=True, allow_nan=False) + "\n")
    inputs = {p for data in datasets for p in data.inputs} | {
        ROOT / "notes/S511_COMMON_2026-11-10.md", ROOT / "notes/S515_CLOSED_EXPTS_BUILD_2026-11-10.md",
        ROOT / "notes/S517_CLOSED_EXPTS_RUN_2026-11-10.md", ROOT / "notes/REB_CLAIMS_LEDGER_2026-11-07.md",
        ROOT / "analysis/reb_r3/derive_r3.py", ROOT / "analysis/reb_r3/tokens_r3.py",
        ROOT / "analysis/reb_r3/grade_r3.py", ROOT / "analysis/reb_r3_sonnet/derive_full.py"}
    dump(OUT / "inputs_sha256.json", {rel(p): sha(p) for p in sorted(inputs)})
    saved = list(csv.DictReader((OUT / "closed_B.csv").open()))
    assert len(saved) == len(est.rows)
    for csv_row, original in zip(saved, est.rows):
        assert all(csv_row[k] == ("" if original[k] is None else str(original[k])) for k in FIELDS)
    assert json.loads((OUT / "closed_B.json").read_text())["estimands"] == est.rows
    from verify_closed_b import verify
    verification = verify()
    dump(OUT / "verification.json", verification)
    validation = {"passed": True, "regression_gate_passed": gate["passed"],
        "n_estimands": len(est.rows), "n_audited_cells": len(cells),
        "invalid_rows": len(audit["invalid_rows"]), "dropped_cells": len(audit["dropped_cells"]),
        "metric_exclusions": len(audit["metric_exclusions"]),
        "target_ambiguities": len(audit["target_ambiguities"]),
        "csv_json_agreement": True, "primary_classes_sum_to_one": True,
        "unique_ids": len({r["id"] for r in est.rows}) == len(est.rows),
        "raw_input_numeric_verification_passed": verification["passed"],
        "scientific_edge_checks_passed": verification["edge_checks"]["passed"],
        "r4l_r3_article_cohort_equal": True,
        "pending_models": pending}
    dump(OUT / "validation.json", validation)
    artifacts = [Path(__file__).resolve(), OUT / "verify_closed_b.py"] + [OUT / name for name in
        ("closed_B.json", "closed_B.csv", "regression_gate.json", "cell_audit.jsonl",
         "audit.json", "inputs_sha256.json", "validation.json", "verification.json")]
    write_report(est, datasets, gate, pending, artifacts)
    manifest = OUT / "SHA256SUMS"
    manifest.write_text("".join(f"{sha(p)}  {rel(p)}\n" for p in artifacts + [REPORT]))
    (OUT / "SHA256SUMS.sha256").write_text(f"{sha(manifest)}  {rel(manifest)}\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
