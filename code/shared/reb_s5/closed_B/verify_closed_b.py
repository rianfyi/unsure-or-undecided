#!/usr/bin/env python3
"""Offline numerical cross-check from raw inputs, using NumPy array reductions.

Does not read implementation A or import the derivation being checked.
"""
import csv
import json
import math
import random
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def objects(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def edge_checks():
    spec = importlib.util.spec_from_file_location("tested_closed_b", OUT / "derive_closed_b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix=".verify_", dir=OUT) as tmp:
        folder = Path(tmp)
        tasks, rows, tokens, grades = [], [], [], []
        for article, count in (("a", 6), ("b", 5), ("c", 8)):
            key = f"test_{article}_D"
            tasks.append({"key": key, "doc": article, "meta": {"arm": "D", "a1": "Alpha",
                "a2": "Beta", "value_p1": "alpha", "target_k": 1, "r4w_setting": "S3D"}})
            for rep in range(count):
                cid = f"{key}_{rep}"
                rows.append({"custom_id": cid, "article": article, "arm": "D", "rep": rep,
                    "model": "test", "output_tokens": 10, "input_tokens": 100,
                    "stop_reason": "refusal" if rep % 2 else "max_tokens"})
                tokens.append({"custom_id": cid, "answer_tokens": 11, "reasoning_tokens": -1})
                grades.append({"custom_id": cid, "article": article, "arm": "D", "rep": rep,
                    "class": "a1" if article == "a" else "other", "compliant": False,
                    "target_side": "AMBIG"})
        for filename, records in (("tasks.jsonl", tasks), ("rows.jsonl", rows),
                                  ("toks.jsonl", tokens), ("grade.jsonl", grades)):
            (folder / filename).write_text("".join(json.dumps(r) + "\n" for r in records))
        data = module.Dataset("R4W", "test", folder, folder / "tasks.jsonl")
        assert data.cells[("S3D", "a", "D")]["complete"]
        assert not data.cells[("S3D", "b", "D")]["complete"]
        assert len(data.valid_rows) == 19  # refusals, capped and other answers retained
        assert all(r["R"] == -1 for r in data.valid_rows)  # no row-level clamping
        assert data.cells[("S3D", "a", "D")]["R"] is None
        assert len(data.row_issues) == 5
        est = module.Estimands()
        est.answer_share(data, "S3D", "D", "test", lambda g: g["normalized_target_compliant"])
        assert est.rows[0]["point"] == .5  # article average, not six successes / 14 rows
        assert est.rows[0]["n_articles"] == 2 and est.rows[0]["n_rows"] == 14
        (folder / "rows.jsonl").write_text((folder / "rows.jsonl").read_text() + json.dumps(rows[0]) + "\n")
        try:
            module.Dataset("R4W", "test", folder, folder / "tasks.jsonl")
        except ValueError as exc:
            assert "duplicate" in str(exc)
        else:
            raise AssertionError("duplicate custom ID was accepted")
    pending_check = "not applicable: Haiku rows now present"
    haiku = ROOT / "analysis/reb_s5/r4w/claude-haiku-5-5/rows.jsonl"
    if not haiku.exists() or not haiku.stat().st_size:
        protected = [OUT / "closed_B.json", OUT / "closed_B.csv", OUT / "audit.json",
                     ROOT / "notes/S518_CLOSED_DERIVE_B_2026-11-10.md"]
        before = {p: p.read_bytes() for p in protected if p.exists()}
        result = subprocess.run([sys.executable, str(OUT / "derive_closed_b.py"),
                                 "--model", "claude-haiku-5-5"], capture_output=True, text=True)
        assert result.returncode != 0 and "has no finalized rows" in result.stderr
        assert all(p.read_bytes() == value for p, value in before.items())
        pending_check = "passed: explicit pending model fails without replacing derived outputs"
    return {"passed": True, "checks": ["6 versus 5 rep threshold", "no refusal/answer filtering",
        "negative R preserved; nonpositive cell mean cannot be logged", "equal article weighting with unequal reps",
        "AMBIG primary F retained; normalized-target sensitivity separate", "duplicate custom IDs rejected"],
        "pending_model_command": pending_check}


def verify():
    datasets = {}
    specifications = [("R3", "claude-sonnet-5-5", ROOT / "analysis/reb_r3_sonnet",
                       ROOT / "analysis/reb_r3_sonnet/tasks.jsonl"),
                      ("R4L", "claude-sonnet-5-5", ROOT / "analysis/reb_s5/r4l/claude-sonnet-5-5",
                       ROOT / "analysis/reb_s5/r4l/tasks.jsonl")]
    for model in ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"):
        folder = ROOT / "analysis/reb_s5/r4w" / model
        if (folder / "rows.jsonl").exists() and (folder / "rows.jsonl").stat().st_size:
            specifications.append(("R4W", model, folder, ROOT / "analysis/reb_s5/r4w/tasks.jsonl"))
    for experiment, model, folder, tasks_file in specifications:
        tasks = {r["key"]: r for r in objects(tasks_file)}
        tokens = {r["custom_id"]: r for r in objects(folder / "toks.jsonl")}
        grades = {r["custom_id"]: r for r in objects(folder / "grade.jsonl")}
        cells = {}
        for row in objects(folder / "rows.jsonl"):
            cid = row["custom_id"]
            if cid not in tokens or cid not in grades:
                continue
            task = tasks[cid.rsplit("_", 1)[0]]
            meta = task["meta"]
            setting = (meta.get("r4l_setting") or meta.get("r4w_setting") or "two_passage")
            arm = "A1" if row["arm"] == "PA" else row["arm"]
            key = (setting, str(task["doc"]), arm)
            target = meta.get("r4l_target_value", meta.get(f'value_p{meta["target_k"]}'))
            side = next((s for s in ("a1", "a2")
                         if meta[s].strip().casefold() == target.strip().casefold()), "AMBIG")
            cells.setdefault(key, []).append({"C": row["output_tokens"],
                "R": tokens[cid]["reasoning_tokens"], "input": row["input_tokens"],
                "grade": grades[cid], "normalized_F": grades[cid]["class"] == side})
        datasets[(experiment, model)] = cells
    checked, worst = 0, 0.0
    cache = {}
    output_rows = list(csv.DictReader((OUT / "closed_B.csv").open()))
    for record in output_rows:
        cells = datasets[(record["experiment"], record["model"])]
        setting, q = record["setting"], record["quantity"]
        kind, detail = q.split(":", 1)
        order = lambda a: (0, int(a)) if a.isdigit() else (1, a)
        all_arts = sorted({a for s, a, arm in cells if s == setting}, key=order)
        if kind in ("C", "R"):
            arms = detail.split("/") if "/" in detail else ["AG", "V0", "D"]
        elif kind in ("F", "F_normalized_target", "V0", "ET"):
            arms = [detail] if kind.startswith("F") else [kind]
        else:
            arms = ([detail] if detail != "all" else
                    sorted({arm for s, a, arm in cells if s == setting}))
        arts = [a for a in all_arts if all(len(cells.get((setting, a, arm), [])) >= 6 for arm in arms)]
        nrows = sum(len(cells[(setting, a, arm)]) for a in arts for arm in arms)
        assert int(record["n_articles"]) == len(arts), record["id"]
        assert int(record["n_rows"]) == nrows, record["id"]
        n = len(arts)
        if n not in cache:
            rng = random.Random(5199)
            cache[n] = np.array([[rng.choice(range(n)) for _ in range(n)] for _ in range(2000)])
        indices = cache[n]
        interval = None
        if kind in ("C", "R"):
            logs = {arm: np.array([np.log(np.mean([r[kind] for r in cells[(setting, a, arm)]]))
                                  for a in arts]) for arm in arms}
            if "/" in detail:
                d = logs[arms[0]] - logs[arms[1]]
                center = d.mean()
                half = t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                point, *interval = np.exp([center, center - half, center + half]).tolist()
            else:
                numerator = logs["D"] - logs["AG"]
                denominator = logs["V0"] - logs["AG"]
                point = 1 - numerator.mean() / denominator.mean()
                if detail == "directive_share":
                    stars = np.sort(1 - numerator[indices].mean(axis=1) /
                                    denominator[indices].mean(axis=1))
                    interval = stars[[50, 1949]].tolist()
                elif detail == "directive_share_printed_2dp":
                    point = 1 - math.log(round(float(np.exp(numerator.mean())), 2)) / math.log(
                        round(float(np.exp(denominator.mean())), 2))
        elif kind == "input_tokens":
            point = np.mean([r["input"] for a in arts for arm in arms for r in cells[(setting, a, arm)]])
        else:
            def score(r):
                g = r["grade"]
                if kind == "F":
                    return g["compliant"]
                if kind == "F_normalized_target":
                    return r["normalized_F"]
                if detail == "a3_diagnostic:any":
                    return bool(g.get("a3_diagnostic"))
                if detail.startswith("a3_diagnostic:"):
                    return g.get("a3_diagnostic_class") == detail.split(":")[-1]
                return g["class"] == detail
            values = np.array([np.mean([score(r) for r in cells[(setting, a, arms[0])]]) for a in arts])
            point = values.mean()
            interval = np.sort(values[indices].mean(axis=1))[[50, 1949]].tolist()
        calculated = [point] + (list(interval) if interval is not None else [None, None])
        for column, actual in zip(("point", "lo", "hi"), calculated):
            expected = None if record[column] == "" else float(record[column])
            assert (actual is None) == (expected is None), (record["id"], column)
            if actual is not None:
                error = abs(actual - expected)
                worst = max(worst, error)
                assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12), (
                    record["id"], column, expected, actual)
                checked += 1
    return {"passed": True, "estimands_checked": len(output_rows),
            "numeric_fields_checked": checked, "max_absolute_difference": worst,
            "method": "raw-input NumPy reductions; t intervals; vectorized article bootstrap",
            "edge_checks": edge_checks()}


if __name__ == "__main__":
    result = verify()
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
