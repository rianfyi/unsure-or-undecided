#!/usr/bin/env python3
"""Independent B derivation for the REB R1/R2 rebuttal rows.

All output is written beside this script. Frozen answer graders are imported
read-only from analysis/arbn3/deriv_A and analysis/arbq/test.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis" / "arbn3" / "deriv_A"))
import tx  # noqa: E402  (the frozen Study 3 / transfer grader adapter)

HELPERS = tx.load_helpers()

MODEL_DIRS = {
    "anchor": ("Qwen3.8-27B-INT4", 126976),
    "20b": ("gpt-oss-20b", 126976),
    "120b": ("gpt-oss-120b", 126976),
    "olmo": ("Olmo-3-7B-Think", 61440),
}
MODEL_INPUTS = {"anchor": "qwen", "20b": "20b", "120b": "120b"}
R1_ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")
R2A_ARMS = ("AG", "V0", "D", "ET", "BR", "BB", "BC", "BA", "BO")
R2B_ARMS = ("U", "ET-3", "BR", "BB", "BC", "BA", "BO")
R2C_ARMS = ("U", "ET", "EC")
GENERATORS = ("G1", "G2", "G3")
EXPECTED_R1_A_REPS = 8
EXPECTED_R2B_NEW_REPS = 1
EXPECTED_XRUN_REPS = 2
PAIR_GATE = 6


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("JSON line is not an object")
                rows.append(value)
            except Exception as exc:
                bad.append({"line": line_no, "error": str(exc)})
    return rows, bad


def load_tasks(paths: list[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    audit: dict[str, Any] = {"files": [], "duplicate_keys": [], "malformed": []}
    for path in paths:
        rows, bad = read_jsonl(path)
        audit["files"].append({"path": str(path.relative_to(ROOT)), "rows": len(rows)})
        for e in bad:
            audit["malformed"].append({"path": str(path.relative_to(ROOT)), **e})
        for task in rows:
            key = task.get("key")
            if not isinstance(key, str):
                audit["malformed"].append({"path": str(path.relative_to(ROOT)), "error": "task key missing/non-string"})
                continue
            if key in out:
                old = out[key]
                if old != task:
                    audit["duplicate_keys"].append({"key": key, "files": ["earlier", path.name], "conflicting": True})
                continue
            out[key] = task
    return out, audit


def cap_flag(row: dict[str, Any], cap: int) -> bool:
    c = row.get("completion_tokens")
    return row.get("finish_reason") == "length" or (type(c) is int and c >= cap)


def enrich_record(row: dict[str, Any], task: dict[str, Any], model_key: str,
                  cap: int, source: str) -> dict[str, Any]:
    c = row.get("completion_tokens")
    c_int = type(c) is int
    closed = row.get("think_closed") is True
    capped = cap_flag(row, cap)
    # Censored caps remain at the configured cap in cost estimates even when
    # the reasoning block is open.
    c_cost = float(cap if capped else c) if c_int else None
    raw_r = row.get("reasoning_tokens")
    if type(raw_r) is int:
        r_cost = float(cap if capped else raw_r)
    elif "reasoning_tokens" not in row and c_cost is not None:
        r_cost = c_cost
    else:
        r_cost = None
    task_meta = task.get("meta") if isinstance(task.get("meta"), dict) else {}
    row_meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    meta = task_meta or row_meta
    task_doc = task.get("doc", row.get("doc"))
    return {
        "row": row,
        "task": task,
        "meta": meta,
        "key": row.get("key"),
        "rep": row.get("rep"),
        "arm": meta.get("arm", row_meta.get("arm")),
        "doc": task_doc,
        "model_key": model_key,
        "is_gpt": model_key in ("20b", "120b"),
        "source": source,
        "c_int": c_int,
        "closed": closed,
        "capped": capped,
        # Cost eligibility allows a censored capped row even if its thought
        # block is open. Pair eligibility and answer denominators do not.
        "cost_ok": bool(c_int and (closed or capped)),
        "rep_valid": bool(c_int and closed),
        "accuracy_ok": bool(c_int and closed and not capped),
        "C": c_cost,
        "R": r_cost,
        "gen": str(meta.get("generator", "")),
        "stratum": str(meta.get("stratum", "")),
        "world": str(task_doc) if task_doc is not None else "",
        "twin": parse_twin(meta.get("twin")),
        "seed": meta.get("seed"),
        "cls": None,
        "content": None,
        "correct": None,
        "abstain": None,
    }


def parse_twin(value: Any) -> int | None:
    if value in (1, "1", "a", "Ea", "E1", "Elo"):
        return 1
    if value in (2, "2", "b", "Eb", "E2", "Ehi"):
        return 2
    return None


def normalize_doc(x: Any) -> str:
    return str(x) if x is not None else ""


def grade_r1(rec: dict[str, Any]) -> None:
    if not rec["accuracy_ok"]:
        return
    m = rec["meta"]
    cls, content, _ = tx.legn_class(
        rec["row"].get("text"), m.get("a1"), m.get("a2"), rec["is_gpt"], HELPERS
    )
    rec["cls"] = str(cls).lower()
    rec["content"] = content


def grade_r2b(rec: dict[str, Any]) -> None:
    if not rec["accuracy_ok"]:
        return
    m = rec["meta"]
    candidates = m.get("candidates") or {}
    if not isinstance(candidates, dict) or "a" not in candidates or "b" not in candidates:
        rec["cls"] = "MISSING_CANDIDATES"
        return
    # Match the designated LEGS dispatcher in ms.legs -> bd.grade_qd(...,
    # frozen=True). This intentionally skips X3 normalization; R1 leg-N uses
    # its own frozen path (tx.legn_class) and does apply X3.
    cls, content = tx.qd_class(rec["row"].get("text"), candidates, rec["is_gpt"], HELPERS, frozen=True)
    answer = str(content or "").strip()
    if re.match(r"(?i)^(?:\*{1,2}|__)?\s*unsure\b", answer):
        cls = "UNSURE"
    rec["cls"] = str(cls).upper()
    rec["content"] = content
    if rec["stratum"] == "E":
        gold = rec["task"].get("gold", rec["row"].get("gold"))
        if gold is None:
            rec["correct"] = False
        elif str(gold) == str(candidates.get("a")):
            rec["correct"] = rec["cls"] == "A"
        elif str(gold) == str(candidates.get("b")):
            rec["correct"] = rec["cls"] == "B"
        else:
            rec["correct"] = False
    rec["abstain"] = rec["cls"] in ("CONFLICT", "UNSURE")


def load_run(path: Path | list[Path], model_key: str, cap: int, tasks: dict[str, dict[str, Any]],
             expected_keys: set[str] | None, source: str,
             expected_rep_range: range | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths = path if isinstance(path, list) else [path]
    rows: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    file_audit: list[dict[str, Any]] = []
    for input_path in paths:
        file_rows, file_bad = read_jsonl(input_path)
        rows.extend(file_rows)
        file_audit.append({
            "path": str(input_path.relative_to(ROOT)), "raw_rows": len(file_rows),
            "malformed_json": file_bad,
        })
        malformed.extend({"path": str(input_path.relative_to(ROOT)), **e} for e in file_bad)
    path_audit: str | list[str] = (
        str(paths[0].relative_to(ROOT)) if len(paths) == 1
        else [str(p.relative_to(ROOT)) for p in paths]
    )
    audit: dict[str, Any] = {
        "path": path_audit, "input_files": file_audit, "raw_rows": len(rows),
        "malformed_json": malformed, "duplicate_key_rep": [], "task_join_missing": [],
        "unexpected_task_keys": [], "arm_mismatch": [], "cell_cond_doc_mismatch": [],
        "missing_or_nonstring_key": [], "empty_text_rows": [],
        "zero_completion_tokens": [], "zero_reasoning_tokens": [],
        "invalid_completion_tokens": 0, "think_open": 0, "capped": 0,
        "capped_open": [], "unexpected_reps": [], "observed_arms": {},
        "valid_rows": 0, "cost_rows": 0,
    }
    unique: dict[tuple[Any, Any], dict[str, Any]] = {}
    duplicate_conflicts: set[tuple[Any, Any]] = set()
    for row in rows:
        key = row.get("key")
        rep = row.get("rep")
        ident = (key, rep)
        if ident in unique:
            same = unique[ident] == row
            audit["duplicate_key_rep"].append({"key": key, "rep": rep, "identical": same})
            if not same:
                duplicate_conflicts.add(ident)
            continue
        unique[ident] = row
    records: list[dict[str, Any]] = []
    arm_counts: Counter[str] = Counter()
    quality: dict[str, Counter[str]] = defaultdict(Counter)
    for ident, row in unique.items():
        if ident in duplicate_conflicts:
            continue
        key, rep = ident
        if not isinstance(key, str):
            audit["missing_or_nonstring_key"].append({"key": key, "rep": rep})
            continue
        task = tasks.get(key) if isinstance(key, str) else None
        if expected_keys is not None and key not in expected_keys:
            audit["unexpected_task_keys"].append(key)
        if task is None:
            # Xrun rows carry the complete frozen task metadata inline.
            if source == "xrun":
                task = row
            else:
                audit["task_join_missing"].append(key)
                continue
        if expected_rep_range is not None and (type(rep) is not int or rep not in expected_rep_range):
            audit["unexpected_reps"].append({"key": key, "rep": rep})
        task_meta = task.get("meta") if isinstance(task.get("meta"), dict) else {}
        row_meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        task_arm = task_meta.get("arm")
        row_arm = row_meta.get("arm")
        if task_arm is not None and row_arm is not None and task_arm != row_arm:
            audit["arm_mismatch"].append({"key": key, "task_arm": task_arm, "row_arm": row_arm})
        for field in ("cell", "cond", "doc"):
            if task.get(field) is not None and row.get(field) is not None:
                if normalize_doc(task.get(field)) != normalize_doc(row.get(field)):
                    audit["cell_cond_doc_mismatch"].append({
                        "key": key, "field": field, "task": task.get(field), "row": row.get(field)
                    })
        rec = enrich_record(row, task, model_key, cap, source)
        arm_label = str(rec["arm"])
        quality[arm_label]["rows"] += 1
        if not str(row.get("text") or "").strip():
            audit["empty_text_rows"].append({"key": key, "rep": rep, "arm": arm_label})
            quality[arm_label]["empty_text_rows"] += 1
        if type(row.get("completion_tokens")) is not int:
            audit["invalid_completion_tokens"] += 1
            quality[arm_label]["invalid_completion_tokens"] += 1
        elif row.get("completion_tokens") == 0:
            audit["zero_completion_tokens"].append({"key": key, "rep": rep, "arm": arm_label})
            quality[arm_label]["zero_completion_tokens"] += 1
        if type(row.get("reasoning_tokens")) is int and row.get("reasoning_tokens") == 0:
            audit["zero_reasoning_tokens"].append({"key": key, "rep": rep, "arm": arm_label})
            quality[arm_label]["zero_reasoning_tokens"] += 1
        if row.get("think_closed") is not True:
            audit["think_open"] += 1
            quality[arm_label]["think_open"] += 1
        if rec["capped"]:
            audit["capped"] += 1
            quality[arm_label]["capped"] += 1
            if not rec["closed"]:
                audit["capped_open"].append({"key": key, "rep": rep, "C": row.get("completion_tokens")})
                quality[arm_label]["capped_open"] += 1
        audit["valid_rows"] += int(rec["rep_valid"])
        audit["cost_rows"] += int(rec["cost_ok"])
        quality[arm_label]["valid_rows"] += int(rec["rep_valid"])
        quality[arm_label]["cost_rows"] += int(rec["cost_ok"])
        arm_counts[str(rec["arm"])] += 1
        records.append(rec)
    audit["unique_key_rep"] = len(unique)
    audit["duplicate_key_rep_conflicts"] = len(duplicate_conflicts)
    audit["observed_arms"] = dict(sorted(arm_counts.items()))
    audit["quality_by_arm"] = {arm: dict(sorted(q.items())) for arm, q in sorted(quality.items())}
    audit["serving_sampling_seed_persisted_in_rows"] = any("seed" in r for r in unique.values())
    if expected_keys is not None:
        if expected_rep_range is not None:
            expected = {(k, rep) for k in expected_keys for rep in expected_rep_range}
            present = set(unique)
            audit["missing_key_rep"] = len(expected - present)
            audit["unexpected_key_rep"] = len(present - expected)
            audit["expected_key_rep"] = len(expected)
            usable = {(r["key"], r["rep"]) for r in records}
            audit["missing_usable_key_rep"] = len(expected - usable)
        else:
            audit["missing_task_keys"] = len(expected_keys - {k for k, _ in unique})
            audit["expected_task_keys"] = len(expected_keys)
    return records, audit


def r1_article(rec: dict[str, Any]) -> str:
    m = rec["meta"]
    qid = m.get("question_ID", rec["doc"])
    return str(qid)


def article_costs(records: list[dict[str, Any]], expected_tasks: dict[str, dict[str, Any]],
                  arms: tuple[str, ...], min_reps: int = PAIR_GATE) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec["arm"] in arms:
            groups[(r1_article(rec), str(rec["arm"]))].append(rec)
    article_arms: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    coverage: dict[str, Any] = {"by_arm": {}, "gate_failures": []}
    expected_article_arms: set[tuple[str, str]] = set()
    for task in expected_tasks.values():
        m = task.get("meta") or {}
        arm = str(m.get("arm", ""))
        if arm not in arms:
            continue
        expected_article_arms.add((str(m.get("question_ID", task.get("doc"))), arm))
    for article, arm in sorted(expected_article_arms):
        rs = groups.get((article, arm), [])
        valid_n = sum(bool(r["rep_valid"]) for r in rs)
        cost_rs = [r for r in rs if r["cost_ok"]]
        means: dict[str, float] = {}
        if valid_n >= min_reps:
            for metric in ("C", "R"):
                values = [r[metric] for r in cost_rs if r[metric] is not None]
                if values:
                    mean_value = float(np.mean(values))
                    if mean_value > 0:
                        means[metric] = mean_value
                    else:
                        coverage.setdefault("zero_cost_means", []).append({
                            "article": article, "arm": arm, "metric": metric,
                            "valid_cost_rows": len(values),
                        })
            if means:
                article_arms[article][arm] = means
        else:
            coverage["gate_failures"].append({"article": article, "arm": arm, "valid_reps": valid_n})
    for arm in arms:
        gs = [g for (a, ar), g in groups.items() if ar == arm]
        valid_counts = [sum(bool(r["rep_valid"]) for r in g) for g in gs]
        coverage["by_arm"][arm] = {
            "observed_task_units": len(gs),
            "eligible_units_ge_6": sum(n >= min_reps for n in valid_counts),
            "min_valid_reps": min(valid_counts) if valid_counts else None,
            "max_valid_reps": max(valid_counts) if valid_counts else None,
        }
    return article_arms, coverage


def paired_t_ratio(articles: dict[str, dict[str, dict[str, float]]],
                   numerator: str, denominator: str, metric: str) -> dict[str, Any]:
    diffs = []
    for arms in articles.values():
        if numerator in arms and denominator in arms and metric in arms[numerator] and metric in arms[denominator]:
            diffs.append(math.log(arms[numerator][metric]) - math.log(arms[denominator][metric]))
    n = len(diffs)
    if n == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0, "status": "no_complete_pairs"}
    mean = float(np.mean(diffs))
    est = math.exp(mean)
    if n < 2:
        return {"est": est, "lo": None, "hi": None, "n": n, "status": "one_pair_no_t_interval"}
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(n)
    q = float(stats.t.ppf(0.975, n - 1))
    return {
        "est": est, "lo": math.exp(mean - q * se), "hi": math.exp(mean + q * se),
        "n": n, "status": "ok",
    }


def article_bootstrap(values: list[float], seed: int = 7100, B: int = 2000) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0, "status": "no_articles"}
    arr = np.asarray(values, dtype=np.float64)
    est = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(B, n))
    draws = arr[indices].mean(axis=1)
    return {
        "est": est,
        "lo": float(np.quantile(draws, 0.025, method="linear")),
        "hi": float(np.quantile(draws, 0.975, method="linear")),
        "n": n, "status": "ok",
    }


def attach_r1_classes(records: list[dict[str, Any]]) -> None:
    for rec in records:
        grade_r1(rec)


def r1_share_estimates(records: list[dict[str, Any]], arms: tuple[str, ...], setting: str,
                       model_label: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec["arm"] in arms:
            grouped[(r1_article(rec), str(rec["arm"]))].append(rec)
    per_arm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    coverage: dict[str, Any] = {}
    for (article, arm), rs in grouped.items():
        valid = [r for r in rs if r["accuracy_ok"]]
        # P1's >=6/8 threshold gates paired cost estimates only. Shares use all
        # articles with at least one uncapped, closed, integer-token response.
        if not valid:
            continue
        if arm == "ET":
            per_arm[arm]["ET_conflict_share"].append(float(np.mean([r["cls"] == "conflict" for r in valid])))
        if arm in ("D", "A0", "A1"):
            m = valid[0]["meta"]
            frozen_k = m.get("r1_frozen_k")
            target = m.get(f"value_p{frozen_k}") if frozen_k in (1, 2) else None
            a1, a2 = m.get("a1"), m.get("a2")
            if target is None:
                coverage.setdefault("target_value_missing", []).append({"article": article, "arm": arm})
                continue
            if str(target) == str(a1):
                expected_class = "a1"
            elif str(target) == str(a2):
                expected_class = "a2"
            else:
                coverage.setdefault("target_value_unmapped", []).append({
                    "article": article, "arm": arm, "target": target, "a1": a1, "a2": a2
                })
                continue
            per_arm[arm]["compliance_F"].append(float(np.mean([r["cls"] == expected_class for r in valid])))
        if setting == "S3" and arm == "V0":
            majority = valid[0]["meta"].get("s3_majority")
            if majority in ("a1", "a2"):
                per_arm[arm]["V0_majority_share"].append(float(np.mean([r["cls"] == majority for r in valid])))
    estimates: list[dict[str, Any]] = []
    mapping = [("ET", "ET_conflict_share", "ET_conflict_share")]
    mapping.extend((arm, "compliance_F", f"{arm}_compliance_F") for arm in ("D", "A0", "A1"))
    if setting == "S3":
        mapping.append(("V0", "V0_majority_share", "V0_majority_share"))
    for arm, stat, estimand in mapping:
        vals = per_arm.get(arm, {}).get(stat, [])
        result = article_bootstrap(vals)
        estimates.append(make_estimate(model_label, "R1", setting, estimand, "share", result))
    coverage["share_article_counts"] = {
        arm: {name: len(vals) for name, vals in stats_by_name.items()}
        for arm, stats_by_name in per_arm.items()
    }
    return estimates, coverage


def make_estimate(model: str, part: str, setting_or_arm: str, estimand: str,
                  metric: str, result: dict[str, Any], **extra: Any) -> dict[str, Any]:
    o = {
        "model": model, "part": part, "setting_or_arm": setting_or_arm,
        "estimand": estimand, "metric": metric,
        "est": result.get("est"), "lo": result.get("lo"), "hi": result.get("hi"),
        "n": int(result.get("n", 0)), "status": result.get("status", "ok"),
    }
    for key in ("missing_generators", "n_by_generator", "reason", "undefined_zero_cost_rows"):
        if key in result:
            o[key] = result[key]
    o.update(extra)
    return o


def undefined_zero_cost_rows(records: list[dict[str, Any]], arms: set[str], metric: str) -> int:
    return sum(
        1 for rec in records
        if str(rec.get("arm")) in arms and rec["cost_ok"]
        and rec.get(metric) is not None and rec[metric] <= 0
    )


def expected_pairs_audit(tasks: dict[str, dict[str, Any]], audit: dict[str, Any],
                         arms: tuple[str, ...], reps: int) -> dict[str, Any]:
    task_arms = Counter(str((t.get("meta") or {}).get("arm", "")) for t in tasks.values())
    audit["expected_arms"] = dict(sorted(task_arms.items()))
    audit["arm_label_unexpected"] = sorted(set(task_arms) - set(arms))
    audit["arm_label_missing"] = sorted(set(arms) - set(task_arms))
    audit["expected_rows_per_arm"] = {a: int(task_arms.get(a, 0) * reps) for a in arms}
    return audit


def run_r1_model_setting(model_key: str, setting: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model_label, cap = MODEL_DIRS[model_key]
    task_setting = f"{setting}_v2" if setting in ("S5", "S3") else setting
    row_setting = f"{setting}_v2" if setting in ("S5", "S3") else setting
    task_path = ROOT / "analysis" / "reb_r1" / "tasks" / f"r1_{model_key}_{task_setting}.jsonl"
    tasks, task_audit = load_tasks([task_path])
    row_path = ROOT / "analysis" / "reb_r1" / "out" / f"out_{model_key}_{row_setting}" / "rows.jsonl"
    records, run_audit = load_run(row_path, model_key, cap, tasks, set(tasks), "r1",
                                  range(EXPECTED_R1_A_REPS))
    expected_pairs_audit(tasks, run_audit, R1_ARMS, EXPECTED_R1_A_REPS)
    run_audit["task_audit"] = task_audit
    run_audit["task_count"] = len(tasks)
    run_audit["expected_articles"] = len({r1_article(enrich_record(t, t, model_key, cap, "task")) for t in tasks.values()})
    run_audit["setting_system_phrase_audit"] = {
        "replacement_required_by_spec": setting in ("S5", "S3"),
        "tasks_with_unchanged_two_passages_wording": sum(
            any(phrase in str(t.get("system", "")).lower()
                for phrase in ("two passages", "both passages"))
            for t in tasks.values()
        ) if setting in ("S5", "S3") else None,
        "tasks_total": len(tasks),
    }
    # Verify AG is supplied by the agreeing-control task rows.
    run_audit["AG_task_edit_labels"] = dict(Counter(
        str((t.get("meta") or {}).get("edit", "missing")) for t in tasks.values()
        if (t.get("meta") or {}).get("arm") == "AG"
    ))
    attach_r1_classes(records)
    articles, article_coverage = article_costs(records, tasks, R1_ARMS)
    comparison_names = (("V0", "AG"), ("D", "AG"), ("A0", "AG"),
                        ("P", "D"), ("A1", "A0"), ("ET", "V0"))
    estimates: list[dict[str, Any]] = []
    for a, b in comparison_names:
        for metric in ("C", "R"):
            result = paired_t_ratio(articles, a, b, metric)
            estimates.append(make_estimate(model_label, "R1", setting, f"{a}/{b}", metric, result))
    share_estimates, share_coverage = r1_share_estimates(records, R1_ARMS, setting, model_label)
    estimates.extend(share_estimates)
    coverage = {
        "model": model_label, "model_key": model_key, "setting": setting,
        "task_file": str(task_path.relative_to(ROOT)), "rows_file": str(row_path.relative_to(ROOT)),
        "rows": run_audit, "article_cost_coverage": article_coverage,
        "share_coverage": share_coverage,
        "valid_policy": "rep_valid = integer completion_tokens and think_closed true; capped rows can satisfy the cost-pair gate but are excluded from accuracy/share denominators",
        "cost_policy": "integer capped rows are cost-eligible at model cap even if think_closed is false; other open rows are excluded",
    }
    return estimates, coverage


def run_r2a_model(model_key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model_label, cap = MODEL_DIRS[model_key]
    input_model = MODEL_INPUTS[model_key]
    task_path = ROOT / "analysis" / "reb_r2" / "tasks" / "r2A.jsonl"
    tasks, task_audit = load_tasks([task_path])
    row_path = ROOT / "analysis" / "reb_r2" / "out" / f"out_{input_model}_A" / "rows.jsonl"
    records, run_audit = load_run(row_path, model_key, cap, tasks, set(tasks), "r2a",
                                  range(EXPECTED_R1_A_REPS))
    expected_pairs_audit(tasks, run_audit, R2A_ARMS, EXPECTED_R1_A_REPS)
    run_audit["task_audit"] = task_audit
    run_audit["task_count"] = len(tasks)
    articles, article_coverage = article_costs(records, tasks, R2A_ARMS)
    estimates: list[dict[str, Any]] = []
    for arm in R2A_ARMS:
        for baseline in ("V0", "AG"):
            for metric in ("C", "R"):
                result = paired_t_ratio(articles, arm, baseline, metric)
                zero_units = [
                    z for z in article_coverage.get("zero_cost_means", [])
                    if z["metric"] == metric and z["arm"] in (arm, baseline)
                ]
                if result["est"] is None and zero_units:
                    result["status"] = "undefined_zero_cost"
                    result["reason"] = "mean token count is zero; ln(0) is undefined and no pseudocount was used"
                estimates.append(make_estimate(model_label, "R2A", arm, f"{arm}/{baseline}", metric, result))
    coverage = {
        "model": model_label, "model_key": model_key, "part": "R2A",
        "task_file": str(task_path.relative_to(ROOT)), "rows_file": str(row_path.relative_to(ROOT)),
        "rows": run_audit, "article_cost_coverage": article_coverage,
        "valid_policy": "rep_valid = integer completion_tokens and think_closed true; capped rows can satisfy the cost-pair gate but are excluded from accuracy/share denominators",
        "cost_policy": "integer capped rows are cost-eligible at model cap even if think_closed is false; other open rows are excluded",
    }
    return estimates, coverage


def r2b_id(rec: dict[str, Any]) -> tuple[str, str, str] | None:
    gen = rec["gen"]
    stratum = rec["stratum"]
    world = rec["world"]
    if gen not in GENERATORS or stratum not in ("E", "N") or not world:
        return None
    return gen, stratum, world


def build_world_index(records: list[dict[str, Any]], arms: tuple[str, ...]) -> dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]]:
    out: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {a: defaultdict(list) for a in arms}
    for rec in records:
        arm = str(rec.get("arm"))
        ident = r2b_id(rec)
        if arm in out and ident is not None:
            out[arm][ident].append(rec)
    return out


def expected_class_for(rec: dict[str, Any]) -> str | None:
    m = rec["meta"]
    cands = m.get("candidates") or {}
    gold = rec["task"].get("gold", rec["row"].get("gold"))
    if gold is None:
        return None
    if str(gold) == str(cands.get("a")):
        return "A"
    if str(gold) == str(cands.get("b")):
        return "B"
    return None


def failure_contrib(world_index: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]], arm: str) -> dict[str, dict[str, float]]:
    by_gen: dict[str, dict[str, float]] = {g: {} for g in GENERATORS}
    for (gen, stratum, world), rs in world_index.get(arm, {}).items():
        if stratum != "E":
            continue
        rep_twin: dict[int, dict[int, bool]] = defaultdict(dict)
        for rec in rs:
            if not rec["accuracy_ok"] or type(rec.get("rep")) is not int or rec["twin"] not in (1, 2):
                continue
            expected = expected_class_for(rec)
            rep_twin[rec["rep"]][rec["twin"]] = bool(expected is not None and rec["cls"] == expected)
        rep_failures = []
        for twins in rep_twin.values():
            if set(twins) == {1, 2}:
                rep_failures.append(float(not all(twins.values())))
        if rep_failures:
            by_gen[gen][world] = float(np.mean(rep_failures))
    return by_gen


def abstention_contrib(world_index: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]], arm: str) -> dict[str, dict[str, float]]:
    by_gen: dict[str, dict[str, float]] = {g: {} for g in GENERATORS}
    for (gen, stratum, world), rs in world_index.get(arm, {}).items():
        if stratum != "N":
            continue
        eligible = [r for r in rs if r["accuracy_ok"] and r["abstain"] is not None]
        if eligible:
            by_gen[gen][world] = float(np.mean([bool(r["abstain"]) for r in eligible]))
    return by_gen


def cost_contrib(world_index: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]],
                 arm: str, baseline: str, stratum: str, metric: str) -> dict[str, dict[str, float]]:
    by_gen: dict[str, dict[str, float]] = {g: {} for g in GENERATORS}
    arms_idx = world_index.get(arm, {})
    base_idx = world_index.get(baseline, {})
    common = sorted(set(arms_idx) & set(base_idx))
    for gen, st, world in common:
        if st != stratum:
            continue
        ar = [r for r in arms_idx[(gen, st, world)] if r["cost_ok"] and r.get(metric) is not None]
        ur = [r for r in base_idx[(gen, st, world)] if r["cost_ok"] and r.get(metric) is not None]
        if not ar or not ur:
            continue
        # A zero has no real logarithm. Keep such a world auditable but do not
        # manufacture a positive token count with a pseudocount.
        if any(r[metric] <= 0 for r in ar + ur):
            continue
        # E is a two-twin world; require at least one cost row for each twin
        # in both arms. All available repetitions then enter mean(log C/R).
        if st == "E":
            if {r["twin"] for r in ar} < {1, 2} or {r["twin"] for r in ur} < {1, 2}:
                continue
        d = float(np.mean([math.log(r[metric]) for r in ar]) - np.mean([math.log(r[metric]) for r in ur]))
        by_gen[gen][world] = d
    return by_gen


def p7_stat(contrib: dict[str, dict[str, float]], transform: str = "identity",
            seed: int = 3500, B: int = 10000) -> dict[str, Any]:
    observed_n = sum(len(contrib.get(g, {})) for g in GENERATORS)
    missing = [g for g in GENERATORS if not contrib.get(g)]
    if missing:
        return {"est": None, "lo": None, "hi": None, "n": observed_n,
                "status": "missing_generator_strata", "missing_generators": missing,
                "n_by_generator": {g: len(contrib.get(g, {})) for g in GENERATORS}}
    # Stable world ordering is required because every bootstrap draw is seeded.
    vals = {g: np.asarray([contrib[g][world] for world in sorted(contrib[g])], dtype=np.float64)
            for g in GENERATORS}
    theta = float(np.mean([float(np.mean(vals[g])) for g in GENERATORS]))
    rng = np.random.default_rng(seed)
    sums = np.zeros(B, dtype=np.float64)
    for g in GENERATORS:
        a = vals[g]
        ix = rng.integers(0, len(a), size=(B, len(a)))
        sums += a[ix].mean(axis=1) / 3.0
    if transform == "ratio":
        est = math.exp(theta)
        lo = math.exp(float(np.quantile(sums, 0.025, method="linear")))
        hi = math.exp(float(np.quantile(sums, 0.975, method="linear")))
    elif transform == "pp":
        est = 100.0 * theta
        lo = 100.0 * float(np.quantile(sums, 0.025, method="linear"))
        hi = 100.0 * float(np.quantile(sums, 0.975, method="linear"))
    else:
        est = theta
        lo = float(np.quantile(sums, 0.025, method="linear"))
        hi = float(np.quantile(sums, 0.975, method="linear"))
    return {"est": est, "lo": lo, "hi": hi, "n": observed_n,
            "status": "ok", "n_by_generator": {g: len(vals[g]) for g in GENERATORS}}


def merge_failure_diff(arm_values: dict[str, dict[str, float]],
                       u_values: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {g: {} for g in GENERATORS}
    for g in GENERATORS:
        for world in sorted(set(arm_values.get(g, {})) & set(u_values.get(g, {}))):
            out[g][world] = float(arm_values[g][world] - u_values[g][world])
    return out


def complete_stratum_worlds(world_index: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]],
                             arm: str, stratum: str, metric: str | None = None) -> dict[str, Any]:
    by_gen = {g: set() for g in GENERATORS}
    for (g, st, world), rs in world_index.get(arm, {}).items():
        if st != stratum:
            continue
        eligible = [r for r in rs if (r["accuracy_ok"] if metric is None else
                                     r["cost_ok"] and r.get(metric) is not None)]
        if st == "E":
            if {r["twin"] for r in eligible} >= {1, 2}:
                by_gen[g].add(world)
        elif eligible:
            by_gen[g].add(world)
    return {"n_by_generator": {g: len(by_gen[g]) for g in GENERATORS},
            "worlds_by_generator": {g: sorted(by_gen[g]) for g in GENERATORS}}


def seed_audit(tasks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_world: dict[tuple[str, str], set[Any]] = defaultdict(set)
    with_seed = 0
    for t in tasks.values():
        m = t.get("meta") or {}
        seed = m.get("seed")
        if seed is not None:
            with_seed += 1
            g = str(m.get("generator", ""))
            w = str(t.get("doc", ""))
            by_world[(g, w)].add(seed)
    mismatches = [{"generator": g, "world": w, "seeds": sorted(map(str, seeds))}
                  for (g, w), seeds in by_world.items() if len(seeds) > 1]
    return {"task_rows_with_generation_seed": with_seed,
            "task_rows_without_generation_seed": len(tasks) - with_seed,
            "world_seed_disagreements": mismatches,
            "serving_sampling_seed_persisted_in_rows": False}


CHECK_PREFIX_RE = re.compile(r"(?im)^\s*CHECK\s*:")
CHECK_LINE_RE = re.compile(r"(?im)^\s*CHECK\s*:\s*(yes|no)\b")


def final_channel_text(row: dict[str, Any]) -> str:
    text = str(row.get("text") or "")
    # gpt-oss stores the final message with explicit channel markers. Olmo
    # stores its final answer after </think> without a channel marker.
    final_marker = "<|channel|>final<|message|>"
    if final_marker in text:
        text = text.rsplit(final_marker, 1)[1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def grade_check_lines(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        final_text = final_channel_text(rec["row"])
        valid_values = [m.group(1).lower() for m in CHECK_LINE_RE.finditer(final_text)]
        prefix_count = len(list(CHECK_PREFIX_RE.finditer(final_text)))
        rec["check_values"] = valid_values
        rec["check"] = valid_values[0] if valid_values else None
        rec["check_prefix_count"] = prefix_count
        rec["check_malformed_count"] = max(0, prefix_count - len(valid_values))
        expected = "yes" if rec["stratum"] == "E" else "no"
        rec["check_agrees"] = (rec["check"] == expected) if rec["check"] is not None else None
        arm = str(rec["arm"])
        q = by_arm[arm]
        q["rows"] += 1
        q["eligible_rows"] += int(rec["accuracy_ok"])
        q["final_channel_check_present"] += int(rec["check"] is not None)
        q["missing_final_channel_check"] += int(rec["check"] is None)
        q["malformed_check_prefixes"] += rec["check_malformed_count"]
        q["multiple_check_lines"] += int(len(valid_values) > 1)
        if rec["accuracy_ok"]:
            q["eligible_check_present"] += int(rec["check"] is not None)
            q["eligible_missing_check"] += int(rec["check"] is None)
            if rec["check"] is not None:
                q["eligible_check_agreement"] += int(rec["check_agrees"])
                q["eligible_check_disagreement"] += int(not rec["check_agrees"])
    return {arm: dict(sorted(counts.items())) for arm, counts in sorted(by_arm.items())}


def check_contrib(world_index: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]],
                  arm: str, measure: str, stratum: str | None = None) -> dict[str, dict[str, float]]:
    by_gen: dict[str, dict[str, float]] = {g: {} for g in GENERATORS}
    for (gen, st, world), rs in world_index.get(arm, {}).items():
        if stratum is not None and st != stratum:
            continue
        valid = [r for r in rs if r["accuracy_ok"]]
        if not valid:
            continue
        cluster = f"{st}:{world}"
        if measure == "present":
            by_gen[gen][cluster] = float(np.mean([r["check"] is not None for r in valid]))
        elif measure == "agreement_all":
            by_gen[gen][cluster] = float(np.mean([bool(r["check_agrees"]) for r in valid]))
        elif measure == "agreement_present":
            with_check = [r for r in valid if r["check"] is not None]
            if with_check:
                by_gen[gen][cluster] = float(np.mean([bool(r["check_agrees"]) for r in with_check]))
        else:
            raise ValueError(f"unknown CHECK measure: {measure}")
    return by_gen


def run_r2b_model(model_key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model_label, cap = MODEL_DIRS[model_key]
    input_model = MODEL_INPUTS[model_key]
    full_task_path = ROOT / "analysis" / "reb_r2" / "tasks" / "r2B_amend1.jsonl"
    tasks, task_audit = load_tasks([full_task_path])
    expected_full, _ = load_tasks([full_task_path])
    if model_key == "anchor":
        new_path = ROOT / "analysis" / "reb_r2" / "out" / "open_qwen_B" / "rows.jsonl"
    else:
        new_path = ROOT / "analysis" / "reb_r2" / "out" / f"out_{input_model}_B" / "rows.jsonl"
    new_records, new_audit = load_run(new_path, model_key, cap, tasks, set(expected_full), "r2b",
                                      range(EXPECTED_R2B_NEW_REPS))
    new_audit["task_audit"] = task_audit
    new_audit["canonical_expected_task_count"] = len(expected_full)
    new_audit["canonical_expected_by_arm"] = dict(Counter(
        str((t.get("meta") or {}).get("arm", "")) for t in expected_full.values()
    ))
    new_audit["generation_seed_audit"] = seed_audit(expected_full)
    xrun_path = ROOT / "analysis" / "reb_r2" / "xrun" / f"legs_{input_model}.jsonl"
    xrun_rows, xrun_bad = read_jsonl(xrun_path)
    # Each xrun row embeds enough frozen task metadata to grade and identify it.
    xrun_tasks = {r.get("key"): r for r in xrun_rows if isinstance(r.get("key"), str)}
    xrun_reps = range(1) if model_key == "anchor" else range(EXPECTED_XRUN_REPS)
    xrun_records, xrun_audit = load_run(xrun_path, model_key, cap, xrun_tasks, set(xrun_tasks), "xrun",
                                         xrun_reps)
    xrun_audit["malformed_json"] = xrun_bad
    xrun_audit["expected_xrun_reps_by_pin"] = len(xrun_reps)
    xrun_audit["observed_reps_by_arm"] = {
        arm: sorted({r["rep"] for r in xrun_records if r["arm"] == arm}) for arm in ("U", "ET-3")
    }
    for rec in xrun_records + new_records:
        grade_r2b(rec)
    all_records = new_records + [r for r in xrun_records if r["arm"] in ("U", "ET-3")]
    world_index = build_world_index(all_records, R2B_ARMS)
    estimates: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {
        "model": model_label, "model_key": model_key, "part": "R2B",
        "new_rows_file": str(new_path.relative_to(ROOT)), "xrun_file": str(xrun_path.relative_to(ROOT)),
        "new_rows": new_audit, "xrun_rows": xrun_audit,
        "per_arm_world_coverage": {},
        "estimand_population_rule": "P7 target requires observed paired worlds in all G1/G2/G3; missing-stratum target estimates are null with observed n retained",
        "cost_rule": "per world, mean row-level ln(C/R) across all available reps for arm minus corresponding cross-run U; E requires both twins in both arms",
        "failure_rule": "within each rep, an E world fails if either twin is wrong; average available complete rep-worlds within each world",
        "reference_labels": {"U": "cross-run", "ET-3": "cross-run"},
    }
    for arm in R2B_ARMS:
        for stratum in ("E", "N"):
            coverage["per_arm_world_coverage"].setdefault(arm, {})[stratum] = complete_stratum_worlds(world_index, arm, stratum)
    fail_by_arm = {arm: failure_contrib(world_index, arm) for arm in R2B_ARMS}
    abst_by_arm = {arm: abstention_contrib(world_index, arm) for arm in R2B_ARMS}

    # Failure rate for each arm; difference rows use the paired, same-world arm-U contributions.
    for arm in R2B_ARMS:
        rate = p7_stat(fail_by_arm[arm], "identity")
        estimates.append(make_estimate(model_label, "R2B", arm, "settleable_failure", "share", rate,
                                       reference="cross-run" if arm in ("U", "ET-3") else "within-run"))
        if arm != "U":
            diff = merge_failure_diff(fail_by_arm[arm], fail_by_arm["U"])
            result = p7_stat(diff, "pp")
            estimates.append(make_estimate(model_label, "R2B", arm, "settleable_failure_vs_U", "pp", result,
                                           reference="U_cross-run"))
    # Per-arm P6 cost ratios versus U, with P7 world-cluster bootstrap.
    for arm in R2B_ARMS:
        if arm == "U":
            continue
        for stratum, estimand in (("E", "settleable_cost_vs_U"), ("N", "unsettleable_cost_vs_U")):
            for metric in ("C", "R"):
                contribution = cost_contrib(world_index, arm, "U", stratum, metric)
                result = p7_stat(contribution, "ratio")
                zeros = undefined_zero_cost_rows(all_records, {arm, "U"}, metric)
                if result["est"] is None and zeros:
                    result["status"] = "undefined_zero_cost"
                    result["undefined_zero_cost_rows"] = zeros
                    result["reason"] = "row-level log token cost is undefined at zero; no pseudocount was used"
                estimates.append(make_estimate(model_label, "R2B", arm, estimand, metric, result,
                                               reference="U_cross-run"))
    for arm in R2B_ARMS:
        result = p7_stat(abst_by_arm[arm], "identity")
        estimates.append(make_estimate(model_label, "R2B", arm, "unsettleable_abstention_share", "share", result,
                                       reference="cross-run" if arm in ("U", "ET-3") else "within-run"))

    # Row coverage summaries include observed twin completeness and generator strata.
    expected_by_arm = {a: 750 for a in ("BR", "BB", "BC", "BA", "BO")}
    for arm in expected_by_arm:
        actual = [r for r in new_records if r["arm"] == arm]
        coverage["per_arm_row_coverage"] = coverage.get("per_arm_row_coverage", {})
        coverage["per_arm_row_coverage"][arm] = {
            "expected_items": expected_by_arm[arm], "observed_items": len(actual),
            "world_items_by_generator_stratum": {
                f"{g}_{st}": sum(1 for r in actual if r["gen"] == g and r["stratum"] == st)
                for g in GENERATORS for st in ("E", "N")
            },
            "worlds_with_both_E_twins": {
                g: sum(1 for (gg, st, w), rs in world_index[arm].items()
                       if gg == g and st == "E" and {r["twin"] for r in rs} >= {1, 2})
                for g in GENERATORS
            },
        }
    # Count distinct rep coverage for U/ET references and the Qwen missing-repeat issue.
    coverage["xrun_rep_count_by_arm"] = {
        arm: {str(rep): count for rep, count in sorted(Counter(
            r["rep"] for r in xrun_records if r["arm"] == arm
        ).items())}
        for arm in ("U", "ET-3")
    }
    coverage["generation_seed_audit"] = seed_audit(expected_full)
    return estimates, coverage


def run_r2c_model(model_key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if model_key not in ("20b", "olmo"):
        raise ValueError(f"R2C is specified only for 20b and Olmo; got {model_key}")
    model_label, cap = MODEL_DIRS[model_key]
    task_path = ROOT / "analysis" / "reb_r2" / "tasks" / (
        "r2C_olmo.jsonl" if model_key == "olmo" else "r2C_20b_EC.jsonl"
    )
    tasks, task_audit = load_tasks([task_path])
    if model_key == "olmo":
        new_paths = [
            ROOT / "analysis" / "reb_r2" / "out" / "olmo_C_raw" / name / "rows.jsonl"
            for name in ("out_olmo_C", "out_olmo_C_s0", "out_olmo_C_s1", "out_olmo_C_s2", "out_olmo_C_s3")
        ]
    else:
        new_paths = [ROOT / "analysis" / "reb_r2" / "out" / "out_20b_C" / "rows.jsonl"]
    new_records, new_audit = load_run(new_paths, model_key, cap, tasks, set(tasks), "r2c", range(1))
    new_audit["task_audit"] = task_audit
    new_audit["expected_task_count"] = len(tasks)
    new_audit["expected_arms"] = dict(Counter(str((t.get("meta") or {}).get("arm", "")) for t in tasks.values()))

    xrun_records: list[dict[str, Any]] = []
    xrun_audit: dict[str, Any] | None = None
    if model_key == "20b":
        xrun_path = ROOT / "analysis" / "reb_r2" / "xrun" / "legs_20b.jsonl"
        raw_xrun, bad = read_jsonl(xrun_path)
        xrun_tasks = {r.get("key"): r for r in raw_xrun if isinstance(r.get("key"), str)}
        xrun_records, xrun_audit = load_run(xrun_path, model_key, cap, xrun_tasks, set(xrun_tasks),
                                             "xrun", range(EXPECTED_XRUN_REPS))
        xrun_audit["malformed_json"] = bad
        xrun_audit["reference_arms_selected"] = ["U", "ET-3"]
        xrun_records = [r for r in xrun_records if r["arm"] in ("U", "ET-3")]
        for rec in xrun_records:
            if rec["arm"] == "ET-3":
                rec["arm"] = "ET"

    for rec in xrun_records + new_records:
        grade_r2b(rec)
    check_audit = grade_check_lines(new_records)
    all_records = xrun_records + new_records
    world_index = build_world_index(all_records, R2C_ARMS)
    estimates: list[dict[str, Any]] = []
    reference = "cross-run" if model_key == "20b" else "within-run"

    fail_by_arm = {arm: failure_contrib(world_index, arm) for arm in R2C_ARMS}
    abst_by_arm = {arm: abstention_contrib(world_index, arm) for arm in R2C_ARMS}
    for arm in R2C_ARMS:
        estimates.append(make_estimate(
            model_label, "R2C", arm, "settleable_failure", "share",
            p7_stat(fail_by_arm[arm], "identity"),
            reference=reference if arm in ("U", "ET") else "within-run",
            displayed_arm=("ET-3" if model_key == "20b" and arm == "ET" else
                           "ET-1" if model_key == "olmo" and arm == "ET" else arm),
        ))
        if arm != "U":
            estimates.append(make_estimate(
                model_label, "R2C", arm, "settleable_failure_vs_U", "pp",
                p7_stat(merge_failure_diff(fail_by_arm[arm], fail_by_arm["U"]), "pp"),
                reference="U_cross-run" if model_key == "20b" else "U_within-run",
            ))
            estimates.append(make_estimate(
                model_label, "R2C", arm, "settleable_cost_vs_U", "C",
                p7_stat(cost_contrib(world_index, arm, "U", "E", "C"), "ratio"),
                reference="U_cross-run" if model_key == "20b" else "U_within-run",
            ))
            estimates.append(make_estimate(
                model_label, "R2C", arm, "settleable_cost_vs_U", "R",
                p7_stat(cost_contrib(world_index, arm, "U", "E", "R"), "ratio"),
                reference="U_cross-run" if model_key == "20b" else "U_within-run",
            ))
            estimates.append(make_estimate(
                model_label, "R2C", arm, "unsettleable_cost_vs_U", "C",
                p7_stat(cost_contrib(world_index, arm, "U", "N", "C"), "ratio"),
                reference="U_cross-run" if model_key == "20b" else "U_within-run",
            ))
            estimates.append(make_estimate(
                model_label, "R2C", arm, "unsettleable_cost_vs_U", "R",
                p7_stat(cost_contrib(world_index, arm, "U", "N", "R"), "ratio"),
                reference="U_cross-run" if model_key == "20b" else "U_within-run",
            ))
        estimates.append(make_estimate(
            model_label, "R2C", arm, "unsettleable_abstention_share", "share",
            p7_stat(abst_by_arm[arm], "identity"),
            reference=reference if arm in ("U", "ET") else "within-run",
        ))

    # The design's headline check-step comparisons are EC against both U and ET.
    for baseline in ("U", "ET"):
        estimates.append(make_estimate(
            model_label, "R2C", "EC", f"settleable_failure_vs_{baseline}", "pp",
            p7_stat(merge_failure_diff(fail_by_arm["EC"], fail_by_arm[baseline]), "pp"),
            reference=f"{baseline}_{'cross-run' if model_key == '20b' else 'within-run'}",
        ))
    for measure, estimand in (
        ("present", "check_line_present_share"),
        ("agreement_present", "check_label_agreement_present"),
        ("agreement_all", "check_label_agreement_all_valid"),
    ):
        estimates.append(make_estimate(
            model_label, "R2C", "EC", estimand, "share",
            p7_stat(check_contrib(world_index, "EC", measure), "identity"),
        ))
    for stratum, suffix in (("E", "settleable"), ("N", "unsettleable")):
        estimates.append(make_estimate(
            model_label, "R2C", "EC", f"check_label_agreement_{suffix}", "share",
            p7_stat(check_contrib(world_index, "EC", "agreement_present", stratum), "identity"),
        ))

    coverage: dict[str, Any] = {
        "model": model_label, "model_key": model_key, "part": "R2C",
        "task_file": str(task_path.relative_to(ROOT)),
        "new_rows": new_audit, "xrun_rows": xrun_audit,
        "check_audit_by_arm": check_audit,
        "reference_rule": (
            "U and ET-3 cross-run from the transfer-test xrun rows; ET-1 is absent"
            if model_key == "20b" else "U and ET-1 are within-run"
        ),
        "failure_rule": "E world fails within a rep if either twin is wrong; average complete rep-worlds, then equal generator mean",
        "cost_rule": "per world mean(row-level ln C/R) for arm minus U; E requires both twins in each arm",
        "check_rule": "parse the first standalone CHECK: yes/no line in gpt-oss's explicit final channel or Olmo's post-</think> tail; missing lines lower all-valid agreement and are separately counted",
        "per_arm_world_coverage": {
            arm: {stratum: complete_stratum_worlds(world_index, arm, stratum)
                  for stratum in ("E", "N")}
            for arm in R2C_ARMS
        },
    }
    return estimates, coverage


def main() -> None:
    all_r1: list[dict[str, Any]] = []
    r1_coverage: list[dict[str, Any]] = []
    for model in ("anchor", "20b", "120b"):
        for setting in ("S5", "S3", "ST"):
            estimates, cov = run_r1_model_setting(model, setting)
            all_r1.extend(estimates)
            r1_coverage.append(cov)
    all_r2: list[dict[str, Any]] = []
    r2a_coverage: list[dict[str, Any]] = []
    r2b_coverage: list[dict[str, Any]] = []
    r2c_coverage: list[dict[str, Any]] = []
    for model in ("anchor", "20b", "120b"):
        est, cov = run_r2a_model(model)
        all_r2.extend(est)
        r2a_coverage.append(cov)
        est, cov = run_r2b_model(model)
        all_r2.extend(est)
        r2b_coverage.append(cov)
    for model in ("20b", "olmo"):
        est, cov = run_r2c_model(model)
        all_r2.extend(est)
        r2c_coverage.append(cov)

    r1_doc = {
        "method": {
            "cost_unit": "y=ln(mean row cost within each article-arm); pairwise exp(mean article y differences), t interval df n-1",
            "cost_metrics": ["C=completion_tokens", "R=reasoning_tokens"],
            "pair_gate": "each article-arm needs >=6 of 8 valid integer-C, think-closed reps for cost pairs; capped reps may satisfy this cost-pair gate, but are excluded from accuracy/share denominators",
            "share_estimands": "mean article shares over articles with at least one uncapped, closed, integer-token response; 2,000 article bootstrap replicates, seed 7100, percentile interval; pinned P4 seed 7100 overrides the R1 spec's seed 5199",
            "AG": "the explicit agreeing-control task arm AG in each setting",
            "grader": "tx.legn_class with the frozen leg-N/HF1/HF2/X3 grader chain",
        },
        "coverage": r1_coverage,
        "estimates": all_r1,
    }
    r2_doc = {
        "method": {
            "part_A_cost_unit": "y=ln(mean row cost within article-arm); every arm/V0 and arm/AG paired exp mean with t interval df n-1",
            "part_B_cost": "per world mean(row-level ln C/R) arm minus U over all available reps; E requires both twins in each arm; exponentiate equal generator mean",
            "part_B_failure": "E world fails within a rep if either twin is incorrect by frozen legs grader; average complete rep-worlds, then equal generator mean",
            "part_B_abstention": "N world share over valid rows; CONFLICT and explicit or Markdown-bold UNSURE are abstentions",
            "bootstrap": "P7 stratified world-cluster bootstrap, 10,000 resamples, seed 3500, resample within G1/G2/G3, equal generator means; paired differences/costs resample the world contribution",
            "references": "Part B U and ET-3 are cross-run xrun references; Part B new runs contain BR/BB/BC/BA/BO only. Part C Olmo U/ET-1/EC are within-run; GPT-oss-20b EC is compared to cross-run U/ET-3.",
            "part_C_check": "CHECK line present share uses the first standalone CHECK: yes/no in gpt-oss's explicit final channel or Olmo's post-</think> tail; report world-cluster agreement conditional on a parseable line and all-valid-row agreement with missing lines counted incorrect",
            "zero_cost_rule": "no pseudocounts; if a token mean or P6 row-level token count is zero, its logarithmic estimate is undefined and is left out of that comparison",
            "grader": "designated LEGS path bd.grade_qd(..., frozen=True) -> tx.qd_class; HF1/HF2 clean GPT rows, intentionally skips X3; correctness compared to task gold",
        },
        "coverage": {"part_A": r2a_coverage, "part_B": r2b_coverage, "part_C": r2c_coverage},
        "estimates": all_r2,
    }
    r1_serialized = json.dumps(r1_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    r2_serialized = json.dumps(r2_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (HERE / "r1_B_v2.json").write_text(r1_serialized, encoding="utf-8")
    (HERE / "r2_B_final.json").write_text(r2_serialized, encoding="utf-8")
    csv_path = HERE / "estimates_B_final.csv"
    columns = ("model", "part", "setting_or_arm", "estimand", "metric", "est", "lo", "hi", "n")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in all_r1 + all_r2:
            writer.writerow({k: row.get(k) for k in columns})
    print(json.dumps({
        "r1_estimates": len(all_r1), "r2_estimates": len(all_r2),
        "csv_rows": len(all_r1) + len(all_r2),
        "outputs": [str((HERE / "derive_B_final.py").relative_to(ROOT)),
                    str((HERE / "r1_B_v2.json").relative_to(ROOT)),
                    str((HERE / "r2_B_final.json").relative_to(ROOT)),
                    str(csv_path.relative_to(ROOT))],
    }, indent=2))


if __name__ == "__main__":
    main()
