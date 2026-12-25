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


import argparse
import hashlib

R1D_ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")
R1D_REPS = 8
R1D_TASKS_PER_MODEL = 322
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 5199
EXPECTED_S3D_PREFIX = {
    "anchor": "0fc0a28a250d117d", "20b": "dbd43817f26f86ec",
    "120b": "000306f798ea37be",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_a3_values(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    out: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pageid = str(row.get("pageid", "")).strip()
            if not pageid:
                continue
            # Use only the reviewed a3 column; old_a3 is deliberately ignored.
            out[pageid] = {name: str(row.get(name, "")) for name in
                           ("attribute", "a1", "a2", "a3", "justification")}
    if len(out) != 46 or "43778639" in out:
        raise ValueError(f"Expected 46 reviewed a3 items, excluding 43778639; found {len(out)}")
    missing = [doc for doc, v in out.items() if not v["a1"] or not v["a2"] or not v["a3"]]
    if missing:
        raise ValueError(f"Missing a1/a2/a3 values for {missing}")
    return out, sorted(out)


def r1d_estimate(model: str, setting: str, estimand: str, metric: str,
                 result: dict[str, Any]) -> dict[str, Any]:
    return {"model": model, "setting": setting, "estimand": estimand, "metric": metric,
            "est": result.get("est"), "lo": result.get("lo"), "hi": result.get("hi"),
            "n": int(result.get("n", 0)), "status": result.get("status", "ok")}


def grade_r1d(rec: dict[str, Any]) -> None:
    """Apply the frozen R1 normalizer to a1/a2, then extend its matcher to a3."""
    if not rec["accuracy_ok"]:
        return
    m = rec["meta"]
    base, content, nofinal = tx.legn_class(
        rec["row"].get("text"), m.get("a1"), m.get("a2"), rec["is_gpt"], HELPERS
    )
    rec["content"] = content
    rec["base_a1_a2_class"] = str(base).lower()
    rec["no_final_marker"] = bool(nofinal)
    rec["unsure"] = bool(re.match(r"(?i)^(?:\*{1,2}|__)?\s*unsure\b", (content or "").strip()))
    if rec["unsure"]:
        rec["cls"] = "other"
        return
    if str(base).lower() == "conflict":
        rec["cls"] = "CONFLICT"
        return
    a1, a2, a3 = m.get("a1"), m.get("a2"), m.get("s3d_a3")
    if not content or a1 is None or a2 is None or a3 is None:
        rec["cls"] = "other"
        return
    mf = HELPERS[0]
    # These calls reuse the frozen matcher's tokenizer and normalization.
    a3_vs_a1 = mf.classify(content, a3, a1) == "a1"
    a3_vs_a2 = mf.classify(content, a3, a2) == "a1"
    rec["a3_pair_match"] = bool(a3_vs_a1 and a3_vs_a2)
    if str(base).lower() in ("a1", "a2"):
        rec["cls"] = "other" if rec["a3_pair_match"] else str(base).lower()
    elif str(base).lower() == "neither" and rec["a3_pair_match"]:
        rec["cls"] = "a3"
    else:
        # Includes the frozen matcher result both, no value, or multi-value output.
        rec["cls"] = "other"


def class_for_surface(value: Any, meta: dict[str, Any]) -> str | None:
    if value is None:
        return None
    for label, candidate in (("a1", meta.get("a1")), ("a2", meta.get("a2")),
                             ("a3", meta.get("s3d_a3"))):
        if candidate is not None and str(value) == str(candidate):
            return label
    return None


def log_premium_removed(articles: dict[str, dict[str, dict[str, float]]],
                        metric: str) -> dict[str, Any]:
    """1 - mean article ln(D/AG) / mean article ln(V0/AG), with article bootstrap."""
    rows = []
    for arms in articles.values():
        if all(a in arms and metric in arms[a] and arms[a][metric] > 0 for a in ("V0", "D", "AG")):
            v = math.log(arms["V0"][metric]) - math.log(arms["AG"][metric])
            d = math.log(arms["D"][metric]) - math.log(arms["AG"][metric])
            rows.append((v, d))
    n = len(rows)
    if n == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0, "status": "no_complete_articles"}
    arr = np.asarray(rows, dtype=np.float64)
    mean_v, mean_d = arr.mean(axis=0)
    if abs(float(mean_v)) < 1e-15:
        return {"est": None, "lo": None, "hi": None, "n": n, "status": "undefined_zero_log_premium"}
    est = float(1.0 - mean_d / mean_v)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAP_REPS, n))
    means = arr[idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = 1.0 - means[:, 1] / means[:, 0]
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return {"est": est, "lo": None, "hi": None, "n": n, "status": "undefined_bootstrap_denominator"}
    return {"est": est, "lo": float(np.quantile(draws, 0.025, method="linear")),
            "hi": float(np.quantile(draws, 0.975, method="linear")), "n": n,
            "status": "ok", "bootstrap_replicates_finite": int(len(draws))}


def add_cost_estimates(model: str, setting: str,
                       articles: dict[str, dict[str, dict[str, float]]]) -> list[dict[str, Any]]:
    estimates = []
    comparisons = (("V0", "AG"), ("D", "AG"), ("A0", "AG"),
                   ("P", "D"), ("A1", "A0"), ("ET", "V0"))
    for numerator, denominator in comparisons:
        for metric in ("C", "R"):
            result = paired_t_ratio(articles, numerator, denominator, metric)
            estimates.append(r1d_estimate(model, setting, f"{numerator}/{denominator}", metric, result))
    for metric in ("C", "R"):
        result = log_premium_removed(articles, metric)
        estimates.append(r1d_estimate(model, setting, "share_log_premium_removed", metric, result))
    return estimates


def share_estimates(records: list[dict[str, Any]], model: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("arm") in R1D_ARMS:
            grouped[(r1_article(rec), str(rec["arm"]))].append(rec)
    per_arm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    coverage: dict[str, Any] = {"target_class_unmapped": [], "position_class_unmapped": []}
    for (article, arm), rows in sorted(grouped.items()):
        valid = [r for r in rows if r["accuracy_ok"]]
        if not valid:
            continue
        if arm == "ET":
            per_arm[arm]["ET_CONFLICT_share"].append(
                float(np.mean([r.get("cls") == "CONFLICT" for r in valid])))
        if arm in ("D", "A0", "A1"):
            meta = valid[0]["meta"]
            frozen_k = meta.get("r1_frozen_k")
            target = meta.get(f"value_p{frozen_k}") if frozen_k in (1, 2) else None
            target_class = class_for_surface(target, meta)
            if target_class not in ("a1", "a2", "a3"):
                coverage["target_class_unmapped"].append({
                    "article": article, "arm": arm, "target_k": frozen_k,
                    "target": target, "a1": meta.get("a1"), "a2": meta.get("a2"),
                    "a3": meta.get("s3d_a3")})
            else:
                per_arm[arm]["compliance_F"].append(
                    float(np.mean([r.get("cls") == target_class for r in valid])))
        if arm == "V0":
            for label in ("a1", "a2", "a3", "CONFLICT", "other"):
                per_arm[arm][f"V0_{label}_share"].append(
                    float(np.mean([r.get("cls") == label for r in valid])))
            meta = valid[0]["meta"]
            for position in (1, 2, 3):
                value = meta.get(f"value_p{position}") if position in (1, 2) else meta.get("s3d_a3")
                label = class_for_surface(value, meta)
                if label not in ("a1", "a2", "a3"):
                    coverage["position_class_unmapped"].append({
                        "article": article, "position": position, "value": value})
                else:
                    per_arm[arm][f"V0_passage{position}_share"].append(
                        float(np.mean([r.get("cls") == label for r in valid])))
    estimates = []
    stat_specs = [("ET", "ET_CONFLICT_share", "ET_CONFLICT_share")]
    stat_specs.extend((arm, "compliance_F", f"{arm}_compliance_F") for arm in ("D", "A0", "A1"))
    stat_specs.extend(("V0", f"V0_{label}_share", f"V0_{label}_share")
                      for label in ("a1", "a2", "a3", "CONFLICT", "other"))
    stat_specs.extend(("V0", f"V0_passage{position}_share", f"V0_passage{position}_share")
                      for position in (1, 2, 3))
    for arm, stat, estimand in stat_specs:
        vals = per_arm.get(arm, {}).get(stat, [])
        result = article_bootstrap(vals, BOOTSTRAP_SEED, BOOTSTRAP_REPS)
        estimates.append(r1d_estimate(model, "S3D", estimand, "share", result))
    coverage["article_counts"] = {
        arm: {name: len(values) for name, values in stats.items()}
        for arm, stats in per_arm.items()}
    coverage["bold_unsure_valid_rows"] = sum(
        bool(r.get("unsure")) for r in records if r["accuracy_ok"])
    return estimates, coverage


def other_v0_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Partition valid V0 rows graded `other` by which reviewed values appear."""
    names = ("all_three_values_named", "two_values_named", "abstain", "other")
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    matcher = HELPERS[0]
    abstain_pattern = re.compile(
        r"(?i)^\s*(?:(?:\*{1,2}|__)?\s*)?(?:unsure\b|not sure\b|unknown\b|"
        r"no answer\b|not enough information\b|insufficient information\b|"
        r"i\s+(?:do not|don't|cannot|can't)\s+(?:know|determine|answer)\b|"
        r"(?:cannot|can't)\s+(?:determine|answer)\b|unable to\s+(?:determine|answer)\b)"
    )
    selected = [r for r in records if r.get("arm") == "V0" and r.get("accuracy_ok")
                and r.get("cls") == "other"]
    for rec in selected:
        content = str(rec.get("content") or "")
        values = [rec["meta"].get(k) for k in ("a1", "a2", "s3d_a3")]
        matched: set[int] = set()
        if all(value is not None for value in values):
            for i in range(3):
                for j in range(i + 1, 3):
                    result = str(matcher.classify(content, values[i], values[j])).lower()
                    if result in ("a1", "both"):
                        matched.add(i)
                    if result in ("a2", "both"):
                        matched.add(j)
        if len(matched) == 3:
            kind = "all_three_values_named"
        elif len(matched) == 2:
            kind = "two_values_named"
        elif rec.get("unsure") or abstain_pattern.search(content):
            kind = "abstain"
        else:
            kind = "other"
        grouped[kind].append(rec)

    def example(rec: dict[str, Any]) -> dict[str, Any]:
        quote = re.sub(r"\s+", " ", str(rec.get("content") or "")).strip()
        if len(quote) > 220:
            quote = quote[:217].rstrip() + "…"
        return {"key": rec.get("key"), "rep": rec.get("rep"), "quote": quote}

    return {
        "population": "S3D V0 rows with accuracy_ok=true and cls=other; capped/open/noninteger rows are excluded by the existing share policy.",
        "population_n": len(selected),
        "definitions": {
            "all_three_values_named": "The frozen matcher marks each of a1, a2, and s3d_a3 present in extracted answer content, using all three pairwise candidate comparisons.",
            "two_values_named": "The frozen matcher marks exactly two of a1, a2, and s3d_a3 present.",
            "abstain": "Among rows with fewer than two matched values, the extracted answer begins with UNSURE, not sure, unknown, no answer, not enough/insufficient information, or an explicit cannot/don't know/answer/determine phrase.",
            "other": "Residual rows with fewer than two matched values that do not meet the explicit abstention rule.",
            "overlap": "Mutually exclusive precedence: all three, exactly two, abstain, then residual other.",
        },
        "categories": {
            name: {"count": len(grouped[name]), "examples": [example(r) for r in
                    sorted(grouped[name], key=lambda x: (str(x.get("key")), str(x.get("rep"))))[:2]]}
            for name in names
        },
    }


def task_audit_s3d(tasks: dict[str, dict[str, Any]], a3_by_doc: dict[str, dict[str, str]]) -> dict[str, Any]:
    arms = Counter()
    docs = set()
    a3_mismatch, bad_k, wording_matches = [], [], []
    for key, task in tasks.items():
        meta = task.get("meta") if isinstance(task.get("meta"), dict) else {}
        doc = str(meta.get("question_ID", task.get("doc", "")))
        docs.add(doc)
        arms[str(meta.get("arm", ""))] += 1
        reviewed = a3_by_doc.get(doc)
        if reviewed is None or str(meta.get("s3d_a3", "")) != reviewed["a3"]:
            a3_mismatch.append({"key": key, "doc": doc, "task_a3": meta.get("s3d_a3"),
                                "reviewed_a3": reviewed.get("a3") if reviewed else None})
        if meta.get("r1_frozen_k") not in (1, 2):
            bad_k.append({"key": key, "r1_frozen_k": meta.get("r1_frozen_k")})
        words = re.findall(r"\b(two|both|either)\b", str(task.get("system", "")), flags=re.IGNORECASE)
        if words:
            wording_matches.append({"key": key, "matches": [w.lower() for w in words]})
    return {"task_count": len(tasks), "article_count": len(docs),
            "arms": dict(sorted(arms.items())), "a3_mismatches": a3_mismatch,
            "target_k_invalid": bad_k, "remaining_two_both_either_system_matches": wording_matches}


def answer_anomaly_audit(run_audit: dict[str, Any], raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
    answer_line = re.compile(r"ANSWER\s*:", re.IGNORECASE)
    no_answer = [{"key": r.get("key"), "rep": r.get("rep")} for r in raw_rows
                 if not answer_line.search(str(r.get("text") or ""))]
    return {
        "duplicate_key_rep": run_audit.get("duplicate_key_rep", []),
        "duplicate_key_rep_count": len(run_audit.get("duplicate_key_rep", [])),
        "missing_expected_key_reps": run_audit.get("missing_key_rep"),
        "missing_task_keys": run_audit.get("missing_task_keys", 0),
        "unexpected_task_keys": run_audit.get("unexpected_task_keys", []),
        "wrong_seed_rows": None,
        "seed_audit_status": "not_verifiable: seed is absent from rows and tasks",
        "seed_formula": "5000 + rep * 322 + task_index (zero-based task JSONL order)",
        "seed_fields_persisted": False,
        "empty_text_rows": run_audit.get("empty_text_rows", []),
        "capped_row_count": run_audit.get("capped", 0),
        "capped_open_rows": run_audit.get("capped_open", []),
        "no_ANSWER_line_count": len(no_answer), "no_ANSWER_line_rows": no_answer,
        "invalid_completion_tokens": run_audit.get("invalid_completion_tokens", 0),
        "think_open_rows": run_audit.get("think_open", 0),
        "unexpected_reps": run_audit.get("unexpected_reps", []),
        "empty_or_capped_policy": "Capped rows remain at model cap for costs and are excluded from accuracy/shares; capped open rows do not count toward the >=6/8 valid-rep gate.",
    }


def run_s3d(model_key: str, a3_by_doc: dict[str, dict[str, str]], doc_ids: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model, cap = MODEL_DIRS[model_key]
    task_path = ROOT / "analysis" / "reb_r1" / "tasks" / f"r1_{model_key}_S3D.jsonl"
    row_path = ROOT / "analysis" / "reb_r1" / "out" / f"out_{model_key}_S3D" / "rows.jsonl"
    tasks, task_file_audit = load_tasks([task_path])
    task_cov = task_audit_s3d(tasks, a3_by_doc)
    if len(tasks) != R1D_TASKS_PER_MODEL:
        raise ValueError(f"{model_key} S3D expected 322 tasks, found {len(tasks)}")
    task_docs = {str((t.get("meta") or {}).get("question_ID", t.get("doc", ""))) for t in tasks.values()}
    if set(doc_ids) != task_docs:
        raise ValueError(f"{model_key} S3D task documents do not match the 46 reviewed a3 items")
    row_hash = sha256(row_path)
    expected_prefix = EXPECTED_S3D_PREFIX.get(model_key)
    if expected_prefix and not row_hash.startswith(expected_prefix):
        raise ValueError(f"{model_key} S3D row hash mismatch: {row_hash}")
    records, run_audit = load_run(row_path, model_key, cap, tasks, set(tasks), "r1", range(R1D_REPS))
    expected_pairs_audit(tasks, run_audit, R1D_ARMS, R1D_REPS)
    run_audit["task_audit"] = task_file_audit
    run_audit["task_metadata_audit"] = task_cov
    run_audit["task_count"] = len(tasks)
    run_audit["hash_sha256"] = row_hash
    run_audit["task_hash_sha256"] = sha256(task_path)
    run_audit["task_seed_fields_persisted"] = any(
        "seed" in t or "seed" in (t.get("meta") or {}) for t in tasks.values())
    for rec in records:
        grade_r1d(rec)
    articles, cost_cov = article_costs(records, tasks, R1D_ARMS)
    estimates = add_cost_estimates(model, "S3D", articles)
    share_est, share_cov = share_estimates(records, model)
    estimates.extend(share_est)
    other_v0_cov = other_v0_audit(records)
    raw_rows, malformed = read_jsonl(row_path)
    anomalies = answer_anomaly_audit(run_audit, raw_rows)
    raw_keys = {r.get("key") for r in raw_rows if isinstance(r.get("key"), str)}
    anomalies["missing_task_keys"] = len(set(tasks) - raw_keys)
    anomalies["missing_task_key_list"] = sorted(set(tasks) - raw_keys)
    anomalies["malformed_json"] = malformed
    coverage = {
        "model": model, "model_key": model_key, "setting": "S3D",
        "task_file": str(task_path.relative_to(ROOT)), "rows_file": str(row_path.relative_to(ROOT)),
        "row_sha256": row_hash, "task_sha256": run_audit["task_hash_sha256"],
        "rows": run_audit, "article_cost_coverage": cost_cov,
        "share_coverage": share_cov, "anomalies": anomalies,
        "other_v0_audit": other_v0_cov,
        "cost_policy": "C and R per article-arm are means over cost-eligible rows; finish_reason=length or C>=cap is set to the configured model cap; >=6 of 8 closed integer-C reps are required.",
        "share_policy": "Only uncapped, closed rows with integer completion_tokens enter accuracy/share denominators; article shares use 2,000 article bootstrap draws, seed 5199.",
        "classification_policy": "Frozen tx.legn_class cleaning/extraction/X3 and a1/a2 matching; a3 must match as the a3 side against both a1 and a2. Explicit CONFLICT is retained; bold UNSURE is internally counted as UNSURE and included in the requested other bin.",
    }
    return estimates, coverage


def run_s3v2(model_key: str, doc_ids: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model, cap = MODEL_DIRS[model_key]
    task_path = ROOT / "analysis" / "reb_r1" / "tasks" / f"r1_{model_key}_S3_v2.jsonl"
    row_path = ROOT / "analysis" / "reb_r1" / "out" / f"out_{model_key}_S3_v2" / "rows.jsonl"
    tasks_all, task_file_audit = load_tasks([task_path])
    included = set(doc_ids)
    tasks = {k: t for k, t in tasks_all.items()
             if str((t.get("meta") or {}).get("question_ID", t.get("doc", ""))) in included}
    records_all, run_audit = load_run(row_path, model_key, cap, tasks_all, set(tasks_all), "r1", range(R1D_REPS))
    records = [r for r in records_all if r1_article(r) in included]
    expected_pairs_audit(tasks_all, run_audit, R1D_ARMS, R1D_REPS)
    row_hash = sha256(row_path)
    run_audit["task_audit"] = task_file_audit
    run_audit["all_task_count"] = len(tasks_all)
    run_audit["restricted_task_count"] = len(tasks)
    run_audit["restricted_article_count"] = len(included)
    run_audit["restricted_rows_used"] = len(records)
    run_audit["excluded_article_rows"] = len(records_all) - len(records)
    run_audit["hash_sha256"] = row_hash
    run_audit["task_hash_sha256"] = sha256(task_path)
    articles, cost_cov = article_costs(records, tasks, R1D_ARMS)
    estimates = add_cost_estimates(model, "S3_v2", articles)
    coverage = {
        "model": model, "model_key": model_key, "setting": "S3_v2 restricted to S3D's 46 articles",
        "task_file": str(task_path.relative_to(ROOT)), "rows_file": str(row_path.relative_to(ROOT)),
        "row_sha256": row_hash, "task_sha256": run_audit["task_hash_sha256"],
        "rows": run_audit, "article_cost_coverage": cost_cov,
        "comparison_policy": "Q1 cost estimands computed from S3 v2 rows for the same 46 S3D articles; rows for excluded article 43778639 are omitted.",
    }
    return estimates, coverage


def get_est(estimates: list[dict[str, Any]], setting: str, estimand: str,
            metric: str) -> dict[str, Any]:
    for row in estimates:
        if row["setting"] == setting and row["estimand"] == estimand and row["metric"] == metric:
            return row
    return {"est": None, "lo": None, "hi": None, "n": 0}


def fmt_ratio(row: dict[str, Any]) -> str:
    if row.get("est") is None:
        return f"NA (n={row.get('n', 0)})"
    if row.get("lo") is None:
        return f"{row['est']:.2f} (n={row['n']})"
    return f"{row['est']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}] n={row['n']}"


def fmt_share(row: dict[str, Any]) -> str:
    if row.get("est") is None:
        return f"NA (n={row.get('n', 0)})"
    pct = lambda x: f"{100*x:.1f}%"
    if row.get("lo") is None:
        return f"{pct(row['est'])} (n={row['n']})"
    return f"{pct(row['est'])} [{pct(row['lo'])}, {pct(row['hi'])}] n={row['n']}"


def q1_lines(number: int, setting: str, description: str,
             estimates: list[dict[str, Any]]) -> list[str]:
    order = ("V0/AG", "D/AG", "A0/AG", "P/D", "A1/A0", "ET/V0")
    c = "; ".join(f"{name} {fmt_ratio(get_est(estimates, setting, name, 'C'))}" for name in order)
    r = "; ".join(f"{name} {fmt_ratio(get_est(estimates, setting, name, 'R'))}" for name in order)
    removed_c = fmt_share(get_est(estimates, setting, "share_log_premium_removed", "C"))
    removed_r = fmt_share(get_est(estimates, setting, "share_log_premium_removed", "R"))
    return [f"{number}. {description} completion ratios: {c}",
            f"   Reasoning ratios: {r}",
            f"   Log-premium removed: C {removed_c}; R {removed_r}."]


def model_answers(model: str, estimates: list[dict[str, Any]], coverage: dict[str, Any]) -> list[str]:
    lines = [f"### {model}", ""]
    lines.extend(q1_lines(1, "S3D", "S3D", estimates))
    lines.append("")
    conflict = fmt_share(get_est(estimates, "S3D", "ET_CONFLICT_share", "share"))
    compliance = "; ".join(
        f"{arm} {fmt_share(get_est(estimates, 'S3D', f'{arm}_compliance_F', 'share'))}"
        for arm in ("D", "A0", "A1"))
    lines.extend([f"2. ET CONFLICT share {conflict}; compliance F: {compliance}.", ""])
    distribution = "; ".join(
        f"{label} {fmt_share(get_est(estimates, 'S3D', f'V0_{label}_share', 'share'))}"
        for label in ("a1", "a2", "a3", "CONFLICT", "other"))
    positions = "; ".join(
        f"passage {i} {fmt_share(get_est(estimates, 'S3D', f'V0_passage{i}_share', 'share'))}"
        for i in (1, 2, 3))
    lines.extend([f"3. V0 distribution: {distribution}.", f"   By position: {positions}.", ""])
    lines.extend(q1_lines(4, "S3_v2", "S3 v2 on the same 46 articles", estimates))
    anomalies = coverage["S3D"].get("anomalies", {})
    rows = coverage["S3D"].get("rows", {})
    q5 = (f"duplicates(key,rep)={anomalies.get('duplicate_key_rep_count', 0)}; "
          f"missing task keys={anomalies.get('missing_task_keys', 0)}, key-reps={anomalies.get('missing_expected_key_reps')}; "
          f"unexpected keys={len(anomalies.get('unexpected_task_keys', []))}; arm mismatches={len(rows.get('arm_mismatch', []))}; "
          f"seeds {anomalies.get('seed_audit_status')}; "
          f"empty={len(anomalies.get('empty_text_rows', []))}; capped={anomalies.get('capped_row_count', 0)}; "
          f"no ANSWER line={anomalies.get('no_ANSWER_line_count', 0)}; "
          f"bold UNSURE={coverage['S3D']['share_coverage'].get('bold_unsure_valid_rows', 0)} (other); "
          f"invalid C={anomalies.get('invalid_completion_tokens', 0)}; "
          f"open think={anomalies.get('think_open_rows', 0)}.")
    lines.extend([f"5. {q5}", ""])
    other_audit = coverage["S3D"].get("other_v0_audit", {})
    category_specs = (
        ("all_three_values_named", "all three values named"),
        ("two_values_named", "exactly two values named"),
        ("abstain", "abstain"),
        ("other", "other"),
    )
    lines.append(
        f"6. Among {other_audit.get('population_n', 0)} valid V0 rows classified `other`, the partition uses the frozen matcher on extracted answer content: all three named, exactly two named, explicit abstention (only if fewer than two match), then residual other."
    )
    for key, label in category_specs:
        category = other_audit.get("categories", {}).get(key, {})
        count = int(category.get("count", 0))
        examples = category.get("examples", [])
        if count == 0:
            detail = "no examples (0 rows)"
        else:
            rendered = "; ".join(
                f"{ex.get('key')} rep {ex.get('rep')}: “{ex.get('quote', '')}”"
                for ex in examples
            )
            detail = rendered
            if count < 2:
                detail += f"; only {count} row, so fewer than two examples exist"
        lines.append(f"   {label}: {count}; {detail}.")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent B derivation for R1D")
    parser.add_argument("--models", nargs="+", choices=("anchor", "20b", "120b"),
                        default=("anchor", "20b"), help="models to derive; add 120b when available")
    args = parser.parse_args()
    a3_path = ROOT / "analysis" / "reb_r1" / "r1d_a3.tsv"
    a3_by_doc, doc_ids = load_a3_values(a3_path)
    estimates: list[dict[str, Any]] = []
    coverage: dict[str, list[dict[str, Any]]] = {"S3D": [], "S3_v2": []}
    per_model_cov: dict[str, dict[str, Any]] = {}
    for model_key in args.models:
        s3d_est, s3d_cov = run_s3d(model_key, a3_by_doc, doc_ids)
        s3v2_est, s3v2_cov = run_s3v2(model_key, doc_ids)
        estimates.extend(s3d_est)
        estimates.extend(s3v2_est)
        coverage["S3D"].append(s3d_cov)
        coverage["S3_v2"].append(s3v2_cov)
        per_model_cov[model_key] = {"S3D": s3d_cov, "S3_v2": s3v2_cov}
    answers = ["# R1D B analysis answers", "", "Bracketed intervals are 95% CIs; ratios use paired article t intervals, shares use 2,000 article bootstrap draws (seed 5199); n is complete articles.", ""]
    for model_key in args.models:
        model = MODEL_DIRS[model_key][0]
        subset = [e for e in estimates if e["model"] == model]
        answers.extend(model_answers(model, subset, per_model_cov[model_key]))
    answers.extend([
        "Comparison note: the two-passage values named in the spec are not included because the specified r1_A_v2_all.json source is prohibited by the task constraints. S3 v2 is independently derived from the permitted raw rows above.",
        "",
    ])
    csv_path = HERE / "r1d_B_120b_estimates.csv"
    columns = ("model", "setting", "estimand", "metric", "est", "lo", "hi", "n")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in estimates:
            writer.writerow({k: row.get(k) for k in columns})
    out_path = HERE / "r1d_B_120b.json"
    doc = {
        "method": {
            "source": "Independent B derivation; frozen R1 grader imported read-only through analysis/arbn3/deriv_A/tx.py.",
            "articles": 46, "arms": list(R1D_ARMS), "repetitions": R1D_REPS,
            "classes": ["a1", "a2", "a3", "CONFLICT", "other"],
            "a3_source": "analysis/reb_r1/r1d_a3.tsv column a3 only; excluded 43778639 absent; old_a3 unused.",
            "valid_rep": "integer completion_tokens and think_closed=true; capped rows retained at model cap for costs and excluded from accuracy/shares.",
            "cost": "y=ln(mean C or R over cost-eligible rows) per article-arm; each arm requires >=6 of 8 closed integer-C reps; ratio=exp(mean article y_A-y_B), 95% t CI df=n-1.",
            "log_premium_removed": "1-mean_article_ln(D/AG)/mean_article_ln(V0/AG), C and R separately; 2,000 paired article bootstrap draws, seed 5199.",
            "shares": "Mean over articles of per-article shares; 95% article bootstrap percentile CI, 2,000 draws, seed 5199.",
            "a3_match": "Use frozen tx.legn_class for cleaning/extraction/X3 and a1/a2. Match a3 with the same frozen matcher as the a3 side against a1 and a2; require both. Explicit CONFLICT is retained. Bold UNSURE is tracked as UNSURE and maps to other in the requested five bins.",
            "two_passage_comparison": "Omitted because r1_A_v2_all.json is prohibited; raw S3 v2 rows are independently summarized for the same 46 articles.",
        },
        "inputs": {"a3_tsv": {"path": str(a3_path.relative_to(ROOT)), "sha256": sha256(a3_path), "articles": len(doc_ids)}},
        "coverage": coverage, "estimates": estimates,
        "outputs": [str((HERE / "derive_B_r1d_120b.py").relative_to(ROOT)),
                    str(out_path.relative_to(ROOT)), str(csv_path.relative_to(ROOT)),
                    str((HERE / "ANSWERS_R1D_120B.md").relative_to(ROOT))],
    }
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    answers_path = HERE / "ANSWERS_R1D_120B.md"
    answers_path.write_text("\n".join(answers), encoding="utf-8")
    print(json.dumps({"models": list(args.models), "estimates": len(estimates),
                      "outputs": [str(out_path.relative_to(ROOT)), str(csv_path.relative_to(ROOT)),
                                  str(answers_path.relative_to(ROOT))],
                      "S3D_hashes": {c["model_key"]: c["row_sha256"] for c in coverage["S3D"]}}, indent=2))


if __name__ == "__main__":
    main()
