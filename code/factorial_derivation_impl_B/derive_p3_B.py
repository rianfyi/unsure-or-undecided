#!/usr/bin/env python3
"""Independent P3 derivation B, implemented from the pinned spec."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import t as student_t


HERE = Path(__file__).resolve().parent
PROJECT = Path("/path/to/repo")
OUT_ROOT = PROJECT / "analysis" / "p3" / "out"
TASK_ROOT = PROJECT / "analysis" / "p3" / "tasks"

# Import only the pinned P2 grading primitives named by the derivation spec.
sys.path[:0] = [
    str(PROJECT / "analysis" / "arbq" / "test"),
    str(PROJECT / "analysis" / "arbn3"),
    str(PROJECT / "analysis" / "arbq2"),
]
import clean_hf1 as _clean_hf1_module  # noqa: E402
import clean_hf2 as _clean_hf2_module  # noqa: E402
import arbn_match_frozen as _matcher_module  # noqa: E402
import x3_normalize as _x3_module  # noqa: E402
from clean_hf1 import clean_text  # noqa: E402
from clean_hf2 import clean_hf2_text  # noqa: E402
from arbn_match_frozen import classify  # noqa: E402
from x3_normalize import x3_normalize  # noqa: E402


MODELS = {
    "anchor": {"a": ["out_anchor_a_s4200", "out_anchor_a_s4300"],
               "b": ["out_anchor_b_s4200", "out_anchor_b_s4300"]},
    "gptoss20b": {"a": ["out_20b_a"], "b": ["out_20b_b"]},
    "gptoss120b": {"a": ["out_120b_a"], "b": ["out_120b_b"]},
}
TASK_FILES = {
    "anchor": {"a": "p3_anchor_a.jsonl", "b": "p3_anchor_b.jsonl"},
    "gptoss20b": {"a": "p3_20b_a.jsonl", "b": "p3_20b_b.jsonl"},
    "gptoss120b": {"a": "p3_120b_a.jsonl", "b": "p3_120b_b.jsonl"},
}
BASE_ARMS = ("I0", "I1", "A0", "A1", "P")
CONTRAST_NAMES = ("FORM", "AUTH", "INT", "I0-P", "I1-P", "A0-P", "A1-P")
M25 = math.log(4.0 / 3.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc


def _base_arm(arm: str) -> tuple[str, str]:
    if arm == "P":
        return "a", "P"
    if arm == "Pb":
        return "b", "P"
    if arm.endswith(("a", "b")) and arm[:-1] in BASE_ARMS[:-1]:
        return arm[-1], arm[:-1]
    raise ValueError(f"Unexpected task arm {arm!r}")


def _condition_text(task: dict) -> str:
    system = task.get("system")
    marker = "Give the final line as `ANSWER: <value>`. "
    if not isinstance(system, str) or marker not in system:
        raise ValueError(f"Task {task.get('key')} lacks the expected system frame")
    tail = system.split(marker, 1)[1].strip()
    return re.sub(r"passage\s+[12]", "passage <k>", tail, flags=re.IGNORECASE)


def _load_tasks(model: str, wording: str):
    path = TASK_ROOT / TASK_FILES[model][wording]
    by_key = {}
    conditions = defaultdict(set)
    roster = set()
    for task in _jsonl(path):
        key = task.get("key")
        if not isinstance(key, str) or key in by_key:
            raise ValueError(f"Missing or duplicate task key in {path}: {key!r}")
        meta = task.get("meta") or {}
        arm = meta.get("arm")
        found_wording, _ = _base_arm(str(arm))
        if found_wording != wording:
            raise ValueError(f"Task wording mismatch for {key}: {arm!r}")
        if key.rsplit("_", 1)[-1] != arm:
            raise ValueError(f"Task key/arm mismatch for {key}: {arm!r}")
        article = str(task.get("doc"))
        if article in ("None", ""):
            raise ValueError(f"Task {key} has no article id")
        by_key[key] = task
        roster.add(article)
        conditions[str(arm)].add(_condition_text(task))
    if not roster:
        raise ValueError(f"No tasks found in {path}")
    for arm in conditions:
        if len(conditions[arm]) != 1:
            raise ValueError(f"More than one exact system wording for {arm}: {conditions[arm]}")
    return by_key, roster, {a: next(iter(v)) for a, v in conditions.items()}


def _answer_content(text, is_gptoss: bool):
    if not isinstance(text, str):
        return None
    if is_gptoss:
        parsed = clean_text(clean_hf2_text(text))
    else:
        if "</think>" not in text:
            return None
        parsed = text.split("</think>", 1)[1]
    parsed = x3_normalize(parsed)
    lines = parsed.splitlines()
    answer_line = None
    for line in lines:
        if re.search(r"ANSWER\s*:", line, flags=re.IGNORECASE):
            answer_line = line
    if answer_line is None:
        answer_line = next((line for line in reversed(lines) if line.strip()), None)
    if answer_line is None:
        return None
    match = re.search(r"ANSWER\s*:(.*)", answer_line, flags=re.IGNORECASE)
    content = (match.group(1) if match else answer_line).strip()
    return content or None


def _article_contrasts(cell_log_y: dict[str, float]) -> dict[str, float]:
    i0, i1, a0, a1, p = (cell_log_y[a] for a in BASE_ARMS)
    return {
        "FORM": 0.5 * ((a0 - i0) + (a1 - i1)),
        "AUTH": 0.5 * ((i1 - i0) + (a1 - a0)),
        "INT": (a1 - i1) - (a0 - i0),
        "I0-P": i0 - p,
        "I1-P": i1 - p,
        "A0-P": a0 - p,
        "A1-P": a1 - p,
    }


def summarize(values, margin=M25):
    values = list(values)
    n = len(values)
    est = math.fsum(values) / n if n else None
    sd = statistics.stdev(values) if n >= 2 else None
    result = {
        "est": est,
        "sd": sd,
        "n": n,
        "lo": None,
        "hi": None,
        "p_gt0": None,
        "p_lt0": None,
        "ratio": math.exp(est) if est is not None else None,
        "ratio_lo": None,
        "ratio_hi": None,
        "p_tost": None,
    }
    if n < 2 or sd == 0:
        return result
    df = n - 1
    se = sd / math.sqrt(n)
    t_value = est / se
    p_gt0 = float(student_t.sf(t_value, df))
    lower = est - float(student_t.ppf(0.975, df)) * se
    upper = est + float(student_t.ppf(0.975, df)) * se
    p_above_lower_margin = float(student_t.sf((est + margin) / se, df))
    p_below_upper_margin = float(student_t.cdf((est - margin) / se, df))
    result.update({
        "lo": lower,
        "hi": upper,
        "p_gt0": p_gt0,
        "p_lt0": 1.0 - p_gt0,
        "ratio_lo": math.exp(lower),
        "ratio_hi": math.exp(upper),
        "p_tost": max(p_above_lower_margin, p_below_upper_margin),
    })
    return result


def holm_two(pvalues: dict[str, float], alpha=0.025) -> dict[str, bool]:
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    rejects = {name: False for name in pvalues}
    if ordered[0][1] < alpha / 2.0:
        rejects[ordered[0][0]] = True
        if ordered[1][1] < alpha:
            rejects[ordered[1][0]] = True
    return rejects


def toy_checks():
    # Costs are powers of two, so every article-level log contrast is an
    # integer or half-integer multiple of ln(2), making the result hand-checkable.
    table = [
        {"I0": 1, "I1": 2, "A0": 4, "A1": 8, "P": 1},
        {"I0": 2, "I1": 4, "A0": 4, "A1": 16, "P": 2},
        {"I0": 4, "I1": 8, "A0": 8, "A1": 32, "P": 4},
    ]
    log_table = [{arm: math.log(row[arm]) for arm in BASE_ARMS} for row in table]
    got = {name: [] for name in CONTRAST_NAMES}
    for row in log_table:
        for name, value in _article_contrasts(row).items():
            got[name].append(value)
    L = math.log(2.0)
    expected = {
        "FORM": [2 * L, 1.5 * L, 1.5 * L],
        "AUTH": [L, 1.5 * L, 1.5 * L],
        "INT": [0.0, L, L],
        "I0-P": [0.0, 0.0, 0.0],
        "I1-P": [L, L, L],
        "A0-P": [2 * L, L, L],
        "A1-P": [3 * L, 3 * L, 3 * L],
    }
    for name in CONTRAST_NAMES:
        assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                   for a, b in zip(got[name], expected[name])), name
    int_stats = summarize(got["INT"])
    assert math.isclose(int_stats["est"], 2 * L / 3, rel_tol=1e-12)
    assert math.isclose(int_stats["sd"], L / math.sqrt(3), rel_tol=1e-12)
    assert int_stats["n"] == 3
    assert holm_two({"FORM": 0.02, "AUTH": 0.01}) == {"FORM": True, "AUTH": True}
    assert holm_two({"FORM": 0.02, "AUTH": 0.013}) == {"FORM": False, "AUTH": False}
    tost = summarize([-M25, M25])
    assert math.isclose(tost["p_tost"], 0.25, rel_tol=1e-12, abs_tol=1e-12)
    print("Toy checks passed: contrast vectors, sample SD/estimate, Holm, and TOST.")


def derive():
    output = {}
    unit_counts = {}
    complete_counts = {}
    wording_reports = {}
    all_rows_for_source = 0

    for model, wordings in MODELS.items():
        output[model] = {}
        model_summary = {}
        model_tasks = {}
        for wording, units in wordings.items():
            task_by_key, roster, wording_texts = _load_tasks(model, wording)
            model_tasks[wording] = (task_by_key, roster)
            wording_reports[f"{model}.{wording}"] = wording_texts
            rows_by_article = defaultdict(lambda: defaultdict(lambda: {"C": [], "R": []}))
            valid_count_by_arm = defaultdict(int)
            correct_count_by_arm = defaultdict(int)
            capped_count_by_arm = defaultdict(int)
            observed_arms = set()
            missing_R = 0

            for unit in units:
                path = OUT_ROOT / unit / "rows.jsonl"
                totals = {"rows": 0, "valid_C": 0, "invalid_C": 0,
                          "capped_valid": 0, "missing_R_among_valid_C": 0}
                for row in _jsonl(path):
                    totals["rows"] += 1
                    all_rows_for_source += 1
                    key = row.get("key")
                    task = task_by_key.get(key)
                    if task is None:
                        raise ValueError(f"Output row key absent from task file: {unit} {key!r}")
                    task_meta = task.get("meta") or {}
                    row_meta = row.get("meta") or {}
                    arm = str(task_meta.get("arm"))
                    if row_meta.get("arm") != task_meta.get("arm"):
                        raise ValueError(f"Row/task arm mismatch for {unit} {key}")
                    row_wording, base = _base_arm(arm)
                    if row_wording != wording:
                        raise ValueError(f"Output wording mismatch for {unit} {key}")
                    observed_arms.add(arm)
                    completion_tokens = row.get("completion_tokens")
                    if type(completion_tokens) is not int:
                        totals["invalid_C"] += 1
                        continue
                    totals["valid_C"] += 1
                    if row.get("finish_reason") == "length":
                        totals["capped_valid"] += 1
                        capped_count_by_arm[arm] += 1
                    reasoning_tokens = row.get("reasoning_tokens")
                    if type(reasoning_tokens) is not int:
                        totals["missing_R_among_valid_C"] += 1
                        missing_R += 1
                        continue

                    article = str(task.get("doc"))
                    rows_by_article[article][base]["C"].append(completion_tokens)
                    rows_by_article[article][base]["R"].append(reasoning_tokens)
                    valid_count_by_arm[arm] += 1

                    target_k = task_meta.get("target_k")
                    target_value = task_meta.get("value_p1") if target_k == 1 else task_meta.get("value_p2") if target_k == 2 else None
                    a1, a2 = task_meta.get("a1"), task_meta.get("a2")
                    target_side = "a1" if target_value == a1 else "a2" if target_value == a2 else "AMBIG"
                    answer = _answer_content(row.get("text"), "gpt-oss" in str(row.get("model", "")).lower())
                    graded = classify(answer or "", a1, a2)
                    correct_count_by_arm[arm] += int(graded == target_side)
                unit_counts[unit] = totals

            if missing_R:
                raise ValueError(f"{model}/{wording}: {missing_R} C-valid rows lack integer reasoning_tokens")

            bases_seen = {base for arm in observed_arms for w, base in [_base_arm(arm)] if w == wording}
            if bases_seen != set(BASE_ARMS):
                raise ValueError(f"{model}/{wording}: observed arm bases {bases_seen}")
            if not roster:
                raise ValueError(f"{model}/{wording}: empty roster")

            yC, yR = {}, {}
            for article, by_arm in rows_by_article.items():
                yC[article], yR[article] = {}, {}
                for base, measures in by_arm.items():
                    mean_c = math.fsum(measures["C"]) / len(measures["C"])
                    mean_r = math.fsum(measures["R"]) / len(measures["R"])
                    if mean_c <= 0 or mean_r <= 0:
                        raise ValueError(f"Nonpositive token mean for {model}/{wording}/{article}/{base}")
                    yC[article][base] = math.log(mean_c)
                    yR[article][base] = math.log(mean_r)

            complete = sorted(
                article for article in roster
                if all(article in yC and arm in yC[article] for arm in BASE_ARMS)
            )
            dropped = len(roster) - len(complete)
            complete_counts[f"{model}.{wording}"] = {"n_complete": len(complete), "n_dropped": dropped}
            article_contrasts_C = {name: [] for name in CONTRAST_NAMES}
            article_contrasts_R = {name: [] for name in CONTRAST_NAMES}
            for article in complete:
                for name, value in _article_contrasts(yC[article]).items():
                    article_contrasts_C[name].append(value)
                for name, value in _article_contrasts(yR[article]).items():
                    article_contrasts_R[name].append(value)

            arm_summary = {}
            for arm in sorted(observed_arms):
                _, base = _base_arm(arm)
                vals_c = [yC[article][base] for article in yC if base in yC[article]]
                vals_r = [yR[article][base] for article in yR if base in yR[article]]
                n_valid = valid_count_by_arm[arm]
                arm_summary[arm] = {
                    "mean_y": math.fsum(vals_c) / len(vals_c) if vals_c else None,
                    "mean_yR": math.fsum(vals_r) / len(vals_r) if vals_r else None,
                    "F": correct_count_by_arm[arm] / n_valid if n_valid else None,
                    "n_rows": n_valid,
                    "n_capped": capped_count_by_arm[arm],
                }

            model_summary[wording] = {
                "n_complete": len(complete),
                "n_dropped": dropped,
                "arms": arm_summary,
                "C": {name: summarize(article_contrasts_C[name]) for name in CONTRAST_NAMES},
                "R": {name: summarize(article_contrasts_R[name]) for name in CONTRAST_NAMES},
            }

        tests = {}
        for direction, pfield, suffix in (("gt", "p_gt0", ""), ("lt", "p_lt0", "_lt")):
            p_form = max(model_summary["a"]["C"]["FORM"][pfield],
                         model_summary["b"]["C"]["FORM"][pfield])
            p_auth = max(model_summary["a"]["C"]["AUTH"][pfield],
                         model_summary["b"]["C"]["AUTH"][pfield])
            holm = holm_two({"FORM": p_form, "AUTH": p_auth})
            tests[f"p_FORM{suffix}"] = p_form
            tests[f"p_AUTH{suffix}"] = p_auth
            tests[f"holm_FORM{suffix}"] = holm["FORM"]
            tests[f"holm_AUTH{suffix}"] = holm["AUTH"]
        output[model] = {**model_summary, "tests": tests}

    json_path = HERE / "p3_B.json"
    json_bytes = (json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    json_path.write_bytes(json_bytes)
    json_hash = hashlib.sha256(json_bytes).hexdigest()

    modules = [
        ("clean_text", Path(_clean_hf1_module.__file__)),
        ("clean_hf2_text", Path(_clean_hf2_module.__file__)),
        ("classify", Path(_matcher_module.__file__)),
        ("x3_normalize", Path(_x3_module.__file__)),
    ]
    report = [
        f"p3_B.json sha256: {json_hash}",
        "",
        "Frozen grading imports (function; module path; module SHA-256):",
    ]
    for function, path in modules:
        report.append(f"{function}: {path} ; {_sha256(path)}")
    report.extend([
        "",
        "Row counts per output unit (raw rows; C-valid; C-invalid; capped among C-valid):",
    ])
    for unit in sorted(unit_counts):
        c = unit_counts[unit]
        report.append(f"{unit}: {c['rows']}; {c['valid_C']}; {c['invalid_C']}; {c['capped_valid']}")
    report.extend([
        "",
        "n_complete and n_dropped per model/wording:",
    ])
    for key in sorted(complete_counts):
        c = complete_counts[key]
        report.append(f"{key}: {c['n_complete']}; {c['n_dropped']}")
    report.extend([
        "",
        "Exact observed condition sentence templates from joined task rows (passage number normalized to <k>):",
    ])
    for key in sorted(wording_reports):
        report.append(f"{key}:")
        for arm in sorted(wording_reports[key]):
            report.append(f"  {arm}: {wording_reports[key][arm]}")
    report.extend([
        "",
        "Derivation notes:",
        "arms.n_rows counts rows with integer completion_tokens (the valid-row definition); n_capped counts those with finish_reason=length.",
        "C and R article means use all valid rows; all C-valid rows in these inputs also had integer reasoning_tokens.",
        f"SciPy t distribution implementation version: __VERSION__",
    ])
    try:
        import scipy
        report[-1] = f"SciPy t distribution implementation version: {scipy.__version__}"
    except Exception:
        pass
    (HERE / "SHA.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"p3_B.json sha256: {json_hash}")
    print(f"Total rows read: {all_rows_for_source}")
    print(f"SHA and provenance: {HERE / 'SHA.txt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="run the required hand-checkable toy checks")
    parser.add_argument("--derive", action="store_true", help="run derivation and write p3_B.json/SHA.txt")
    args = parser.parse_args()
    if args.self_test == args.derive:
        parser.error("choose exactly one of --self-test or --derive")
    if args.self_test:
        toy_checks()
    else:
        derive()


if __name__ == "__main__":
    main()
