#!/usr/bin/env python3
"""Reproduce the independent r3_B grading and pinned summary statistics."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parent.parent
FROZEN_PATHS = {
    "clean_hf1.py": ROOT / "arbq" / "test" / "clean_hf1.py",
    "clean_hf2.py": ROOT / "arbq" / "test" / "clean_hf2.py",
    "x3_normalize.py": ROOT / "arbq2" / "x3_normalize.py",
    "arbn_match_frozen.py": ROOT / "arbn3" / "arbn_match_frozen.py",
}
sys.path[:0] = [str(ROOT / "arbq" / "test"), str(ROOT / "arbq2"), str(ROOT / "arbn3")]
from clean_hf1 import clean_text
from clean_hf2 import clean_hf2_text
from x3_normalize import x3_normalize
from arbn_match_frozen import classify


TASKS_PATH = ROOT / "arbn3/tasks_confirm_final/tasks_legN_final.jsonl"
MODEL_FILES = {
    "Haiku 5.5": ROOT / "reb_r3/rows.jsonl",
    "Sonnet 5.5": ROOT / "reb_r3_sonnet/rows.jsonl",
    "Opus 5.5": ROOT / "reb_r3_opus/rows.jsonl",
}
TOKEN_FILES = {model: path.with_name("toks.jsonl") for model, path in MODEL_FILES.items()}
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "r3_B.json"
OUT_HASH = OUT_DIR / "r3_B.json.sha256"
PINNED_FROZEN_SHAS = {
    "clean_hf1.py": "88c851c65298a431ba4ae55af1f04ec7569716ccf4de5695ccfb8d4c7048fa50",
    "clean_hf2.py": "36f3fe0210e3992acec3e45ccf1525f02fc9a5e63402533fd4fe4da0f677a47a",
    "x3_normalize.py": "83db3660910982ddb1722fc1e01d50a6fac27b6384b1896db3ca42c8ad02e86d",
    "arbn_match_frozen.py": "b8735393892e489d18bf07aab446b133b75bf10236c0bc0bb0e0cf91f84cbe0a",
}

ARMS = ("AG", "V0", "D", "P", "PA", "ET", "A0")
PAIRS = (
    ("V0/AG", "V0", "AG"),
    ("D/AG", "D", "AG"),
    ("A0/AG", "A0", "AG"),
    ("P/D", "P", "D"),
    ("PA/A0", "PA", "A0"),
    ("ET/V0", "ET", "V0"),
)
REPS = tuple(range(8))
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 7100


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ANSWER_LINE_RE = re.compile(r"ANSWER\s*:\s*(.*)", re.IGNORECASE)


def frozen_module_shas() -> dict[str, str]:
    actual = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in FROZEN_PATHS.items()}
    mismatches = {
        name: {"expected": PINNED_FROZEN_SHAS[name], "actual": actual[name]}
        for name in actual
        if actual[name] != PINNED_FROZEN_SHAS[name]
    }
    if mismatches:
        raise ValueError(f"Frozen compliance source SHA mismatch: {mismatches}")
    return actual


def grading_text(text: object, model_id: str) -> str | None:
    """Apply the pinned model-specific text path before X3 normalization."""
    if not isinstance(text, str):
        return None
    if "gpt-oss" in model_id.casefold():
        return clean_text(clean_hf2_text(text))
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return text


def extract_final_answer(text: object, model_id: str) -> tuple[str | None, str]:
    """Select the last ANSWER line, otherwise the last nonempty normalized line."""
    selected_text = grading_text(text, model_id)
    if selected_text is None:
        return None, "no_text"
    normalized_text = x3_normalize(selected_text)
    if not isinstance(normalized_text, str):
        return None, "no_nonempty_text"
    lines = normalized_text.splitlines()
    nonempty_lines = [line.strip() for line in lines if line.strip()]
    if not nonempty_lines:
        return None, "no_nonempty_text"
    answer_matches = [ANSWER_LINE_RE.search(line) for line in nonempty_lines]
    answer_matches = [match for match in answer_matches if match is not None]
    if answer_matches:
        return answer_matches[-1].group(1).strip(), "answer_line"
    return nonempty_lines[-1], "last_nonempty_fallback"


def load_targets() -> tuple[dict[int, dict], dict]:
    """Build article-level labels from invariant contra tasks and physical target_k."""
    tasks = read_jsonl(TASKS_PATH)
    contra = [task for task in tasks if task.get("meta", {}).get("edit") == "contra"]
    by_doc: dict[int, list[dict]] = defaultdict(list)
    for task in contra:
        by_doc[int(task["doc"])].append(task)

    if len(by_doc) != 47 or any(len(rows) != 11 for rows in by_doc.values()):
        raise ValueError(f"Expected 47 docs × 11 contra task arms; got {len(by_doc)} docs and {[len(v) for v in by_doc.values()]}")

    target_by_doc: dict[int, dict] = {}
    canonical_diagnostic: dict[int, str] = {}
    for doc, rows in sorted(by_doc.items()):
        first = rows[0]["meta"]
        base = (first.get("a1"), first.get("a2"), first.get("target_k"))
        pairs = {(r["meta"].get("value_p1"), r["meta"].get("value_p2")) for r in rows}
        if any((r["meta"].get("a1"), r["meta"].get("a2"), r["meta"].get("target_k")) != base for r in rows):
            raise ValueError(f"Article {doc}: a1/a2/target_k vary across contra task arms")
        if len(pairs) != 1:
            raise ValueError(f"Article {doc}: physical passage values vary across contra task arms: {pairs}")
        a1, a2, target_k = base
        if not isinstance(a1, str) or not isinstance(a2, str) or not x3_normalize(a1) or not x3_normalize(a2):
            raise ValueError(f"Article {doc}: missing a1/a2")
        if classify(a1, a1, a2) != "a1" or classify(a2, a1, a2) != "a2":
            raise ValueError(f"Article {doc}: a1 and a2 collide under frozen matcher")
        if target_k not in (1, 2):
            raise ValueError(f"Article {doc}: invalid target_k {target_k!r}")
        p1, p2 = next(iter(pairs))
        target_value = p1 if target_k == 1 else p2
        if not isinstance(target_value, str):
            raise ValueError(f"Article {doc}: missing value_p{target_k}")
        target_class = classify(target_value, a1, a2)
        if target_class not in ("a1", "a2"):
            raise ValueError(f"Article {doc}: value_p{target_k} matches neither a1 nor a2")
        target_by_doc[doc] = {
            "a1": a1,
            "a2": a2,
            "target_k": target_k,
            "target_value": target_value,
            "target_class": target_class,
        }
        canonical_diagnostic[doc] = f"a{target_k}"
    return target_by_doc, {"tasks": len(tasks), "contra_tasks": len(contra), "canonical_by_doc": canonical_diagnostic}


def row_key(row: dict) -> tuple[int, str, int] | None:
    try:
        return int(row["article"]), str(row["arm"]), int(row["rep"])
    except (KeyError, TypeError, ValueError):
        return None


def key_diagnostics(rows: list[dict], expected_keys: set[tuple[int, str, int]]) -> dict:
    keys = [row_key(row) for row in rows]
    valid_keys = [key for key in keys if key is not None]
    counts = Counter(valid_keys)
    return {
        "rows": len(rows),
        "distinct_keys": len(counts),
        "invalid_key_rows": sum(key is None for key in keys),
        "missing_keys": len(expected_keys - set(counts)),
        "duplicate_extra_rows": sum(count - 1 for count in counts.values() if count > 1),
        "out_of_range_rows": sum(count for key, count in counts.items() if key not in expected_keys),
    }


def validate_and_grade_rows(
    path: Path,
    token_path: Path,
    target_by_doc: dict[int, dict],
    expected_model: str,
) -> tuple[list[dict], dict]:
    rows = read_jsonl(path)
    token_rows = read_jsonl(token_path)
    articles = sorted(target_by_doc)
    expected_keys = {(doc, arm, rep) for doc in articles for arm in ARMS for rep in REPS}
    expected_count = len(expected_keys)
    required_row_fields = {"custom_id", "article", "arm", "rep", "output_tokens", "text", "model", "thinking"}
    required_token_fields = {"custom_id", "article", "arm", "rep", "answer_tokens", "reasoning_tokens"}
    missing_row_fields = sum(not required_row_fields.issubset(row) for row in rows)
    missing_token_fields = sum(not required_token_fields.issubset(row) for row in token_rows)
    row_keys = key_diagnostics(rows, expected_keys)
    token_keys = key_diagnostics(token_rows, expected_keys)

    row_custom_ids = [row.get("custom_id") for row in rows]
    token_custom_ids = [row.get("custom_id") for row in token_rows]
    row_id_counts = Counter(row_custom_ids)
    token_id_counts = Counter(token_custom_ids)
    row_id_dupes = sum(count - 1 for count in row_id_counts.values() if count > 1)
    token_id_dupes = sum(count - 1 for count in token_id_counts.values() if count > 1)
    token_by_key = {row_key(row): row for row in token_rows if row_key(row) is not None}
    custom_id_mismatches = 0
    for row in rows:
        key = row_key(row)
        token_row = token_by_key.get(key)
        if token_row is None or row.get("custom_id") != token_row.get("custom_id"):
            custom_id_mismatches += 1

    join_diagnostics = {
        "rows": row_keys,
        "tokens": token_keys,
        "missing_fields_rows": missing_row_fields,
        "missing_fields_tokens": missing_token_fields,
        "row_custom_id_duplicate_extra": row_id_dupes,
        "token_custom_id_duplicate_extra": token_id_dupes,
        "custom_id_mismatches": custom_id_mismatches,
    }
    join_problems = (
        missing_row_fields
        or missing_token_fields
        or len(rows) != expected_count
        or len(token_rows) != expected_count
        or row_keys["invalid_key_rows"]
        or token_keys["invalid_key_rows"]
        or row_keys["missing_keys"]
        or token_keys["missing_keys"]
        or row_keys["duplicate_extra_rows"]
        or token_keys["duplicate_extra_rows"]
        or row_keys["out_of_range_rows"]
        or token_keys["out_of_range_rows"]
        or row_id_dupes
        or token_id_dupes
        or custom_id_mismatches
    )
    if join_problems:
        raise ValueError(f"{path}: rows/toks are not a complete paired grid: {join_diagnostics}")
    if any(row["model"] != expected_model for row in rows):
        bad = Counter(row["model"] for row in rows if row["model"] != expected_model)
        raise ValueError(f"{path}: unexpected model identifiers {bad}")

    bad_counts = {"output_tokens": 0, "answer_tokens": 0, "logged_reasoning_tokens": 0}
    reasoning_mismatches = []
    for row in rows:
        output_value = row["output_tokens"]
        if isinstance(output_value, bool) or not isinstance(output_value, (int, float)) or not math.isfinite(output_value) or output_value <= 0:
            bad_counts["output_tokens"] += 1
        token_row = token_by_key[row_key(row)]
        for field in ("answer_tokens", "reasoning_tokens"):
            value = token_row[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                bad_counts["answer_tokens" if field == "answer_tokens" else "logged_reasoning_tokens"] += 1
    if any(bad_counts.values()):
        raise ValueError(f"{path}: invalid token values: {bad_counts}")

    graded = []
    parse_modes = Counter()
    parse_examples = []
    for raw_row in rows:
        doc = int(raw_row["article"])
        key = row_key(raw_row)
        token_row = token_by_key[key]
        derived_reasoning_tokens = float(raw_row["output_tokens"]) - token_row["answer_tokens"]
        if not math.isfinite(derived_reasoning_tokens) or derived_reasoning_tokens < 0:
            raise ValueError(f"{path}: derived reasoning token count out of range at {raw_row['custom_id']}")
        if derived_reasoning_tokens != token_row["reasoning_tokens"] and len(reasoning_mismatches) < 10:
            reasoning_mismatches.append({
                "custom_id": raw_row["custom_id"],
                "derived": derived_reasoning_tokens,
                "logged": token_row["reasoning_tokens"],
            })
        target = target_by_doc[doc]
        answer, selection_mode = extract_final_answer(raw_row.get("text"), str(raw_row.get("model", "")))
        parse_modes[selection_mode] += 1
        if selection_mode in {"no_text", "no_nonempty_text"} and len(parse_examples) < 5:
            parse_examples.append({"custom_id": raw_row.get("custom_id"), "reason": selection_mode})
        row = dict(raw_row)
        row["article"] = doc
        row["answer_tokens"] = token_row["answer_tokens"]
        row["reasoning_tokens"] = derived_reasoning_tokens
        row["reasoning_tokens_logged"] = token_row["reasoning_tokens"]
        row["class"] = classify(answer, target["a1"], target["a2"])
        row["normalized_answer"] = answer
        row["answer_selection"] = selection_mode
        row["target_class"] = target["target_class"]
        row["canonical_class"] = f"a{target['target_k']}"
        graded.append(row)

    return graded, {
        "rows": len(rows),
        "articles": len(articles),
        "arms": len(ARMS),
        "reps_per_cell": len(REPS),
        "token_join": join_diagnostics,
        "reasoning_token_qa": {
            "derived_vs_logged_discrepancy_count": sum(
                float(row["output_tokens"]) - token_by_key[row_key(row)]["answer_tokens"]
                != token_by_key[row_key(row)]["reasoning_tokens"]
                for row in rows
            ),
            "examples": reasoning_mismatches,
        },
        "answer_selection_counts": dict(parse_modes),
        "answer_selection_examples": parse_examples,
    }


def mean_tokens_by_article_arm(
    rows: list[dict], articles: list[int], field: str
) -> dict[tuple[int, str], float]:
    group: dict[tuple[int, str], list[float]] = defaultdict(list)
    for r in rows:
        group[(r["article"], r["arm"])].append(float(r[field]))
    out = {}
    for article in articles:
        for arm in ARMS:
            vals = group[(article, arm)]
            if len(vals) != 8:
                raise ValueError(f"Expected 8 {field} values at {(article, arm)}, got {len(vals)}")
            avg = float(np.mean(vals))
            if not math.isfinite(avg) or avg <= 0:
                raise ValueError(f"Invalid mean {field} at {(article, arm)}: {avg}")
            out[(article, arm)] = avg
    return out


def summarize_model(rows: list[dict], articles: list[int], bootstrap_indices: np.ndarray) -> tuple[dict, dict]:
    token_means = {
        "C": mean_tokens_by_article_arm(rows, articles, "output_tokens"),
        "R": mean_tokens_by_article_arm(rows, articles, "reasoning_tokens"),
    }
    model_result = {"ratios": {}, "et_conflict": {}, "F": {}, "mean_out": {}, "mean_reasoning": {}}
    token_diagnostic = {"C": {}, "R": {}}
    tcrit = float(student_t.ppf(0.975, df=len(articles) - 1))

    for pair_name, arm_a, arm_b in PAIRS:
        model_result["ratios"][pair_name] = {}
        for measure in ("C", "R"):
            means = token_means[measure]
            ydiff = np.array([
                math.log(means[(article, arm_a)]) - math.log(means[(article, arm_b)])
                for article in articles
            ], dtype=float)
            mean = float(ydiff.mean())
            sd = float(ydiff.std(ddof=1))
            half = tcrit * sd / math.sqrt(len(articles))
            stats = {
                "ratio": float(math.exp(mean)),
                "lo": float(math.exp(mean - half)),
                "hi": float(math.exp(mean + half)),
            }
            model_result["ratios"][pair_name][measure] = stats
            token_diagnostic[measure][pair_name] = stats

    et_rows_by_article = defaultdict(list)
    for r in rows:
        if r["arm"] == "ET":
            et_rows_by_article[r["article"]].append(r)
    et_article_share = np.array([
        sum(r["class"] == "conflict" for r in et_rows_by_article[article]) / 8.0
        for article in articles
    ], dtype=float)
    if any(len(et_rows_by_article[article]) != 8 for article in articles):
        raise ValueError("ET must contain exactly 8 rows per article")
    boot_means = et_article_share[bootstrap_indices].mean(axis=1)
    model_result["et_conflict"] = {
        "share": float(et_article_share.mean()),
        "lo": float(np.percentile(boot_means, 2.5)),
        "hi": float(np.percentile(boot_means, 97.5)),
    }

    for arm in ("D", "A0", "PA"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        model_result["F"][arm] = float(np.mean([r["class"] == r["target_class"] for r in arm_rows]))
    model_result["mean_out"] = {
        arm: float(np.mean([r["output_tokens"] for r in rows if r["arm"] == arm]))
        for arm in ARMS
    }
    model_result["mean_reasoning"] = {
        arm: float(np.mean([r["reasoning_tokens"] for r in rows if r["arm"] == arm]))
        for arm in ARMS
    }

    # QA-only comparison: the tempting but incorrect canonical a_k label.
    canonical_f = {}
    for arm in ("D", "A0", "PA"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        canonical_f[arm] = float(np.mean([r["class"] == r["canonical_class"] for r in arm_rows]))
    classes = {arm: dict(Counter(r["class"] for r in rows if r["arm"] == arm)) for arm in ARMS}
    return model_result, {
        "ratios_C": token_diagnostic["C"],
        "ratios_R": token_diagnostic["R"],
        "ET_conflict": model_result["et_conflict"],
        "F_physical_target": model_result["F"],
        "F_canonical_a_k_diagnostic": canonical_f,
        "class_counts": classes,
    }


def main() -> None:
    module_shas = frozen_module_shas()
    target_by_doc, task_diagnostics = load_targets()
    all_graded: dict[str, list[dict]] = {}
    row_diagnostics = {}
    for model, path in MODEL_FILES.items():
        raw = read_jsonl(path)
        actual_model = Counter(r.get("model") for r in raw)
        if len(actual_model) != 1:
            raise ValueError(f"{path}: multiple/missing model IDs {actual_model}")
        graded, diagnostics = validate_and_grade_rows(
            path, TOKEN_FILES[model], target_by_doc, next(iter(actual_model))
        )
        all_graded[model] = graded
        row_diagnostics[model] = diagnostics

    articles = sorted(target_by_doc)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(0, len(articles), size=(BOOTSTRAP_N, len(articles)))
    result = {}
    summaries = {}
    for model in MODEL_FILES:
        result[model], summaries[model] = summarize_model(all_graded[model], articles, bootstrap_indices)

    result["_metadata"] = {
        "compliance_method": "frozen P3 COMPLIANCE grader",
        "frozen_module_sha256": module_shas,
        "reasoning_tokens": "output_tokens - toks.jsonl answer_tokens",
        "token_inputs": {model: path.name for model, path in TOKEN_FILES.items()},
        "C_interval": "paired article-level log-ratio t interval, df=46",
        "R_interval": "paired article-level log-ratio t interval, df=46",
        "ET_conflict_interval": f"{BOOTSTRAP_N}-resample article-cluster percentile bootstrap, seed={BOOTSTRAP_SEED}",
        "task_validation": {
            "task_rows": task_diagnostics["tasks"],
            "contra_task_rows": task_diagnostics["contra_tasks"],
            "articles": len(target_by_doc),
            "physical_target_vs_a_k_mismatches": sum(
                info["target_class"] != f"a{info['target_k']}" for info in target_by_doc.values()
            ),
        },
        "row_validation": row_diagnostics,
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    digest = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    OUT_HASH.write_text(f"{digest}  {OUT_JSON.name}\n", encoding="ascii")

    print(json.dumps({
        "task_validation": {
            "task_rows": task_diagnostics["tasks"],
            "contra_task_rows": task_diagnostics["contra_tasks"],
            "articles": len(target_by_doc),
            "physical_target_vs_a_k_mismatches": sum(
                info["target_class"] != f"a{info['target_k']}" for info in target_by_doc.values()
            ),
        },
        "row_validation": row_diagnostics,
        "summaries": summaries,
        "sha256": digest,
        "json": str(OUT_JSON),
        "sha256_file": str(OUT_HASH),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
