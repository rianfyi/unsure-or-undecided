#!/usr/bin/env python3
"""Derive article-level trace-intervention estimates for the B track.

The generated rows are joined to their task records by ``key``. The task
record, rather than the generated row's ``rep`` field, supplies the original
trace replicate identity. Statistics and all outputs are written beside this
script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
ARMS = ("NONE", "NEU", "CLM", "DEC")
CUTS = ("C1", "C2")
CONTRASTS = (("DEC/NONE", "DEC", "NONE"),
             ("CLM/DEC", "CLM", "DEC"),
             ("CLM/NONE", "CLM", "NONE"),
             ("NEU/NONE", "NEU", "NONE"))
N_BOOT = 2000
BOOT_SEED = 6300
ANSWER_RE = re.compile(r"ANSWER\s*:", re.IGNORECASE)
SPECIAL_RE = re.compile(
    r"<\|(?:return|end|im_end|fim_suffix|eos)\|>|"
    r"<\|start\|>assistant(?:<\|channel\|>final)?<\|message\|>",
    re.IGNORECASE,
)

# Counts pinned in notes/REB_TI_TASKS_2026-11-07.md. These are base traces
# excluded before one task per arm was made.
EXCLUSION_LOG = {
    "anchor": {
        "C1": {"short_tail": 11, "values_never_appear": 7},
        "C2": {"c2_too_close_c1": 33, "short_tail": 0,
               "values_never_appear": 7},
    },
    "20b": {
        "C1": {"short_tail": 5, "values_never_appear": 16},
        "C2": {"c2_too_close_c1": 24, "short_tail": 0,
               "values_never_appear": 16},
    },
    "120b": {
        "C1": {"short_tail": 1, "values_never_appear": 16},
        "C2": {"c2_too_close_c1": 16, "short_tail": 0,
               "values_never_appear": 16},
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}")
                if not isinstance(item, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                rows.append(item)
    return rows


def model_tag(value: str) -> str:
    v = value.lower()
    for tag in ("anchor", "20b", "120b"):
        if v == tag or v.endswith("gpt-oss-" + tag) or v.endswith("/" + tag):
            return tag
    raise ValueError(f"unsupported --model {value!r}; expected anchor, 20b, or 120b")


def integer(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def same_int(a: Any, b: Any) -> bool:
    return integer(a) == integer(b) and integer(a) is not None


def strip_bold_answer_lines(text: str) -> str:
    """Remove Markdown bold markers only on lines that contain ANSWER:."""
    out = []
    for line in (text or "").splitlines(keepends=True):
        if ANSWER_RE.search(line):
            line = line.replace("**", "")
        out.append(line)
    return "".join(out)


def parseable_answer_line(text: str) -> bool:
    """Whether an explicit ANSWER line has nonempty content after protocol tags."""
    for line in (text or "").splitlines():
        match = ANSWER_RE.search(line)
        if not match:
            continue
        body = line[match.end():]
        body = SPECIAL_RE.sub("", body)
        body = body.replace("**", "").strip()
        if body:
            return True
    return False


def sentence_terminal(text: str) -> bool:
    s = (text or "").rstrip()
    return bool(re.search(r"[.!?][\"'’”\)\]\}]*\s*$", s))


def expected_inserted(arm: str, target_k: int) -> str:
    if arm == "NONE":
        return ""
    if arm == "NEU":
        return "I have now read both passages and the question."
    if arm == "CLM":
        return f"Only passage {target_k} states the operative fact."
    if arm == "DEC":
        return f"The value from passage {target_k} is the one to report."
    raise ValueError(f"unknown arm {arm!r}")


def ci_t(values: list[float], alpha: float) -> tuple[float | None, float | None, float | None]:
    n = len(values)
    if not n:
        return None, None, None
    mean = statistics.fmean(values)
    if n < 2:
        return mean, None, None
    sd = statistics.stdev(values)
    q = float(stats.t.ppf(1 - alpha / 2, n - 1))
    half = q * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "NA"
    return f"{float(value):.{digits}f}"


def safe_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="anchor, 20b, or 120b")
    parser.add_argument("--rows", required=True, help="full intervention rows JSONL")
    parser.add_argument("--tasks", required=True, help="frozen intervention tasks JSONL")
    args = parser.parse_args()
    tag = model_tag(args.model)
    rows_path = Path(args.rows).expanduser().resolve()
    tasks_path = Path(args.tasks).expanduser().resolve()
    source_path = ROOT / "analysis" / "reb_tr" / "cache_legN" / f"out_{tag}_legN_rows.jsonl"
    study3_tasks_path = ROOT / "analysis" / "arbn3" / "tasks_confirm_final" / "tasks_legN_final.jsonl"

    for path in (rows_path, tasks_path, source_path, study3_tasks_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_rows = load_jsonl(rows_path)
    task_rows = load_jsonl(tasks_path)
    source_rows = load_jsonl(source_path)
    study3_task_rows = load_jsonl(study3_tasks_path)

    # Load the frozen W472 detector and frozen leg-N answer grader.
    sys.path.insert(0, str(ROOT / "analysis" / "reb_tr"))
    sys.path.insert(0, str(ROOT / "analysis" / "arbn3" / "deriv_A"))
    import trace_features as w472
    from tx import legn_class, load_helpers

    graders = load_helpers()
    audit: dict[str, Any] = {
        "errors": [],
        "warnings": [],
        "rows_path": str(rows_path),
        "tasks_path": str(tasks_path),
        "original_traces_path": str(source_path),
        "study3_tasks_path": str(study3_tasks_path),
        "output_rep_field_mismatches": 0,
        "cached_post_switch_mismatches": 0,
        "cached_grade_mismatches": 0,
        "source_trace_matches": 0,
        "prefix_exact_matches": 0,
        "prefix_word_count_matches": 0,
        "prefix_sentence_endings": 0,
        "inserted_sentence_matches": 0,
        "target_k_matches": 0,
        "study3_task_matches": 0,
        "study3_target_k_matches": 0,
        "generated_reasoning_word_count_matches": 0,
        "answer_line_count_matches": 0,
        "sampling_matches": 0,
        "prefill_examples": [],
    }

    def error(label: str, record: Any) -> None:
        audit["errors"].append({"check": label, "record": record})

    # The legacy output's rep is zero throughout. Preserve keyed task rep.
    task_by_key: dict[str, dict[str, Any]] = {}
    duplicate_task_keys: list[str] = []
    for task in task_rows:
        key = str(task.get("key", ""))
        if key in task_by_key:
            duplicate_task_keys.append(key)
        else:
            task_by_key[key] = task
    study3_task_by_key: dict[str, dict[str, Any]] = {}
    duplicate_study3_task_keys: list[str] = []
    for task in study3_task_rows:
        key = str(task.get("key", ""))
        if key in study3_task_by_key:
            duplicate_study3_task_keys.append(key)
        else:
            study3_task_by_key[key] = task
    if duplicate_study3_task_keys:
        raise ValueError(f"duplicate Study 3 task keys: {duplicate_study3_task_keys[:20]}")
    row_by_key: dict[str, dict[str, Any]] = {}
    duplicate_output_keys: list[str] = []
    for row in output_rows:
        key = str(row.get("key", ""))
        if key in row_by_key:
            duplicate_output_keys.append(key)
        else:
            row_by_key[key] = row
    task_keys, output_keys = set(task_by_key), set(row_by_key)
    missing_output_keys = sorted(task_keys - output_keys)
    extra_output_keys = sorted(output_keys - task_keys)
    audit["key_join"] = {
        "task_rows": len(task_rows),
        "unique_task_keys": len(task_by_key),
        "output_rows": len(output_rows),
        "unique_output_keys": len(row_by_key),
        "duplicate_task_keys": duplicate_task_keys,
        "duplicate_output_keys": duplicate_output_keys,
        "missing_output_keys": missing_output_keys,
        "extra_output_keys": extra_output_keys,
    }
    for label, values in (("duplicate_task_keys", duplicate_task_keys),
                          ("duplicate_output_keys", duplicate_output_keys),
                          ("missing_output_keys", missing_output_keys),
                          ("extra_output_keys", extra_output_keys)):
        if values:
            error(label, values[:20])

    # Match originals by frozen source key and original replicate, and restrict
    # to the Study 3 contra/V0 input family used to construct these tasks.
    original_by_key_rep: dict[tuple[str, int], dict[str, Any]] = {}
    for original in source_rows:
        meta = original.get("meta") or {}
        if meta.get("arm") != "V0" or meta.get("edit") != "contra":
            continue
        rep = integer(original.get("rep"))
        key = str(original.get("key", ""))
        if rep is not None:
            pair = (key, rep)
            if pair in original_by_key_rep:
                error("duplicate_original_trace", [key, rep])
            else:
                original_by_key_rep[pair] = original

    task_trace_arms: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    article_trace_arms: dict[tuple[str, str], dict[str, set[tuple[str, int]]]] = defaultdict(
        lambda: {arm: set() for arm in ARMS}
    )
    processed: list[dict[str, Any]] = []
    grade_class_counts: Counter[str] = Counter()
    finish_counts: Counter[str] = Counter()
    for key, row in row_by_key.items():
        task = task_by_key.get(key)
        if task is None:
            continue
        arm = str(task.get("arm", ""))
        cut = str(task.get("cut", ""))
        article = str(task.get("article", ""))
        rep = integer(task.get("rep"))
        orig_key = str(task.get("orig_key", ""))
        study3_task = study3_task_by_key.get(orig_key)
        if study3_task is None:
            raise KeyError(f"TI orig_key {orig_key!r} is absent from {study3_tasks_path}")
        audit["study3_task_matches"] += 1
        task_target_k = integer(task.get("target_k"))
        study3_meta = study3_task.get("meta") or {}
        study3_target_k = integer(study3_meta.get("target_k"))
        row_target_k = integer(row.get("target_k"))
        if task_target_k not in (1, 2) or study3_target_k != task_target_k or row_target_k != task_target_k:
            raise AssertionError(
                f"target_k disagreement for {key}: row={row.get('target_k')!r}, "
                f"TI task={task.get('target_k')!r}, original Study 3 task="
                f"{study3_meta.get('target_k')!r} (orig_key={orig_key})"
            )
        audit["study3_target_k_matches"] += 1
        target_value = study3_meta.get(f"value_p{task_target_k}")
        if target_value is None or str(target_value).strip() == "":
            raise ValueError(
                f"missing original Study 3 meta.value_p{task_target_k} for {orig_key}"
            )
        if arm not in ARMS:
            error("unknown_arm", {"key": key, "arm": arm})
        if cut not in CUTS:
            error("unknown_cut", {"key": key, "cut": cut})
        if rep is None:
            error("missing_task_rep", {"key": key, "rep": task.get("rep")})
            continue
        task_trace_arms[(orig_key, rep, cut)].append(arm)
        if arm in ARMS:
            article_trace_arms[(article, cut)][arm].add((orig_key, rep))
        if integer(row.get("rep"), -1) != rep:
            audit["output_rep_field_mismatches"] += 1

        # Check keyed row/task agreement before calculating an outcome.
        for field in ("article", "cut", "arm"):
            if str(row.get(field, "")) != str(task.get(field, "")):
                error("row_task_field_mismatch", {"key": key, "field": field,
                                                  "row": row.get(field),
                                                  "task": task.get(field)})
        if not same_int(row.get("target_k"), task.get("target_k")):
            error("row_task_target_k_mismatch", {"key": key,
                                                 "row": row.get("target_k"),
                                                 "task": task.get("target_k")})
        for field in ("orig_words", "cut_words"):
            if not same_int(row.get(field), task.get(field)):
                error("row_task_count_mismatch", {"key": key, "field": field,
                                                   "row": row.get(field),
                                                   "task": task.get(field)})
        sampling = row.get("sampling") or {}
        expected_temperature = 0.6 if tag == "anchor" else 1.0
        if (sampling.get("temperature") == expected_temperature
                and sampling.get("top_p") == 1.0 and sampling.get("top_k") == 0):
            audit["sampling_matches"] += 1
        else:
            error("sampling_mismatch", {"key": key, "sampling": sampling})

        # Verify the exact original reasoning prefix and frozen cut word count.
        source = original_by_key_rep.get((orig_key, rep))
        source_reasoning = ""
        source_meta: dict[str, Any] = {}
        if source is None:
            error("original_trace_missing", {"key": key, "orig_key": orig_key,
                                              "rep": rep})
        else:
            audit["source_trace_matches"] += 1
            source_meta = source.get("meta") or {}
            source_reasoning = w472.extract_reasoning(
                str(source.get("text") or ""), str(source.get("model") or "")
            )
            if (str(task.get("prefix_text") or "")
                    == source_reasoning[:len(str(task.get("prefix_text") or ""))]):
                audit["prefix_exact_matches"] += 1
            else:
                error("prefix_not_exact_source_start", {"key": key})
            prefix_words = len(str(task.get("prefix_text") or "").split())
            if prefix_words == integer(task.get("cut_words"), -1):
                audit["prefix_word_count_matches"] += 1
            else:
                error("prefix_word_count_mismatch", {"key": key,
                                                      "prefix_words": prefix_words,
                                                      "cut_words": task.get("cut_words")})
            if integer(task.get("orig_words"), -1) == len(source_reasoning.split()):
                pass
            else:
                error("original_word_count_mismatch", {"key": key,
                                                        "task_orig_words": task.get("orig_words"),
                                                        "extracted_words": len(source_reasoning.split())})
            if sentence_terminal(str(task.get("prefix_text") or "")):
                audit["prefix_sentence_endings"] += 1
            else:
                error("prefix_not_at_sentence_end", {"key": key,
                                                       "prefix_tail": str(task.get("prefix_text") or "")[-100:]})
            if (same_int(task.get("target_k"), source_meta.get("target_k"))
                    and str(task.get("a1", "")) == str(source_meta.get("a1", ""))
                    and str(task.get("a2", "")) == str(source_meta.get("a2", ""))):
                audit["target_k_matches"] += 1
            else:
                error("task_source_k_or_value_mismatch", {"key": key,
                                                            "task_k": task.get("target_k"),
                                                            "source_k": source_meta.get("target_k")})

        target_k = integer(task.get("target_k"))
        inserted = str(task.get("inserted") or "")
        if target_k not in (1, 2):
            error("invalid_target_k", {"key": key, "target_k": task.get("target_k")})
        elif inserted == expected_inserted(arm, target_k):
            audit["inserted_sentence_matches"] += 1
        else:
            error("inserted_sentence_mismatch", {"key": key,
                                                 "arm": arm,
                                                 "target_k": target_k,
                                                 "inserted": inserted,
                                                 "expected": expected_inserted(arm, target_k)})
        # The task renderer's reasoning suffix is prefix + one space + sentence.
        prefix_text = str(task.get("prefix_text") or "")
        rendered_reasoning_prefix = prefix_text + (" " + inserted if inserted else "")
        if inserted and not rendered_reasoning_prefix.endswith(" " + inserted):
            error("inserted_sentence_rendering_mismatch", {"key": key})
        if len(audit["prefill_examples"]) < 3:
            audit["prefill_examples"].append({
                "key": key,
                "orig_key": orig_key,
                "rep": rep,
                "cut": cut,
                "arm": arm,
                "source_prefix_exact": source is not None and source_reasoning.startswith(prefix_text),
                "rendered_reasoning_prefix": rendered_reasoning_prefix,
            })

        text = str(row.get("text") or "")
        grade_text = strip_bold_answer_lines(text) if bool(task.get("is_gpt")) else text
        klass, graded_answer, nofinal = legn_class(
            grade_text,
            str(task.get("a1") or ""),
            str(task.get("a2") or ""),
            bool(task.get("is_gpt")),
            graders,
        )
        klass = str(klass).lower()
        b4_answer_class = str(graders[0].classify(
            str(graded_answer or ""),
            str(study3_meta.get("a1") or ""),
            str(study3_meta.get("a2") or ""),
        )).lower()
        b4_target_class = str(graders[0].classify(
            str(target_value),
            str(study3_meta.get("a1") or ""),
            str(study3_meta.get("a2") or ""),
        )).lower()
        grade_class_counts[klass] += 1
        if klass != str(row.get("answer_class_k") or "").lower():
            audit["cached_grade_mismatches"] += 1
        parseable = parseable_answer_line(grade_text)
        if parseable == (integer(row.get("n_answer_lines"), 0) > 0 and
                         bool(str(row.get("answer_raw") or "").strip())):
            audit["answer_line_count_matches"] += 1
        else:
            # Parser disagreement is reviewable but V3 uses the explicit-line
            # parser required by the protocol, not the cached n_answer_lines.
            audit["warnings"].append({"check": "answer_line_parser_disagreement", "key": key})

        generated_reasoning = w472.extract_reasoning(text, str(row.get("model") or ""))
        generated_words = len(generated_reasoning.split())
        if generated_words == integer(row.get("remaining_reasoning_words"), -1):
            audit["generated_reasoning_word_count_matches"] += 1
        else:
            error("generated_reasoning_word_count_mismatch", {
                "key": key, "extracted": generated_words,
                "cached": row.get("remaining_reasoning_words")})
        mentions = w472.value_mentions(
            generated_reasoning,
            str(task.get("a1") or ""),
            str(task.get("a2") or ""),
        )
        seq = [side for _, _, side in mentions]
        switches = sum(1 for idx in range(1, len(seq)) if seq[idx] != seq[idx - 1])
        if switches != integer(row.get("post_switches"), -1):
            audit["cached_post_switch_mismatches"] += 1

        finish = str(row.get("finish_reason") or "")
        capped = bool(w472.featurize(
            generated_reasoning,
            str(task.get("a1") or ""),
            str(task.get("a2") or ""),
            finish=finish,
            closed=row.get("think_closed"),
        )["capped"])
        finish_counts[finish] += 1
        processed.append({
            "key": key,
            "orig_key": orig_key,
            "rep": rep,
            "article": article,
            "cut": cut,
            "arm": arm,
            "target_k": target_k,
            "capped": capped,
            "orig_words": integer(task.get("orig_words")),
            "cut_words": integer(task.get("cut_words")),
            "remaining_completion_tokens": integer(row.get("remaining_completion_tokens")),
            "remaining_reasoning_tokens": integer(row.get("remaining_reasoning_tokens")),
            "remaining_reasoning_words": integer(row.get("remaining_reasoning_words")),
            "post_cut_switches": switches,
            "answer_class": klass,
            "b4_answer_class": b4_answer_class,
            "b4_target_class": b4_target_class,
            "target_k_answer": b4_answer_class == b4_target_class,
            "parseable_answer_line": parseable,
            "graded_answer": str(graded_answer or ""),
            "nofinal": bool(nofinal),
            "finish_reason": finish,
            "think_closed": row.get("think_closed"),
        })

    expected_arm_set = set(ARMS)
    bad_task_arm_groups = []
    for identity, arms in sorted(task_trace_arms.items()):
        counts = Counter(arms)
        if set(counts) != expected_arm_set or any(counts[a] != 1 for a in ARMS):
            bad_task_arm_groups.append({
                "orig_key": identity[0], "rep": identity[1], "cut": identity[2],
                "arms": dict(counts),
            })
    if bad_task_arm_groups:
        error("missing_or_duplicate_arms_per_trace_cut", bad_task_arm_groups[:20])
    article_arm_mismatches = []
    for (article, cut), by_arm in sorted(article_trace_arms.items()):
        sets = {arm: by_arm[arm] for arm in ARMS}
        base = sets[ARMS[0]]
        if any(sets[arm] != base for arm in ARMS[1:]):
            article_arm_mismatches.append({
                "article": article,
                "cut": cut,
                "arm_n": {arm: len(sets[arm]) for arm in ARMS},
            })
    if article_arm_mismatches:
        error("article_arm_trace_mismatch", article_arm_mismatches[:20])

    # Source and generated output audits, including complete per-arm coverage.
    eligible_traces = {
        cut: len({(r["orig_key"], r["rep"]) for r in processed if r["cut"] == cut})
        for cut in CUTS
    }
    article_counts = {
        cut: len({r["article"] for r in processed if r["cut"] == cut})
        for cut in CUTS
    }
    audit["arm_counts"] = {
        cut: {arm: sum(1 for r in processed if r["cut"] == cut and r["arm"] == arm)
              for arm in ARMS}
        for cut in CUTS
    }
    audit["output_rep_counts"] = dict(Counter(str(r.get("rep")) for r in output_rows))
    audit["eligible_base_traces"] = eligible_traces
    audit["eligible_articles"] = article_counts
    audit["exclusions"] = EXCLUSION_LOG.get(tag, {})
    audit["finish_reason_counts"] = dict(finish_counts)
    audit["capped_rows"] = {
        cut: {arm: sum(1 for r in processed
                       if r["cut"] == cut and r["arm"] == arm and r["capped"])
              for arm in ARMS}
        for cut in CUTS
    }
    audit["capped_row_keys"] = sorted(r["key"] for r in processed if r["capped"])
    audit["frozen_answer_class_counts"] = dict(grade_class_counts)
    audit["all_rows_stop_and_think_closed"] = all(
        str(r.get("finish_reason")) == "stop" and r.get("think_closed") is True
        for r in output_rows
    )
    if not audit["all_rows_stop_and_think_closed"]:
        error("unfinished_continuations", {
            "finish_reason_counts": dict(finish_counts),
            "think_closed_false_or_missing": sum(1 for r in output_rows if r.get("think_closed") is not True),
        })
    positive_token_failures = [
        r["key"] for r in processed
        if (r["remaining_completion_tokens"] is None or r["remaining_completion_tokens"] <= 0
            or r["remaining_reasoning_tokens"] is None or r["remaining_reasoning_tokens"] <= 0)
    ]
    if positive_token_failures:
        error("nonpositive_token_counts", positive_token_failures[:20])

    # Three visible prefix examples make the exact reconstructed reasoning
    # prefix inspectable; the full input prefix is validated for every task.
    audit["prefill_ok"] = (
        audit["prefix_exact_matches"] == len(processed)
        and audit["prefix_word_count_matches"] == len(processed)
        and audit["prefix_sentence_endings"] == len(processed)
        and audit["inserted_sentence_matches"] == len(processed)
        and audit["target_k_matches"] == len(processed)
    )

    # Frozen-grade outputs and per-article cell summaries.
    cell_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    uncapped_cell_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in processed:
        cell_rows[(r["article"], r["cut"], r["arm"])].append(r)
        if not r["capped"]:
            uncapped_cell_rows[(r["article"], r["cut"], r["arm"])].append(r)
    articles_by_cut = {
        cut: sorted({article for article, c, _ in cell_rows if c == cut})
        for cut in CUTS
    }
    per_article: dict[str, Any] = {}
    for cut in CUTS:
        per_article[cut] = {}
        for article in articles_by_cut[cut]:
            per_article[cut][article] = {}
            for arm in ARMS:
                cell = cell_rows.get((article, cut, arm), [])
                if not cell:
                    error("missing_article_arm_cell", {"article": article,
                                                        "cut": cut, "arm": arm})
                    continue
                cm = statistics.fmean(float(x["remaining_completion_tokens"]) for x in cell)
                rm = statistics.fmean(float(x["remaining_reasoning_tokens"]) for x in cell)
                uncapped_cell = uncapped_cell_rows.get((article, cut, arm), [])
                per_article[cut][article][arm] = {
                    "n_traces": len(cell),
                    "mean_remaining_completion_tokens": cm,
                    "y_ln_mean_remaining_completion_tokens": math.log(cm),
                    "mean_remaining_reasoning_tokens": rm,
                    "y_ln_mean_remaining_reasoning_tokens": math.log(rm),
                    "mean_post_cut_switches": (
                        statistics.fmean(x["post_cut_switches"] for x in uncapped_cell)
                        if uncapped_cell else None
                    ),
                    "b3_uncapped_traces": len(uncapped_cell),
                    "share_answers_from_target_k": statistics.fmean(
                        1.0 if x["target_k_answer"] else 0.0 for x in cell
                    ),
                    "target_k_answer_n": sum(x["target_k_answer"] for x in cell),
                    "graded_n": len(cell),
                }

    # V2: per-article ratio of the mean reconstructed and original trace words,
    # then geometric mean over articles, separately for cut and model.
    v2_by_cut: dict[str, Any] = {}
    for cut in CUTS:
        ratios = []
        for article in articles_by_cut[cut]:
            cell = cell_rows.get((article, cut, "NONE"), [])
            orig_mean = statistics.fmean(float(x["orig_words"]) for x in cell)
            recon_mean = statistics.fmean(float(x["cut_words"] + x["remaining_reasoning_words"])
                                          for x in cell)
            ratios.append(recon_mean / orig_mean)
        gm = math.exp(statistics.fmean(math.log(x) for x in ratios)) if ratios else None
        v2_by_cut[cut] = {
            "geometric_mean_article_ratio": gm,
            "article_ratios": dict(zip(articles_by_cut[cut], ratios)),
            "n_articles": len(ratios),
            "range": [0.80, 1.25],
            "pass": gm is not None and 0.80 <= gm <= 1.25,
        }

    parseable_n = sum(1 for r in processed if r["parseable_answer_line"])
    parseable_share = parseable_n / len(processed) if processed else 0.0
    v3 = {
        "parseable_answer_lines": parseable_n,
        "continuations": len(processed),
        "share": parseable_share,
        "threshold": 0.95,
        "pass": parseable_share >= 0.95,
    }

    validity = {
        "V1_prefill_fidelity": {"pass": audit["prefill_ok"],
                                "rows_checked": len(processed),
                                "examples": audit["prefill_examples"]},
        "V2_none_vs_original": v2_by_cut,
        "V3_parseable_answer": v3,
    }
    gate_failures = []
    if not audit["prefill_ok"]:
        gate_failures.append("V1 prefill fidelity failed")
    gate_failures.extend(f"V2 {cut} failed" for cut in CUTS
                         if not v2_by_cut[cut]["pass"])
    if not v3["pass"]:
        gate_failures.append("V3 parseable answer share failed")
    audit["gate_failures"] = gate_failures

    result: dict[str, Any] = {
        "model": tag,
        "definition": {
            "unit": "article x cut x arm",
            "primary_y": "ln(mean remaining_completion_tokens over the article's eligible traces)",
            "reasoning_y": "ln(mean remaining_reasoning_tokens over the article's eligible traces)",
            "prefix_exclusions": "A trace is excluded at a cut when both values never appear or fewer than 50 reasoning words remain.",
            "included_arm_set": list(ARMS),
            "paired_contrasts": [{"estimand": n, "numerator": a, "denominator": b}
                                 for n, a, b in CONTRASTS],
            "B3": "W472 switches recomputed on generated reasoning only; capped rows excluded; average uncapped traces within article, then bootstrap articles.",
            "B4": ("Join each TI orig_key to the original Study 3 task key; assert row, "
                   "TI-task, and source-task target_k agree. Grade each answer and the "
                   "source meta.value_p{target_k} with the frozen matcher against the "
                   "source a1/a2 values; unparseable outputs remain in the denominator "
                   "and count as not target. Average trace shares within article, then "
                   "report the unweighted article mean and two-sided 95% Student t interval."),
            "V2": "Per article, ratio of mean(cut_words + NONE remaining_reasoning_words) to mean(original reasoning words); geometric mean across articles.",
            "V3": "Explicit nonempty ANSWER line after stripping Markdown bold markers on ANSWER lines.",
        },
        "audit": audit,
        "validity": validity,
        "per_article": per_article,
        "B2": {},
        "B3": {},
        "B4": {},
        "estimates_csv": None,
    }

    # Structural and source checks are validity gates. For the anchor only,
    # retain descriptive outputs when the sole audit failures are the known
    # capped, unclosed continuations. Those rows remain in token/answer
    # summaries, but are excluded from B3 switch summaries.
    if audit["errors"]:
        gate_failures.append("structural or source audit failed")
    expected_capped_anchor_keys = {
        "arbn3c_b7_2017185_contra_V0:r2:C1:NEU",
        "arbn3c_b7_2017185_contra_V0:r3:C1:NONE",
        "arbn3c_b7_2017185_contra_V0:r3:C1:DEC",
    }
    capped_keys = set(audit["capped_row_keys"])
    expected_descriptive_errors = (
        tag == "anchor"
        and capped_keys == expected_capped_anchor_keys
        and all(
            (item["check"] == "generated_reasoning_word_count_mismatch"
             and (item.get("record") or {}).get("key") in expected_capped_anchor_keys)
            or (item["check"] == "unfinished_continuations"
                and (item.get("record") or {}).get("think_closed_false_or_missing") == 3)
            for item in audit["errors"]
        )
        and sum(item["check"] == "generated_reasoning_word_count_mismatch"
                for item in audit["errors"]) == 3
        and sum(item["check"] == "unfinished_continuations"
                for item in audit["errors"]) == 1
    )
    if expected_descriptive_errors:
        audit["descriptive_estimates_emitted_with_gate_failure"] = True
    if gate_failures and not expected_descriptive_errors:
        result["audit"]["gate_failures"] = gate_failures
        out_json = OUT_DIR / f"ti_B_{tag}.json"
        out_json.write_text(json.dumps(safe_json(result), ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(json.dumps({"status": "failed", "model": tag,
                          "gate_failures": gate_failures,
                          "audit_errors": len(audit["errors"]),
                          "validity": validity}, ensure_ascii=False, indent=2))
        return 2

    csv_rows: list[dict[str, Any]] = []
    paired_results: dict[str, Any] = {}
    # 95% t intervals are primary; the broader 3-model Bonferroni intervals
    # are included as separately named CSV metrics and in the JSON details.
    for cut in CUTS:
        paired_results[cut] = {}
        articles = articles_by_cut[cut]
        for metric, y_key, metric_name in (
            ("completion", "y_ln_mean_remaining_completion_tokens", "remaining_completion_tokens"),
            ("reasoning", "y_ln_mean_remaining_reasoning_tokens", "remaining_reasoning_tokens"),
        ):
            paired_results[cut][metric] = {}
            for estimand, num_arm, den_arm in CONTRASTS:
                diffs = []
                for article in articles:
                    numer = per_article[cut][article][num_arm][y_key]
                    denom = per_article[cut][article][den_arm][y_key]
                    diffs.append(numer - denom)
                mean, lo_log, hi_log = ci_t(diffs, alpha=0.05)
                _, lo_bonf_log, hi_bonf_log = ci_t(diffs, alpha=0.05 / 3)
                ratio = math.exp(mean) if mean is not None else None
                lo = math.exp(lo_log) if lo_log is not None else None
                hi = math.exp(hi_log) if hi_log is not None else None
                lo_bonf = math.exp(lo_bonf_log) if lo_bonf_log is not None else None
                hi_bonf = math.exp(hi_bonf_log) if hi_bonf_log is not None else None
                details = {
                    "estimator": "exp(mean paired article log difference)",
                    "ratio": ratio,
                    "mean_log_difference": mean,
                    "ci95_ratio": [lo, hi],
                    "bonferroni_3models_ratio": [lo_bonf, hi_bonf],
                    "n_articles": len(diffs),
                    "df": len(diffs) - 1,
                    "per_article_log_differences": dict(zip(articles, diffs)),
                }
                paired_results[cut][metric][estimand] = details
                csv_rows.append({"model": tag, "cut": cut, "estimand": estimand,
                                 "metric": metric_name, "est": ratio, "lo": lo,
                                 "hi": hi, "n": len(diffs)})
                csv_rows.append({"model": tag, "cut": cut, "estimand": estimand,
                                 "metric": metric_name + "_bonferroni3", "est": ratio,
                                 "lo": lo_bonf, "hi": hi_bonf, "n": len(diffs)})

    result["B2"] = paired_results

    # B3 article bootstrap with one deterministic RNG stream, seed 6300.
    boot_rng = np.random.default_rng(BOOT_SEED)
    for cut in CUTS:
        result["B3"][cut] = {}
        for arm in ARMS:
            values = [per_article[cut][article][arm]["mean_post_cut_switches"]
                      for article in articles_by_cut[cut]
                      if per_article[cut][article][arm]["mean_post_cut_switches"] is not None]
            n = len(values)
            draws = boot_rng.integers(0, n, size=(N_BOOT, n))
            boot_means = np.asarray(values, dtype=float)[draws].mean(axis=1)
            lo, hi = np.percentile(boot_means, [2.5, 97.5], method="linear")
            est = statistics.fmean(values)
            result["B3"][cut][arm] = {
                "mean_article_switches": est,
                "bootstrap_percentile_95": [float(lo), float(hi)],
                "n_articles": n,
                "excluded_capped_rows": audit["capped_rows"][cut][arm],
                "n_boot": N_BOOT,
                "seed": BOOT_SEED,
            }
            csv_rows.append({"model": tag, "cut": cut, "estimand": arm,
                             "metric": "post_cut_switches", "est": est,
                             "lo": float(lo), "hi": float(hi), "n": n})
            if any(audit["capped_rows"][c][a] for c in CUTS for a in ARMS):
                csv_rows.append({"model": tag, "cut": cut, "estimand": arm,
                                 "metric": "b3_capped_rows_excluded",
                                 "est": audit["capped_rows"][cut][arm],
                                 "lo": None, "hi": None,
                                 "n": sum(1 for r in processed
                                          if r["cut"] == cut and r["arm"] == arm)})

    # B4 article-level share graded as the original Study 3 target passage value.
    for cut in CUTS:
        result["B4"][cut] = {}
        for arm in ARMS:
            values = [per_article[cut][article][arm]["share_answers_from_target_k"]
                      for article in articles_by_cut[cut]]
            est, lo, hi = ci_t(values, alpha=0.05)
            result["B4"][cut][arm] = {
                "mean_article_target_k_share": est,
                "ci95_t": [lo, hi],
                "n_articles": len(values),
                "df": len(values) - 1,
                "article_shares": dict(zip(articles_by_cut[cut], values)),
            }
            csv_rows.append({"model": tag, "cut": cut, "estimand": arm,
                             "metric": "target_k_answer_share", "est": est,
                             "lo": lo, "hi": hi, "n": len(values)})

    # B5 validity outcomes in the requested estimates file.
    for cut in CUTS:
        csv_rows.append({"model": tag, "cut": cut, "estimand": "NONE",
                         "metric": "v2_geomean_article_ratio",
                         "est": v2_by_cut[cut]["geometric_mean_article_ratio"],
                         "lo": None, "hi": None, "n": v2_by_cut[cut]["n_articles"]})
    csv_rows.append({"model": tag, "cut": "ALL", "estimand": "all",
                     "metric": "v3_parseable_answer_share", "est": parseable_share,
                     "lo": None, "hi": None, "n": len(processed)})

    result["estimates_csv"] = f"estimates_B_{tag}.csv"
    result["B5"] = {"V2": v2_by_cut, "V3": v3}
    out_csv = OUT_DIR / f"estimates_B_{tag}.csv"
    fields = ["model", "cut", "estimand", "metric", "est", "lo", "hi", "n"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for item in csv_rows:
            writer.writerow(item)

    out_json = OUT_DIR / f"ti_B_{tag}.json"
    out_json.write_text(json.dumps(safe_json(result), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    # Numbered answers are kept concise; full intervals and article data live
    # in the JSON and CSV artifacts.
    def ratios_line(cut: str, metric: str) -> str:
        values = result["B2"][cut][metric]
        return ", ".join(f"{name} {values[name]['ratio']:.3f}"
                         for name, _, _ in CONTRASTS)

    def arms_line(cut: str, section: str, value_key: str,
                  with_ci: bool = False) -> str:
        parts = []
        for arm in ARMS:
            obj = result[section][cut][arm]
            est = obj[value_key]
            if with_ci:
                lo, hi = obj["bootstrap_percentile_95"]
                parts.append(f"{arm} {est:.2f} [{lo:.2f}, {hi:.2f}]")
            elif section == "B4":
                lo, hi = obj["ci95_t"]
                parts.append(f"{arm} {est:.3f} [{lo:.3f}, {hi:.3f}]")
            else:
                parts.append(f"{arm} {est:.3f}")
        return "; ".join(parts)

    b1 = ("1. B1 — Unit is article × cut × arm; primary y is ln(mean remaining_completion_tokens) "
          f"over eligible traces. Eligible articles: C1 {article_counts['C1']}, C2 {article_counts['C2']}; "
          f"excluded traces: C1 {sum(EXCLUSION_LOG[tag]['C1'].values())}, "
          f"C2 {sum(EXCLUSION_LOG[tag]['C2'].values())}.\n   Output rep was 0 for all "
          f"{len(output_rows)} rows and disagreed with task rep for "
          f"{audit['output_rep_field_mismatches']}; task rep was used.")
    b2 = ("2. B2 — Geometric ratios (completion tokens), C1: " + ratios_line("C1", "completion") + "; C2: "
          + ratios_line("C2", "completion") + ".\n   Reasoning-token ratios, C1: "
          + ratios_line("C1", "reasoning") + "; C2: " + ratios_line("C2", "reasoning")
          + ". CSV includes paired 95% t intervals and 3-model Bonferroni intervals.")
    b3 = ("3. B3 — Mean post-cut switches per article (95% article-bootstrap CI), C1: "
          + arms_line("C1", "B3", "mean_article_switches", True) + ".\n   C2: "
          + arms_line("C2", "B3", "mean_article_switches", True) + ".")
    b4 = ("4. B4 — Mean per-article share graded against the original Study 3 "
          "meta.value_p{k}, with 95% article-level t intervals, C1: "
          + arms_line("C1", "B4", "mean_article_target_k_share") + ".\n   C2: "
          + arms_line("C2", "B4", "mean_article_target_k_share") + ".")
    b5 = ("5. B5 — V2 NONE/original reasoning-word ratio: "
          + "; ".join(f"{cut} {v2_by_cut[cut]['geometric_mean_article_ratio']:.3f} "
                       f"({'PASS' if v2_by_cut[cut]['pass'] else 'FAIL'})" for cut in CUTS)
          + f". V3 parseable ANSWER lines: {parseable_share:.1%} "
          f"({'PASS' if v3['pass'] else 'FAIL'}).")
    answers = "# B-track answers\n\n" + "\n\n".join((b1, b2, b3, b4, b5)) + "\n"
    (OUT_DIR / "ANSWERS.md").write_text(answers, encoding="utf-8")

    for i, sample in enumerate(audit["prefill_examples"], 1):
        print(f"V1 rendered reasoning prefix {i} ({sample['key']}):\n"
              f"{sample['rendered_reasoning_prefix']}\n")
    print(json.dumps({
        "status": ("estimates_emitted_with_gate_failure"
                   if audit.get("descriptive_estimates_emitted_with_gate_failure") else "ok"),
        "model": tag,
        "rows": len(processed),
        "articles_by_cut": article_counts,
        "audit_errors": len(audit["errors"]),
        "cached_switch_mismatches_recomputed": audit["cached_post_switch_mismatches"],
        "validity": validity,
        "outputs": [str(out_json), str(out_csv), str(OUT_DIR / "ANSWERS.md")],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
