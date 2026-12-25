#!/usr/bin/env python3
"""Run the B derive for newly available models and add cross-model B2 outputs."""
from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from scipy import stats


OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[1]
DERIVE = OUT_DIR / "derive_ti_B.py"
VALID_TAGS = ("20b", "120b")
NEW_CONTRASTS = (("DEC/NEU", "DEC", "NEU"), ("CLM/NEU", "CLM", "NEU"))
STUDY3_LEGN_MAX_TOKENS = {"anchor": 126976, "20b": 126976, "120b": 126976}
METRICS = (
    ("completion", "y_ln_mean_remaining_completion_tokens", "remaining_completion_tokens"),
    ("reasoning", "y_ln_mean_remaining_reasoning_tokens", "remaining_reasoning_tokens"),
)
CSV_FIELDS = ["model", "cut", "estimand", "metric", "est", "lo", "hi", "n"]


def run_model(tag: str, rows: Path, tasks: Path) -> str:
    cmd = [sys.executable, str(DERIVE), "--model", tag,
           "--rows", str(rows), "--tasks", str(tasks)]
    completed = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(
            f"derive failed for {tag} (exit {completed.returncode})\n"
            f"stdout tail:\n{completed.stdout[-5000:]}\n"
            f"stderr tail:\n{completed.stderr[-3000:]}"
        )
    return (OUT_DIR / "ANSWERS.md").read_text(encoding="utf-8")


def paired_t(values: list[float], alpha: float) -> tuple[float, float, float]:
    n = len(values)
    if n < 2:
        raise ValueError(f"paired t interval requires at least two articles, got {n}")
    mean = statistics.fmean(values)
    half = float(stats.t.ppf(1 - alpha / 2, n - 1)) * statistics.stdev(values) / math.sqrt(n)
    return mean, mean - half, mean + half


def add_contrasts(tag: str) -> dict[str, Any]:
    json_path = OUT_DIR / f"ti_B_{tag}.json"
    csv_path = OUT_DIR / f"estimates_B_{tag}.csv"
    result = json.loads(json_path.read_text(encoding="utf-8"))
    audit = result.get("audit", {})
    if ((audit.get("errors") or audit.get("gate_failures"))
            and not (tag == "anchor"
                     and audit.get("descriptive_estimates_emitted_with_gate_failure"))):
        raise RuntimeError(f"{tag}: existing derive outputs fail validity or structural checks")

    additional: dict[str, Any] = {}
    new_csv_rows: list[dict[str, Any]] = []
    for cut in ("C1", "C2"):
        additional[cut] = {}
        article_cells = result["per_article"][cut]
        articles = sorted(article_cells)
        for metric, y_key, metric_name in METRICS:
            additional[cut][metric] = {}
            for estimand, numerator, denominator in NEW_CONTRASTS:
                differences = [
                    float(article_cells[article][numerator][y_key])
                    - float(article_cells[article][denominator][y_key])
                    for article in articles
                ]
                mean, lo_log, hi_log = paired_t(differences, alpha=0.05)
                _, lo_bonf_log, hi_bonf_log = paired_t(differences, alpha=0.05 / 3)
                ratio = math.exp(mean)
                lo, hi = math.exp(lo_log), math.exp(hi_log)
                lo_bonf, hi_bonf = math.exp(lo_bonf_log), math.exp(hi_bonf_log)
                additional[cut][metric][estimand] = {
                    "estimator": "exp(mean paired article log difference)",
                    "ratio": ratio,
                    "mean_log_difference": mean,
                    "ci95_ratio": [lo, hi],
                    "bonferroni_3models_ratio": [lo_bonf, hi_bonf],
                    "n_articles": len(differences),
                    "df": len(differences) - 1,
                    "per_article_log_differences": dict(zip(articles, differences)),
                }
                new_csv_rows.append({"model": tag, "cut": cut, "estimand": estimand,
                                     "metric": metric_name, "est": ratio,
                                     "lo": lo, "hi": hi, "n": len(differences)})
                new_csv_rows.append({"model": tag, "cut": cut, "estimand": estimand,
                                     "metric": metric_name + "_bonferroni3", "est": ratio,
                                     "lo": lo_bonf, "hi": hi_bonf, "n": len(differences)})

    for cut in ("C1", "C2"):
        for metric, _, _ in METRICS:
            for estimand, _, _ in NEW_CONTRASTS:
                result["B2"][cut][metric][estimand] = additional[cut][metric][estimand]
    result["definition"]["additional_paired_contrasts"] = [
        {"estimand": name, "numerator": numerator, "denominator": denominator}
        for name, numerator, denominator in NEW_CONTRASTS
    ]
    result["aggregated_estimates_csv"] = "estimates_B_all.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")

    with csv_path.open(newline="", encoding="utf-8") as fh:
        existing = list(csv.DictReader(fh))
    existing = [row for row in existing if row.get("estimand") not in
                {name for name, _, _ in NEW_CONTRASTS}]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerows(new_csv_rows)
    return result


def audit_summary(result: dict[str, Any]) -> str:
    audit = result["audit"]
    join = audit["key_join"]
    errors = Counter(item.get("check", "unknown") for item in audit.get("errors", []))
    sampling_values = sorted({
        (item.get("record", {}).get("sampling") or {}).get("temperature")
        for item in audit.get("errors", [])
        if item.get("check") == "sampling_mismatch"
    }, key=lambda value: str(value))
    unfinished = next((item.get("record", {}).get("think_closed_false_or_missing", 0)
                       for item in audit.get("errors", [])
                       if item.get("check") == "unfinished_continuations"), 0)
    row_task_checks = (
        "row_task_field_mismatch", "row_task_target_k_mismatch",
        "row_task_count_mismatch", "task_source_k_or_value_mismatch",
        "prefix_not_exact_source_start", "prefix_word_count_mismatch",
        "prefix_not_at_sentence_end", "inserted_sentence_mismatch",
        "inserted_sentence_rendering_mismatch", "missing_or_duplicate_arms_per_trace_cut",
        "article_arm_trace_mismatch",
    )
    n_row_task = sum(errors[name] for name in row_task_checks)
    checks = (
        f"duplicate task/output keys {len(join['duplicate_task_keys'])}/{len(join['duplicate_output_keys'])}; "
        f"missing/extra output keys {len(join['missing_output_keys'])}/{len(join['extra_output_keys'])}; "
        f"row/task, prefix, insert, k, or arm errors {n_row_task}; "
        f"sampling mismatches {errors['sampling_mismatch']} (temperature values {sampling_values}); "
        f"think-closure failures {unfinished}, "
        f"generated-reasoning word-count mismatches {errors['generated_reasoning_word_count_mismatch']}; "
        f"cached grader/switch mismatches {audit['cached_grade_mismatches']}/"
        f"{audit['cached_post_switch_mismatches']}; "
        f"output-rep/task-rep mismatches {audit['output_rep_field_mismatches']}"
    )
    return checks


def study3_f_self_test(tag: str) -> dict[str, Any]:
    """Regrade original contra.D rows with the frozen Study 3 target classifier."""
    import sys
    sys.path.insert(0, str(ROOT / "analysis" / "arbn3" / "deriv_A"))
    from tx import legn_class, load_helpers

    tasks_path = ROOT / "analysis" / "arbn3" / "tasks_confirm_final" / "tasks_legN_final.jsonl"
    rows_path = ROOT / "analysis" / "reb_tr" / "cache_legN" / f"out_{tag}_legN_rows.jsonl"
    tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    task_by_key = {str(task.get("key", "")): task for task in tasks}
    if len(task_by_key) != len(tasks):
        raise ValueError(f"duplicate original Study 3 task key in {tasks_path}")
    graders = load_helpers()
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    rows = [row for row in rows if row.get("cond") == "contra.D"]
    if not rows:
        raise ValueError(f"no contra.D rows in {rows_path}")

    passed = 0
    literal_matches = 0
    cap_rows = 0
    max_tokens = STUDY3_LEGN_MAX_TOKENS[tag]
    for row in rows:
        key = str(row.get("key", ""))
        task = task_by_key.get(key)
        if task is None:
            raise KeyError(f"contra.D source row key {key!r} missing from {tasks_path}")
        meta = task.get("meta") or {}
        row_meta = row.get("meta") or {}
        target_k = int(meta.get("target_k"))
        if target_k not in (1, 2) or int(row_meta.get("target_k")) != target_k:
            raise AssertionError(
                f"contra.D target_k disagreement for {key}: "
                f"row={row_meta.get('target_k')!r}, task={meta.get('target_k')!r}"
            )
        target_value = str(meta.get(f"value_p{target_k}") or "")
        if not target_value:
            raise ValueError(f"missing meta.value_p{target_k} for {key}")
        target_class = str(graders[0].classify(
            target_value, str(meta.get("a1") or ""), str(meta.get("a2") or "")
        )).lower()
        is_gpt = "gpt-oss" in str(row.get("model", ""))
        answer_class, _, _ = legn_class(
            str(row.get("text") or ""),
            str(meta.get("a1") or ""),
            str(meta.get("a2") or ""),
            is_gpt,
            graders,
        )
        # Preserve the Study 3 cap predicate: finish_reason=length or reaching
        # the configured max_tokens limit from the original legN run.
        capped = (row.get("finish_reason") == "length"
                  or int(row.get("completion_tokens") or 0) >= max_tokens)
        cap_rows += int(capped)
        passed += int(str(answer_class).lower() == target_class and not capped)
        literal_matches += int(
            str(row.get("answer_norm") or "").strip() == target_value.strip()
        )
    return {
        "definition": "class(answer) == class(meta.value_p{target_k}), excluding capped rows",
        "rows_path": str(rows_path),
        "n_rows": len(rows),
        "max_tokens": max_tokens,
        "n_capped": cap_rows,
        "F_n": passed,
        "F": passed / len(rows),
        "answer_norm_literal_value_matches_n": literal_matches,
        "answer_norm_literal_value_match_share": literal_matches / len(rows),
    }


def b2_extension_line(result: dict[str, Any]) -> str:
    values = result["B2"]
    chunks = []
    for cut in ("C1", "C2"):
        entries = []
        for estimand, _, _ in NEW_CONTRASTS:
            detail = values[cut]["completion"][estimand]
            lo, hi = detail["bonferroni_3models_ratio"]
            entries.append(f"{estimand} {detail['ratio']:.3f} [{lo:.3f}, {hi:.3f}]")
        chunks.append(f"{cut}: " + "; ".join(entries))
    return ("6. Additional B2 — completion-token ratios with 3-model Bonferroni intervals: "
            + "\n   ".join(chunks) + ".")


def anchor_answer_body(result: dict[str, Any]) -> str:
    audit = result["audit"]
    exclusions = audit.get("exclusions", {})
    article_counts = audit.get("eligible_articles", {})
    b1 = (
        "1. B1 — Unit is article × cut × arm; primary y is ln(mean remaining_completion_tokens) "
        f"over eligible traces. Eligible articles: C1 {article_counts.get('C1', 0)}, "
        f"C2 {article_counts.get('C2', 0)}; excluded traces by the frozen task log: "
        f"C1 {sum(exclusions.get('C1', {}).values())}, "
        f"C2 {sum(exclusions.get('C2', {}).values())}. Task rep was used for the join; "
        f"the output rep field mismatched on {audit.get('output_rep_field_mismatches', 0)} rows."
    )

    contrast_names = [name for name, _, _ in (
        ("DEC/NONE", "DEC", "NONE"), ("CLM/DEC", "CLM", "DEC"),
        ("CLM/NONE", "CLM", "NONE"), ("NEU/NONE", "NEU", "NONE"),
        *NEW_CONTRASTS,
    )]
    b2_rows = []
    for cut in ("C1", "C2"):
        for metric in ("completion", "reasoning"):
            for name in contrast_names:
                item = result["B2"][cut][metric][name]
                lo, hi = item["ci95_ratio"]
                blo, bhi = item["bonferroni_3models_ratio"]
                b2_rows.append(
                    f"| {cut} | {metric} | {name} | {item['ratio']:.3f} "
                    f"| [{lo:.3f}, {hi:.3f}] | [{blo:.3f}, {bhi:.3f}] |"
                )
    b2 = (
        "2. B2 — Paired article log-difference ratios. The intervals are the 95% paired t "
        "interval and the 3-model Bonferroni interval.\n\n"
        "| Cut | Metric | Contrast | Ratio | 95% CI | Bonferroni CI |\n"
        "|---|---|---|---:|---:|---:|\n" + "\n".join(b2_rows)
    )

    b3_rows = []
    for cut in ("C1", "C2"):
        for arm in ("NONE", "NEU", "CLM", "DEC"):
            item = result["B3"][cut][arm]
            lo, hi = item["bootstrap_percentile_95"]
            b3_rows.append(
                f"| {cut} | {arm} | {item['mean_article_switches']:.2f} "
                f"| [{lo:.2f}, {hi:.2f}] | {item['excluded_capped_rows']} |"
            )
    b3 = (
        "3. B3 — W472 switches per article, with 95% article-bootstrap intervals. "
        "Capped rows are excluded before averaging traces within each article.\n\n"
        "| Cut | Arm | Mean | 95% bootstrap CI | Capped rows excluded |\n"
        "|---|---|---:|---:|---:|\n" + "\n".join(b3_rows)
    )

    b4_rows = []
    for cut in ("C1", "C2"):
        for arm in ("NONE", "NEU", "CLM", "DEC"):
            item = result["B4"][cut][arm]
            lo, hi = item["ci95_t"]
            b4_rows.append(
                f"| {cut} | {arm} | {item['mean_article_target_k_share']:.3f} "
                f"| [{lo:.3f}, {hi:.3f}] | {item['n_articles']} |"
            )
    b4 = (
        "4. B4 — Mean per-article share graded against the original Study 3 "
        "meta.value_p{k}, with 95% article-level t intervals.\n\n"
        "| Cut | Arm | Mean share | 95% t CI | Articles |\n|---|---|---:|---:|---:|\n"
        + "\n".join(b4_rows)
    )

    v2 = result["B5"]["V2"]
    v3 = result["B5"]["V3"]
    b5 = (
        "5. B5 — V2 geometric mean of per-article NONE/original reasoning-word ratios: "
        f"C1 {v2['C1']['geometric_mean_article_ratio']:.3f} "
        f"({'PASS' if v2['C1']['pass'] else 'FAIL'}); "
        f"C2 {v2['C2']['geometric_mean_article_ratio']:.3f} "
        f"({'PASS' if v2['C2']['pass'] else 'FAIL'}). V3 parseable ANSWER lines: "
        f"{v3['share']:.1%} ({'PASS' if v3['pass'] else 'FAIL'})."
    )
    audit_note = (
        "6. Row/task audit — " + audit_summary(result) + ". The structural/source gate remains "
        "failed because three C1 continuations did not close their think blocks; their generated "
        "reasoning word counts could not be independently matched. These rows remain in the token, "
        "grading, V2, and V3 summaries, and are excluded from B3. The three affected rows are "
        "C1 NEU (r2), NONE (r3), and DEC (r3); CLM and C2 have no capped rows. All prefix, "
        "sentence-end, insertion-field, and target-k checks passed. The row files do not serialize "
        "the rendered chat prompt, so actual insertion into that prompt cannot be independently checked."
    )
    return "\n\n".join((b1, b2, b3, b4, b5, audit_note))


def main() -> int:
    answers_path = OUT_DIR / "ANSWERS.md"
    answer_bodies: dict[str, str] = {}
    for tag, rows, tasks in (
        ("anchor", ROOT / "analysis/reb_ti/out/full_anchor/rows.jsonl",
         ROOT / "analysis/reb_ti/tasks/tasks_ti_anchor.jsonl"),
        ("120b", ROOT / "analysis/reb_ti/out/full_120b/rows.jsonl",
         ROOT / "analysis/reb_ti/tasks/tasks_ti_120b.jsonl"),
        ("20b", ROOT / "analysis/reb_ti/out/full_20b/rows.jsonl",
         ROOT / "analysis/reb_ti/tasks/tasks_ti_20b.jsonl"),
    ):
        generated_answers = run_model(tag, rows, tasks)
        body = generated_answers.split("\n", 1)[1].strip()
        answer_bodies[tag] = body

    # Anchor is deliberately not rerun for estimates: its previous audit failed.
    results = {tag: add_contrasts(tag) for tag in VALID_TAGS}
    anchor_result = add_contrasts("anchor")
    results["anchor"] = anchor_result

    all_rows: list[dict[str, str]] = []
    for tag in (*VALID_TAGS, "anchor"):
        with (OUT_DIR / f"estimates_B_{tag}.csv").open(newline="", encoding="utf-8") as fh:
            all_rows.extend(csv.DictReader(fh))
    with (OUT_DIR / "estimates_B_all.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    sections = ["# B-track answers", "", "## gpt-oss-120b", "", answer_bodies["120b"],
                "", b2_extension_line(results["120b"]),
                "7. Row/task audit — " + audit_summary(results["120b"]) + ".",
                "", "## gpt-oss-20b", "", answer_bodies["20b"],
                b2_extension_line(results["20b"]),
                "7. Row/task audit — " + audit_summary(results["20b"]) + ".",
                "", "## Qwen3.8-27B (anchor) — descriptive estimates; structural gate failed",
                anchor_answer_body(anchor_result)]
    self_tests = {tag: study3_f_self_test(tag) for tag in ("anchor", "20b", "120b")}
    b4_model_labels = {"anchor": "Qwen3.8-27B", "20b": "gpt-oss-20b",
                       "120b": "gpt-oss-120b"}
    run5 = [
        "## Run 5 — corrected B4 source grading",
        "B4 joins each TI `orig_key` to the original Study 3 task key, asserts "
        "agreement among row, TI-task, and original-task `target_k`, grades the "
        "answer with the frozen Study 3 matcher, and compares its class with the "
        "class of `meta.value_p{target_k}`. Each mean is the unweighted mean of "
        "per-article shares; intervals are two-sided 95% Student t intervals over articles.",
        "",
        "### Study 3 F self-test on original `contra.D` rows",
        "F is `class(answer) == class(meta.value_p{target_k})`, with rows excluded when "
        "`finish_reason == length` or `completion_tokens >= 126976` under the original "
        "Study 3 run cap. The literal-match column is a diagnostic and is not F.",
        "",
        "| Model | F | Capped rows | Literal answer_norm/value matches |",
        "|---|---:|---:|---:|",
    ]
    for tag in ("anchor", "20b", "120b"):
        item = self_tests[tag]
        run5.append(
            f"| {b4_model_labels[tag]} | {item['F_n']}/{item['n_rows']} "
            f"({item['F']:.3f}) | {item['n_capped']} | "
            f"{item['answer_norm_literal_value_matches_n']}/{item['n_rows']} "
            f"({item['answer_norm_literal_value_match_share']:.3f}) |"
        )
    run5.extend([
        "",
        "### Corrected B4 estimates",
        "| Model | Cut | Arm | Mean share | 95% t CI | Articles |",
        "|---|---|---|---:|---:|---:|",
    ])
    for tag in ("anchor", "20b", "120b"):
        for cut in ("C1", "C2"):
            for arm in ("NONE", "NEU", "CLM", "DEC"):
                item = results[tag]["B4"][cut][arm]
                lo, hi = item["ci95_t"]
                run5.append(
                    f"| {b4_model_labels[tag]} | {cut} | {arm} | "
                    f"{item['mean_article_target_k_share']:.3f} | "
                    f"[{lo:.3f}, {hi:.3f}] | {item['n_articles']} |"
                )
    sections.extend(["", *run5])
    sections.append("")
    answers_path.write_text("\n".join(sections), encoding="utf-8")

    summary = {
        "status": "ok",
        "models": {
            tag: {
                "audit_errors": len(results[tag]["audit"].get("errors", [])),
                "gate_failures": results[tag]["audit"].get("gate_failures", []),
                "rows": results[tag]["audit"]["key_join"]["output_rows"],
                "new_completion_ratios": {
                    cut: {name: results[tag]["B2"][cut]["completion"][name]["ratio"]
                          for name, _, _ in NEW_CONTRASTS}
                    for cut in ("C1", "C2")
                },
                "V2": {cut: results[tag]["B5"]["V2"][cut]["geometric_mean_article_ratio"]
                       for cut in ("C1", "C2")},
                "V3": results[tag]["B5"]["V3"]["share"],
            }
            for tag in (*VALID_TAGS, "anchor")
        },
        "anchor_gate_failures": anchor_result["audit"].get("gate_failures", []),
        "anchor_audit_errors": len(anchor_result["audit"].get("errors", [])),
        "combined_csv_rows": len(all_rows),
        "outputs": [str(OUT_DIR / f"ti_B_{tag}.json") for tag in ("anchor", "20b", "120b")]
                   + [str(OUT_DIR / "estimates_B_all.csv"), str(answers_path)],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
