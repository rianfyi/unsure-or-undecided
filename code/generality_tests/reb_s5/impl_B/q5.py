#!/usr/bin/env python3
"""Standalone implementation B for S514 Q5, using stored response rows only."""

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("q5_result.json")

MODEL_LABELS = {
    "anchor": "Qwen3.8-27B",
    "20b": "gpt-oss-20b",
    "120b": "gpt-oss-120b",
    "olmo": "Olmo-3-7B-Think",
}
STUDY3_ARMS = ("AG", "D", "Db", "P", "PA", "PAb", "PD", "PDb", "Pb", "V0", "V1", "V1b")
P3_ARMS = ("A0", "A1", "I0", "I1", "P")
P3B_ARMS = ("A0", "A0C", "I1")
DATASETS = ("Study3", "P3_a", "P3_b", "P3_pooled", "P3b")

ANALYSIS_MARK = "<|channel|>analysis<|message|>"
FINAL_MARK = "<|channel|>final<|message|>"


def sha256_file(path):
    if "notes/" in str(path) and not __import__("os").path.exists(str(path)): return None  # internal note, not in the public release
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reasoning_text(text, model):
    """Extract the saved reasoning channel/block, not the final answer."""
    text = text or ""
    if model.startswith("gpt-oss-"):
        if ANALYSIS_MARK in text:
            body = text.split(ANALYSIS_MARK, 1)[1]
            body = body.split("<|end|>", 1)[0]
            return body.split(FINAL_MARK, 1)[0]
        if FINAL_MARK in text:
            return text.split(FINAL_MARK, 1)[0]
        return text
    if "</think>" in text:
        return text.split("</think>", 1)[0]
    return ""


def value_mentions(reasoning, a1, a2):
    """Find ordered exact-string and digit-only mentions of the two values."""
    a1 = (a1 or "").strip()
    a2 = (a2 or "").strip()
    if a1.lower() == a2.lower():
        return []

    candidates = []
    for side, value in (("a1", a1), ("a2", a2)):
        if not value:
            continue
        variants = [value]
        digits = re.sub(r"\D", "", value)
        if digits and digits.lower() != value.lower():
            variants.append(digits)
        for variant in variants:
            pattern = r"(?<!\w)" + re.escape(variant) + r"(?!\w)"
            for match in re.finditer(pattern, reasoning, flags=re.IGNORECASE):
                candidates.append((match.start(), match.end(), side, len(variant)))

    # Earliest start wins; at the same start, longer candidates win. Remove
    # overlapping later candidates, then restore text order for switch counts.
    candidates.sort(key=lambda item: (item[0], -item[3]))
    kept = []
    for start, end, side, _length in candidates:
        if any(start < kept_end and end > kept_start
               for kept_start, kept_end, _kept_side in kept):
            continue
        kept.append((start, end, side))
    kept.sort(key=lambda item: item[0])
    return kept


def trace_measures(text, model, a1, a2):
    reasoning = reasoning_text(text, model)
    mentions = value_mentions(reasoning, a1, a2)
    sides = [item[2] for item in mentions]
    switch_positions = [i for i in range(1, len(sides)) if sides[i] != sides[i - 1]]
    n_switches = len(switch_positions)
    if n_switches == 0:
        post_share = 1.0
    else:
        end_of_last_switch = mentions[switch_positions[-1]][1]
        words = len(reasoning.split())
        words_through_switch = len(reasoning[:end_of_last_switch].split())
        post_share = 1.0 - words_through_switch / words if words else 0.0
    return n_switches, post_share, len(mentions)


def file_model_key(path):
    name = path.parent.name.lower()
    if "120b" in name:
        return "120b"
    if "20b" in name:
        return "20b"
    if "anchor" in name:
        return "anchor"
    raise ValueError(f"Cannot map stored rows directory to a model: {path}")


def p3_parts(raw_arm):
    arm = (raw_arm or "").strip()
    if arm in ("P", "Pb"):
        return "P", ("b" if arm == "Pb" else "a")
    if len(arm) > 1:
        return arm[:-1], arm[-1:]
    return arm, ""


def group_keys(dataset, model_key, raw_arm, edit):
    """Map one input response row to the prespecified tr_A2 group key(s)."""
    if dataset == "Study3":
        if raw_arm == "V0" and edit in ("agree_1", "agree_2"):
            return [("Study3", model_key, "AG")]
        if raw_arm in STUDY3_ARMS and raw_arm != "AG" and edit == "contra":
            return [("Study3", model_key, raw_arm)]
        return []
    if dataset in ("P3_a", "P3_b", "P3_pooled"):
        base, wording = p3_parts(raw_arm)
        if base not in P3_ARMS or wording not in ("a", "b"):
            return []
        keys = []
        if dataset == "P3_pooled" or (dataset == "P3_a" and wording == "a"):
            keys.append((dataset, model_key, base))
        if dataset == "P3_pooled" or (dataset == "P3_b" and wording == "b"):
            keys.append((dataset, model_key, base))
        return keys
    if dataset == "P3b" and len(raw_arm or "") > 1:
        base = raw_arm[:-1]
        if base in P3B_ARMS:
            return [("P3b", model_key, base)]
    return []


def iter_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc


def article_id(raw):
    meta = raw.get("meta") or {}
    for value in (raw.get("doc"), meta.get("cluster"), meta.get("pageid")):
        if value is not None:
            return str(value)
    raise ValueError(f"Missing article identifier in row {raw.get('key')}")


def add_trace(bucket, raw, model_label):
    meta = raw.get("meta") or {}
    value1 = meta.get("a1")
    value2 = meta.get("a2")
    if not value1 or not value2:
        raise ValueError(f"Missing stored values in row {raw.get('key')}")
    switches, settling, mentions = trace_measures(raw.get("text"), model_label, value1, value2)
    if (settling == 1.0) != (switches == 0):
        raise ValueError(f"Settling-point/no-switch equivalence failed for {raw.get('key')}")
    article = article_id(raw)
    bucket["articles"].add(article)
    bucket["source_arms"].add(str(meta.get("arm", "")))
    if meta.get("edit") is not None:
        bucket["source_edits"].add(str(meta["edit"]))
    bucket["n_rows"] += 1
    if value1.strip().lower() == value2.strip().lower():
        bucket["n_equal_value_rows"] += 1
    bucket["switches_by_article"].setdefault(article, []).append(switches)
    bucket["settling_by_article"].setdefault(article, []).append(settling)
    if switches == 0:
        bucket["n_no_switch"] += 1
        if mentions == 0:
            bucket["n_zero_mentions"] += 1
    else:
        bucket["n_switching"] += 1


def empty_bucket():
    return {
        "articles": set(), "source_arms": set(), "source_edits": set(),
        "n_rows": 0, "n_no_switch": 0, "n_switching": 0,
        "n_zero_mentions": 0, "n_equal_value_rows": 0,
        "switches_by_article": {}, "settling_by_article": {},
    }


def article_weighted_mean(by_article):
    per_article = [sum(values) / len(values) for values in by_article.values()]
    return sum(per_article) / len(per_article) if per_article else 0.0


def make_estimand_id(dataset, model_key, source_arm, measure):
    # Preserve the old Study 3 V0/D IDs because the primary report links to them.
    if dataset == "Study3":
        return f"S514-Q5-{model_key}-{source_arm}-no_switch_trace_{measure}"
    return f"S514-Q5-{dataset}-{model_key}-{source_arm}-no_switch_trace_{measure}"


def main():
    trace_json = ROOT / "analysis/reb_tr/tr_A2.json"
    trace_summary = json.loads(trace_json.read_text(encoding="utf-8"))
    group_stats = trace_summary["groups"]
    collected = {}
    source_files = []

    input_specs = []
    for model_key in ("anchor", "20b", "120b", "olmo"):
        path = ROOT / "analysis/reb_tr/cache_legN" / f"out_{model_key}_legN_rows.jsonl"
        input_specs.append(("Study3", model_key, path))
    for folder in ("p3", "p3b"):
        for path in sorted((ROOT / "analysis" / folder / "out").glob("*/rows.jsonl")):
            model_key = file_model_key(path)
            if model_key not in {"anchor", "20b", "120b"}:
                continue
            # Each P3 source file is read once, then routed to its individual
            # wording group and the pooled group below.
            input_specs.append((folder, model_key, path))

    for dataset, model_key, path in input_specs:
        if not path.is_file():
            raise FileNotFoundError(path)
        relative = path.relative_to(ROOT).as_posix()
        source_files.append({
            "path": relative,
            "dataset_input": dataset,
            "model_key": model_key,
            "sha256": sha256_file(path),
        })
        for raw in iter_jsonl(path):
            meta = raw.get("meta") or {}
            raw_arm = str(meta.get("arm") or "")
            if dataset == "Study3":
                group_dataset_keys = group_keys("Study3", model_key, raw_arm, meta.get("edit"))
            elif dataset == "p3":
                group_dataset_keys = []
                base, wording = p3_parts(raw_arm)
                if base in P3_ARMS and wording in ("a", "b"):
                    if wording == "a":
                        group_dataset_keys.append(("P3_a", model_key, base))
                    else:
                        group_dataset_keys.append(("P3_b", model_key, base))
                    group_dataset_keys.append(("P3_pooled", model_key, base))
            else:
                group_dataset_keys = group_keys("P3b", model_key, raw_arm, meta.get("edit"))
            for key in group_dataset_keys:
                bucket = collected.setdefault(key, empty_bucket())
                add_trace(bucket, raw, MODEL_LABELS[model_key])

    expected_keys = set()
    for group_key in group_stats:
        dataset, model_key, arm = group_key.split("|")
        expected_keys.add((dataset, model_key, arm))
    actual_keys = set(collected)
    if actual_keys != expected_keys:
        raise ValueError(
            f"Group coverage differs from tr_A2: missing={sorted(expected_keys-actual_keys)[:10]}, "
            f"unexpected={sorted(actual_keys-expected_keys)[:10]}"
        )

    estimands = []
    arm_summaries = []
    for dataset, model_key, source_arm in sorted(expected_keys):
        bucket = collected[(dataset, model_key, source_arm)]
        n_articles = len(bucket["articles"])
        n_rows = bucket["n_rows"]
        n_no_switch = bucket["n_no_switch"]
        if not n_rows or not n_articles:
            raise ValueError(f"Empty group: {dataset}|{model_key}|{source_arm}")

        summary_key = f"{dataset}|{model_key}|{source_arm}"
        summary = group_stats[summary_key]
        tr_n_articles = summary["switches"]["n_articles"]
        mean_switches = round(article_weighted_mean(bucket["switches_by_article"]), 8)
        mean_settling = round(article_weighted_mean(bucket["settling_by_article"]), 8)
        tr_mean_switches = summary["switches"]["mean"]
        tr_mean_settling = summary["post_share"]["mean"]
        if n_articles != tr_n_articles:
            raise ValueError(f"Article count mismatch for {summary_key}: {n_articles} vs {tr_n_articles}")
        if mean_switches != tr_mean_switches or mean_settling != tr_mean_settling:
            raise ValueError(
                f"tr_A2 metric mismatch for {summary_key}: switches {mean_switches}/{tr_mean_switches}, "
                f"settling {mean_settling}/{tr_mean_settling}"
            )

        share = n_no_switch / n_rows
        count_id = make_estimand_id(dataset, model_key, source_arm, "count")
        share_id = make_estimand_id(dataset, model_key, source_arm, "share")
        model_label = MODEL_LABELS[model_key]
        base = {
            "dataset": dataset,
            "group_key": summary_key,
            "model": model_label,
            "model_key": model_key,
            "source_arm": source_arm,
            "source_arms": sorted(bucket["source_arms"]),
            "source_edits": sorted(bucket["source_edits"]),
            "n_articles": n_articles,
            "n_rows": n_rows,
            "n_no_switch": n_no_switch,
            "share_no_switch": share,
            "percent_no_switch": 100.0 * share,
            "n_switching": bucket["n_switching"],
            "n_zero_recognized_mentions": bucket["n_zero_mentions"],
            "n_equal_value_rows": bucket["n_equal_value_rows"],
            "share_denominator": "all selected stored trace rows",
            "estimand_ids": {"count": count_id, "share": share_id},
            "tr_A2_audit": {
                "n_articles": tr_n_articles,
                "article_weighted_switches_mean": mean_switches,
                "tr_A2_switches_mean": tr_mean_switches,
                "switches_mean_match": mean_switches == tr_mean_switches,
                "article_weighted_settling_mean": mean_settling,
                "tr_A2_settling_mean": tr_mean_settling,
                "settling_mean_match": mean_settling == tr_mean_settling,
            },
        }
        arm_summaries.append(base)
        for quantity, point, estimand_id in (
            ("no_switch_trace_count", n_no_switch, count_id),
            ("no_switch_trace_share", share, share_id),
        ):
            estimands.append({
                "id": estimand_id,
                "model": model_label,
                "quantity": quantity,
                "n_articles": n_articles,
                "n_rows": n_rows,
                "point": point,
                "lo": None,
                "hi": None,
                "dataset": dataset,
                "group_key": summary_key,
                "source_arm": source_arm,
                "model_key": model_key,
                "n_no_switch": n_no_switch,
                "share_no_switch": share,
                "percent_no_switch": 100.0 * share,
                "ci": None,
            })

    sources = [
        *source_files,
        {
            "path": "analysis/reb_tr/tr_A2.json",
            "role": "group and article-count / mean-feature audit; no-switch counts come from raw rows",
            "sha256": sha256_file(trace_json),
        },
        {
            "path": "notes/REB_CLAIMS_LEDGER_2026-11-07.md",
            "role": "Section B trace findings and group labels",
            "sha256": sha256_file(ROOT / "notes/REB_CLAIMS_LEDGER_2026-11-07.md"),
        },
        {
            "path": "analysis/v21/sec/v20_app_reb.tex",
            "role": "Appendix H trace and settling-point definitions",
            "sha256": sha256_file(ROOT / "analysis/v21/sec/v20_app_reb.tex"),
        },
        {
            "path": "analysis/reb_tr/trace_features.py",
            "role": "Read-only audit of input-group mapping; this implementation does not import it",
            "sha256": sha256_file(ROOT / "analysis/reb_tr/trace_features.py"),
        },
    ]
    result = {
        "id": "S514_Q5_impl_B",
        "question": "Count and share of stored traces with no value switch for all tr_A2 model/arm groups",
        "estimands": estimands,
        "arm_summaries": arm_summaries,
        "rules": {
            "row_inclusion": (
                "Study3: meta.arm V0 with meta.edit agree_1/agree_2 is group AG; each other "
                "Study3 listed arm uses meta.edit contra. P3_a/P3_b split the stored P3 arm "
                "suffix a/b; P3_pooled includes both. P3b groups each stored arm by removing "
                "its final wording suffix. All available rows in each model's existing inputs "
                "are included; no finish-reason, answer-correctness, or length filter is used."
            ),
            "reasoning_extraction": (
                "For gpt-oss, use text after the analysis-channel marker through the next "
                "<|end|>, then before a final-channel marker if present; absent an analysis "
                "marker, use text before a final-channel marker if present, else stored text. "
                "For think-tag models, use text before the first </think>; if absent, use an empty string."
            ),
            "value_mentions": (
                "Match each row's meta.a1/meta.a2 exact strings and nonempty digit-only forms "
                "(remove all nondigits), case-insensitively with (?<!\\w)...(?!\\w) boundaries. "
                "Resolve overlaps in earliest-start order, longest first at the same start, "
                "discarding later overlapping candidates. When a row's a1 and a2 are equal "
                "ignoring case, that row yields no mentions and zero switches; no arm-level "
                "equality assumption is used."
            ),
            "switch_rule": (
                "Sort retained mentions by text position. A switch is a change in value side "
                "between consecutive mentions. Zero switches includes zero recognized mentions."
            ),
            "settling_point_context": (
                "Appendix H defines settling point as the share of reasoning words after the "
                "last value switch, with value 1 when a trace has no switch; this implementation "
                "verified point==1 and zero switches are equivalent for every included trace."
            ),
            "share_rule": "n_no_switch / n_rows; trace-weighted across selected raw rows, not article-weighted.",
            "agreeing_arm_note": (
                "Study3 AG selection uses stored V0 rows with edit agree_1 or agree_2. The "
                "no-switch calculation still uses each row's stored a1/a2 values and reasoning text."
            ),
            "uncertainty": "No confidence intervals requested; lo and hi are null.",
            "rule_source_lines": {
                "ledger_section_B": "notes/REB_CLAIMS_LEDGER_2026-11-07.md:20-32",
                "appendix_H_definition": "analysis/v21/sec/v20_app_reb.tex:3",
                "read_only_group_mapping_audit": "analysis/reb_tr/trace_features.py:252-310",
            },
        },
        "sources": sources,
    }
    if len(arm_summaries) != 102 or len(estimands) != 204:
        raise ValueError(f"Unexpected output size: {len(arm_summaries)} groups, {len(estimands)} estimands")
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    all_audited = all(
        row["tr_A2_audit"]["switches_mean_match"] and row["tr_A2_audit"]["settling_mean_match"]
        for row in arm_summaries
    )
    print(f"wrote {OUT.relative_to(ROOT)}; groups={len(arm_summaries)} estimands={len(estimands)}")
    print(f"tr_A2 article, switch-mean, and settling-mean checks all match: {all_audited}")
    for row in arm_summaries:
        print(
            f"{row['dataset']} {row['model']} {row['source_arm']}: "
            f"{row['n_no_switch']}/{row['n_rows']} ({row['percent_no_switch']:.2f}%), "
            f"articles={row['n_articles']}"
        )


if __name__ == "__main__":
    main()
