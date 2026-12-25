#!/usr/bin/env python3
"""Q3 audit: paired ST ratio intervals for Table 21 (R1 implementation A)."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any


MODELS = ("anchor", "20b", "120b")
TARGETS = (
    # code, display quantity, derive_r1 key, numerator, denominator, Table 21 point
    ("premium_V0_AG_C", "unresolved / agreeing", "premium_V0_AG_C", "V0", "AG", (16.39, 3.37, 2.68)),
    ("D_AG_C", "directive / agreeing", "D_AG_C", "D", "AG", (1.04, 1.42, 1.29)),
    ("A1_A0_C", "claim alone / declarative decision", "A1_A0_C", "A1", "A0", (1.50, 3.02, 1.86)),
    ("ET_V0_C", "stopping rule / unresolved", "ET_V0_C", "ET", "V0", (0.17, 0.77, 0.69)),
)


def _sha256(path: Path) -> str:
    if "notes/" in str(path) and not __import__("os").path.exists(str(path)): return None  # internal note, not in the public release
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl_with_lines(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    records = []
    line_count = 0
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line_count = line_no
            if line.strip():
                records.append((line_no, json.loads(line)))
    return records, line_count


def _line_ranges(lines: list[int]) -> list[str]:
    if not lines:
        return []
    vals = sorted(set(lines))
    ranges = []
    start = prev = vals[0]
    for value in vals[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    ranges.append(str(start) if start == prev else f"{start}-{prev}")
    return ranges


def _finite_number(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite estimate: {value}")
    return value


def run() -> dict[str, Any]:
    """Derive the four Table 21 ST completion-token ratios for all models."""
    root = Path(__file__).resolve().parents[3]
    r1_dir = root / "analysis" / "reb_r1"
    sys.path.insert(0, str(r1_dir))
    derive = importlib.import_module("derive_r1")
    derive.tx.assert_imports(str(root))

    table_path = root / "analysis" / "v21" / "sec" / "v20_app_reb.tex"
    ledger_path = root / "notes" / "REB_CLAIMS_LEDGER_2026-11-07.md"
    tx_path = root / "analysis" / "arbn3" / "deriv_A" / "tx.py"
    derive_path = r1_dir / "derive_r1.py"
    frozen_helper_paths = {
        "analysis/arbn3/arbn_match_frozen.py": root / "analysis" / "arbn3" / "arbn_match_frozen.py",
        "analysis/arbq2/x3_normalize.py": root / "analysis" / "arbq2" / "x3_normalize.py",
        "analysis/arbq/test/clean_hf1.py": root / "analysis" / "arbq" / "test" / "clean_hf1.py",
        "analysis/arbq/test/clean_hf2.py": root / "analysis" / "arbq" / "test" / "clean_hf2.py",
        "analysis/arbq/dev_readout/arbq_grade.py": root / "analysis" / "arbq" / "dev_readout" / "arbq_grade.py",
    }
    estimands = []
    model_audits = {}

    for mi, model in enumerate(MODELS):
        task_path = r1_dir / "tasks" / f"r1_{model}_ST.jsonl"
        rows_path = r1_dir / "out" / f"out_{model}_ST" / "rows.jsonl"
        task_records, task_line_count = _read_jsonl_with_lines(task_path)
        row_records, row_line_count = _read_jsonl_with_lines(rows_path)

        # These are the frozen R1 loader, grader, and ratio/t-interval helpers.
        tasks = derive.load_tasks(str(task_path))
        rows = derive.load_rows(str(rows_path))
        is_gpt = model in ("20b", "120b")
        H = derive.tx.load_helpers()
        per = derive.grade_all(tasks, rows, is_gpt, H)

        task_line_by_key = {record["key"]: line_no for line_no, record in task_records}
        task_key_by_doc_arm: dict[tuple[Any, str], str] = {}
        for record in tasks.values():
            arm_key = (record["doc"], record.get("meta", {}).get("arm"))
            if arm_key in task_key_by_doc_arm:
                raise AssertionError(f"duplicate task doc/arm {arm_key}")
            task_key_by_doc_arm[arm_key] = record["key"]

        row_lines_by_key_rep: dict[tuple[str, int], list[int]] = {}
        duplicate_row_keys = 0
        for line_no, record in row_records:
            key = record["key"]
            rep = int(record["rep"])
            index = (key, rep)
            row_lines_by_key_rep.setdefault(index, []).append(line_no)
        duplicate_row_keys = sum(1 for lines in row_lines_by_key_rep.values() if len(lines) > 1)

        arm_audit = {}
        for arm in ("AG", "D", "A0", "A1", "V0", "ET"):
            arm_items = [
                item
                for (article, this_arm), items in per.items()
                if this_arm == arm
                for item in items
            ]
            usable = [item for item in arm_items if item["valid"] and item["C"] is not None and item["C"] > 0]
            complete_articles = sorted(
                article for (article, this_arm), items in per.items()
                if this_arm == arm and derive.arm_y(items, "C") is not None
            )
            arm_audit[arm] = {
                "raw_unique_rows": sum(1 for _, record in row_records
                                        if tasks.get(record["key"], {}).get("meta", {}).get("arm") == arm),
                "valid_positive_cost_rows": len(usable),
                "valid_capped_rows": sum(1 for item in usable if item["cap"]),
                "articles_with_at_least_6_valid_positive_cost_reps": complete_articles,
                "n_complete_articles": len(complete_articles),
            }

        model_audits[model] = {
            "task_source": str(task_path.relative_to(root)),
            "rows_source": str(rows_path.relative_to(root)),
            "sha256": {str(task_path.relative_to(root)): _sha256(task_path),
                       str(rows_path.relative_to(root)): _sha256(rows_path)},
            "task_file_line_count": task_line_count,
            "task_record_count": len(task_records),
            "rows_file_line_count": row_line_count,
            "rows_record_count": len(row_records),
            "unique_rows_loaded_by_frozen_deriver": len(rows),
            "duplicate_key_rep_groups": duplicate_row_keys,
            "arm_audit": arm_audit,
        }

        # Reproduce derive_r1's own paired log-mean t estimates for this setting.
        derived = derive.derive_one(tasks, rows, is_gpt, H, "ST")
        for ratio_id, quantity, ratio_key, arm_a, arm_b, table_points in TARGETS:
            estimate = derived["ratios"][ratio_key]
            article_ids = []
            article_sources = []
            valid_rows_by_arm = {arm_a: 0, arm_b: 0}
            capped_rows_by_arm = {arm_a: 0, arm_b: 0}

            for article in sorted(derived["articles"]):
                items_a = per.get((article, arm_a), [])
                items_b = per.get((article, arm_b), [])
                # arm_y applies the exact frozen >=6 positive-cost valid-rep gate.
                ya = derive.arm_y(items_a, "C")
                yb = derive.arm_y(items_b, "C")
                if ya is None or yb is None:
                    continue
                article_ids.append(article)
                used_items_by_arm = {
                    arm_a: [item for item in items_a if item["valid"] and item["C"]],
                    arm_b: [item for item in items_b if item["valid"] and item["C"]],
                }
                task_lines_by_arm = {}
                row_lines_by_arm = {}
                for arm in (arm_a, arm_b):
                    key = task_key_by_doc_arm[(article, arm)]
                    task_lines_by_arm[arm] = task_line_by_key[key]
                    used = used_items_by_arm[arm]
                    valid_rows_by_arm[arm] += len(used)
                    capped_rows_by_arm[arm] += sum(1 for item in used if item["cap"])
                    lines = []
                    for item in used:
                        matching = row_lines_by_key_rep.get((key, int(item["rep"])), [])
                        if not matching:
                            raise AssertionError(f"no row source line for {key} rep {item['rep']}")
                        # load_rows keeps the first duplicate, so cite that same record.
                        lines.append(matching[0])
                    row_lines_by_arm[arm] = _line_ranges(lines)
                article_sources.append({
                    "article_id": article,
                    "task_lines_by_arm": task_lines_by_arm,
                    "row_line_ranges_by_arm": row_lines_by_arm,
                    "valid_positive_cost_rows_by_arm": {
                        arm_a: len(used_items_by_arm[arm_a]),
                        arm_b: len(used_items_by_arm[arm_b]),
                    },
                })

            point = _finite_number(estimate["ratio"])
            lo = _finite_number(estimate["lo"])
            hi = _finite_number(estimate["hi"])
            expected = table_points[mi]
            estimands.append({
                "id": f"{model}.ST.{ratio_id}",
                "model": model,
                "setting": "ST",
                "quantity": quantity,
                "estimand_code": ratio_id,
                "numerator_arm": arm_a,
                "denominator_arm": arm_b,
                "metric": "completion_tokens",
                "point": point,
                "lo": lo,
                "hi": hi,
                "n_articles": estimate["n"],
                "n_rows": valid_rows_by_arm[arm_a] + valid_rows_by_arm[arm_b],
                "n_rows_by_arm": valid_rows_by_arm,
                "n_capped_rows_by_arm": capped_rows_by_arm,
                "article_ids": article_ids,
                "table21_point": expected,
                "matches_table21_point_rounded_2dp": round(point + 1e-12, 2) == expected,
                "source_line_refs": {
                    "task_file": f"{task_path.relative_to(root)}:1-{task_line_count}",
                    "rows_file": f"{rows_path.relative_to(root)}:1-{row_line_count}",
                    "deriver_validity_and_cap": f"{derive_path.relative_to(root)}:172-197",
                    "deriver_t_interval": f"{derive_path.relative_to(root)}:107-115",
                    "deriver_paired_ratio": f"{derive_path.relative_to(root)}:208-229",
                    "frozen_completion_cost": f"{tx_path.relative_to(root)}:76-97",
                    "table21_source": f"{table_path.relative_to(root)}:67-95",
                },
                "paired_article_source_lines": article_sources,
            })

    result = {
        "title": "Q3 ST intervals for all ratios printed in Table 21",
        "method": {
            "rule": "Frozen R1 implementation A: valid iff completion_tokens is present and think_closed is true; tx.costs maps completion cost to max(1, completion_tokens); at least 6 positive-cost valid reps per article-arm; caps retained for token estimates; pair complete article arms for each ratio; average per-article log mean completion-token costs, then exponentiate mean paired log differences and 95% t interval with df n-1.",
            "frozen_helper": "analysis/reb_r1/derive_r1.py",
            "interval_function": "derive_r1.t_interval",
            "estimands": "premium V0/AG, directive D/AG, claim alone A1/A0, stopping rule ET/V0; completion-token ratios only, matching Table 21.",
        },
        "sources": {
            "table21": str(table_path.relative_to(root)),
            "ledger": str(ledger_path.relative_to(root)),
            "deriver": str(derive_path.relative_to(root)),
            "frozen_cost_helper": str(tx_path.relative_to(root)),
            "frozen_classification_helpers": list(frozen_helper_paths),
            "table21_line_refs": {
                "caption_method_and_D_over_AG_point_estimate_exception": "analysis/v21/sec/v20_app_reb.tex:68",
                "ST_premium": "analysis/v21/sec/v20_app_reb.tex:92",
                "ST_D_over_AG": "analysis/v21/sec/v20_app_reb.tex:93",
                "ST_A1_over_A0": "analysis/v21/sec/v20_app_reb.tex:94",
                "ST_ET_over_V0": "analysis/v21/sec/v20_app_reb.tex:95",
                "ledger_ST_row": "notes/REB_CLAIMS_LEDGER_2026-11-07.md:89",
                "frozen_cost_helper": "analysis/arbn3/deriv_A/tx.py:76-97",
                "deriver_t_interval": "analysis/reb_r1/derive_r1.py:107-115",
                "deriver_validity_gate": "analysis/reb_r1/derive_r1.py:172-197",
                "deriver_pairing_and_ratio": "analysis/reb_r1/derive_r1.py:208-229",
            },
            "sha256": {
                str(path.relative_to(root)): _sha256(path)
                for path in (table_path, ledger_path, derive_path, tx_path)
            } | {name: _sha256(path) for name, path in frozen_helper_paths.items()},
        },
        "model_audits": model_audits,
        "estimands": estimands,
        "audit": {
            "all_12_reproduce_table21_points_to_2dp": all(e["matches_table21_point_rounded_2dp"] for e in estimands),
            "all_12_have_intervals": all(e["lo"] < e["point"] < e["hi"] for e in estimands),
            "all_12_have_at_least_6_rows_per_arm_per_paired_article": all(
                all(
                    all(count >= 6 for count in article["valid_positive_cost_rows_by_arm"].values())
                    for article in e["paired_article_source_lines"]
                )
                for e in estimands
            ),
            "module_and_input_sha256": {
                "analysis/reb_s5/impl_A/q3_module.py": _sha256(Path(__file__).resolve()),
                **{
                    source: digest
                    for model_audit in model_audits.values()
                    for source, digest in model_audit["sha256"].items()
                },
                **{
                    source: digest
                    for source, digest in {
                        str(path.relative_to(root)): _sha256(path)
                        for path in (table_path, ledger_path, derive_path, tx_path)
                    }.items()
                },
                **{source: _sha256(path) for source, path in frozen_helper_paths.items()},
            },
            "interpretation": "Intervals are computable for all four printed ST ratios in each model under the same frozen paired R1 rule. Table 21 and the ledger explicitly omit only the D/AG ST intervals; Table 21 labels those two-turn values as point estimates in its caption. The source gives no further rationale for that exception.",
        },
    }
    return result


if __name__ == "__main__":
    output_path = Path(__file__).with_name("q3_evidence.json")
    evidence = run()
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(f"wrote {output_path}")
