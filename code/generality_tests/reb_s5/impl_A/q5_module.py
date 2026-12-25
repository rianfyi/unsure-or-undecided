#!/usr/bin/env python3
"""Count no-switch traces in every group reported by implementation A."""

from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
TRACE_FEATURES = ROOT / "analysis" / "reb_tr" / "trace_features.py"
TR_A2 = ROOT / "analysis" / "reb_tr" / "tr_A2.json"
LEDGER = ROOT / "notes" / "REB_CLAIMS_LEDGER_2026-11-07.md"
OUTPUT = Path(__file__).resolve().parent / "q5_evidence.json"

MODEL_NAMES = {
    "anchor": "Qwen3.8-27B",
    "20b": "gpt-oss-20b",
    "120b": "gpt-oss-120b",
    "olmo": "Olmo-3-7B-Think",
}


def _load_trace_features():
    spec = importlib.util.spec_from_file_location("s5_trace_features", TRACE_FEATURES)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load trace deriver: {TRACE_FEATURES}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _path_text(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    if "notes/" in str(path) and not __import__("os").path.exists(str(path)): return None  # internal note, not in the public release
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path, study: str, file_model: str) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_study"], row["_filemodel"] = study, file_model
            row["_source_file"], row["_source_line"] = _path_text(path), line_number
            rows.append(row)
    return rows


def _load_existing_rows(tf: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Mirror trace_features.load_rows(), while preserving each source line."""
    rows: list[dict[str, Any]] = []
    input_files: set[str] = set()

    for file_model, rel in tf.LEG_FILES.items():
        local = ROOT / "analysis" / "reb_tr" / rel
        cluster = Path(
            tf.LEG_CLUSTER
            % {
                "anchor": "out_anchor",
                "20b": "out_20b",
                "olmo": "out_olmo",
                "120b": "out_120b",
            }[file_model]
        )
        source = local if local.exists() else cluster
        if not source.exists():
            raise FileNotFoundError(f"No existing Study 3 rows for {file_model}: {local}")
        input_files.add(_path_text(source))
        rows.extend(_read_jsonl(source, "legN", file_model))

    for pattern, study in (
        ("analysis/p3/out/*/rows.jsonl", "p3"),
        ("analysis/p3b/out/*/rows.jsonl", "p3b"),
    ):
        for source_text in sorted(glob.glob(str(ROOT / pattern))):
            source = Path(source_text)
            header = source.parent / "header.json"
            model_header = ""
            try:
                model_header = json.loads(header.read_text(encoding="utf-8")).get("model", "")
            except OSError:
                pass
            if header.exists():
                input_files.add(_path_text(header))
            dirname = source.parent.name
            file_model = "120b" if "120b" in dirname else (
                "20b" if "20b" in dirname else tf.short_model(model_header)
            )
            input_files.add(_path_text(source))
            rows.extend(_read_jsonl(source, study, file_model))
    return rows, sorted(input_files)


def _feature_rows(tf: Any, source_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    feats = []
    for row in source_rows:
        meta = row.get("meta") or {}
        a1, a2 = meta.get("a1", ""), meta.get("a2", "")
        model = tf.short_model(str(row.get("model", "")) or row["_filemodel"])
        reasoning = tf.extract_reasoning(str(row.get("text") or ""), str(row.get("model")))
        features = tf.featurize(
            reasoning,
            a1,
            a2,
            str(row.get("finish_reason", "")),
            row.get("think_closed"),
        )
        arm = (meta.get("arm") or "").strip()
        edit = str(meta.get("edit", ""))
        file_model = row["_filemodel"]
        group = tf.bkey_split(row["_study"], file_model, arm, edit)
        feats.append(
            {
                "study": row["_study"],
                "model": model,
                "fm": file_model,
                "arm": arm,
                "edit": edit,
                "group": group or "",
                "article": tf.article_of(row),
                "n_switches": features["n_switches"],
                "n_mentions": features["n_mentions"],
                "post_share": features["post_share"],
                "_source_file": row["_source_file"],
                "_source_line": row["_source_line"],
            }
        )
    return feats


def _line_ranges(lines: list[int]) -> list[list[int]]:
    if not lines:
        return []
    ordered = sorted(set(lines))
    ranges: list[list[int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append([start, previous])
        start = previous = value
    ranges.append([start, previous])
    return ranges


def _source_line_refs(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_file: dict[str, list[int]] = {}
    for row in selected:
        by_file.setdefault(row["_source_file"], []).append(row["_source_line"])
    return [
        {"file": source, "line_ranges": _line_ranges(lines)}
        for source, lines in sorted(by_file.items())
    ]


def _group_summary_line_refs(group_keys: set[str]) -> dict[str, int]:
    refs = {}
    with TR_A2.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            for key in group_keys - refs.keys():
                if stripped == f'"{key}": {{':
                    refs[key] = line_number
                    break
    return refs


def run() -> dict[str, Any]:
    """Return JSON-serializable estimates plus row and derivation audits."""
    tf = _load_trace_features()
    source_rows, input_files = _load_existing_rows(tf)
    feats = _feature_rows(tf, source_rows)
    reference = json.loads(TR_A2.read_text(encoding="utf-8"))

    expected_keys = {
        f"{study}|{model}|{arm}"
        for study, models, arms in tf.G_SPEC
        for model in models
        for arm in arms
    }
    actual_keys = set(reference["groups"])
    if expected_keys != actual_keys:
        raise ValueError(
            f"G_SPEC/tr_A2 group mismatch: missing={sorted(expected_keys-actual_keys)}; "
            f"unexpected={sorted(actual_keys-expected_keys)}"
        )

    estimands: list[dict[str, Any]] = []
    cell_audits: list[dict[str, Any]] = []
    checked_group_means = 0
    max_post_share_abs_diff = 0.0
    for study, models, arms in tf.G_SPEC:
        for model in models:
            for arm in arms:
                group_key = f"{study}|{model}|{arm}"
                selected = tf.sel_rows(feats, study, model, arm)
                if not selected:
                    raise ValueError(f"No rows selected for {group_key}")
                article_rows: dict[str, list[dict[str, Any]]] = {}
                for row in selected:
                    article_rows.setdefault(row["article"], []).append(row)
                n_articles = len(article_rows)
                if n_articles != 47:
                    raise ValueError(f"Expected 47 articles for {group_key}, got {n_articles}")

                n_rows = len(selected)
                n_no_switch = sum(row["n_switches"] == 0 for row in selected)
                n_zero_mentions = sum(row["n_mentions"] == 0 for row in selected)
                share = n_no_switch / n_rows
                article_post_means = [
                    sum(row["post_share"] for row in rows) / len(rows)
                    for rows in article_rows.values()
                ]
                observed_post_mean = round(float(tf.np.asarray(article_post_means).mean()), 8)
                expected_post_mean = reference["groups"][group_key]["post_share"]["mean"]
                post_mean_abs_diff = abs(observed_post_mean - expected_post_mean)
                max_post_share_abs_diff = max(max_post_share_abs_diff, post_mean_abs_diff)
                if post_mean_abs_diff > 1e-8:
                    raise ValueError(
                        f"post_share mean mismatch for {group_key}: "
                        f"{observed_post_mean} vs {expected_post_mean}"
                    )
                checked_group_means += 1

                line_refs = _source_line_refs(selected)
                common = {
                    "study": study,
                    "model": model,
                    "model_name": MODEL_NAMES[model],
                    "arm": arm,
                    "n_articles": n_articles,
                    "n_rows": n_rows,
                    "n_no_switch": n_no_switch,
                    "denominator": n_rows,
                    "n_zero_mentions": n_zero_mentions,
                }
                slug = f"{study}_{model}_{arm}"
                estimands.extend(
                    [
                        {
                            **common,
                            "id": f"Q5_{slug}_no_switch_count",
                            "quantity": "no_switch_count",
                            "point": n_no_switch,
                            "lo": None,
                            "hi": None,
                        },
                        {
                            **common,
                            "id": f"Q5_{slug}_no_switch_share",
                            "quantity": "no_switch_share",
                            "point": share,
                            "lo": None,
                            "hi": None,
                        },
                    ]
                )
                cell_audits.append(
                    {
                        "study": study,
                        "model": model,
                        "model_name": MODEL_NAMES[model],
                        "arm": arm,
                        "n_no_switch": n_no_switch,
                        "n_rows": n_rows,
                        "share": share,
                        "n_zero_mentions": n_zero_mentions,
                        "n_articles": n_articles,
                        "post_share_mean_article_weighted": observed_post_mean,
                        "tr_A2_post_share_mean": expected_post_mean,
                        "input_line_refs": line_refs,
                    }
                )

    group_line_refs = _group_summary_line_refs(expected_keys)
    if set(group_line_refs) != expected_keys:
        raise ValueError(f"Could not locate all tr_A2 group keys: {sorted(expected_keys-set(group_line_refs))}")

    input_paths = [ROOT / source for source in input_files]
    fingerprints = {
        "inputs": {source: _sha256(path) for source, path in zip(input_files, input_paths)},
        "analysis/reb_tr/trace_features.py": _sha256(TRACE_FEATURES),
        "analysis/reb_tr/tr_A2.json": _sha256(TR_A2),
        "notes/REB_CLAIMS_LEDGER_2026-11-07.md": _sha256(LEDGER),
    }
    return {
        "estimands": estimands,
        "audit": {
            "question": "For every group in the implementation-A tr_A2 analysis, count and share of trace rows with no value switch.",
            "estimand_unit": "trace row; share = n_no_switch / n_rows, on [0, 1].",
            "settling_point_rule": "trace_features.featurize sets post_share=1 when n_switches=0, including when there are no value mentions; reported numerator is exactly the number of selected rows with n_switches=0.",
            "row_validity_and_inclusion": "Mirrors trace_features.load_rows and sel_rows. Every nonblank existing row from the four legN files and the p3/p3b rows.jsonl globs is featurized; there is no cap/finish-reason exclusion or deduplication. Group membership follows bkey_split/sel_rows, including the AG and P3/P3b pooling rules. Article key follows doc, then meta.cluster, then meta.pageid.",
            "scope": {
                "group_count": len(expected_keys),
                "estimand_count": len(estimands),
                "group_counts_by_study": {
                    study: sum(key.startswith(study + "|") for key in expected_keys)
                    for study, _, _ in tf.G_SPEC
                },
                "tr_A2_group_keys_matched": True,
                "contrasts_excluded": len(reference["contrasts"]),
            },
            "inputs": input_files,
            "sha256": fingerprints,
            "source_code": [
                {
                    "path": "analysis/reb_tr/trace_features.py",
                    "line_refs": {
                        "no-switch rule and feature values": "126-149",
                        "model and group specifications": "218-249",
                        "P3 arm parsing and group mapping": "252-277",
                        "exact group row inclusion": "280-310",
                        "existing row input loading": "313-347",
                        "article key": "350-360",
                        "feature derivation": "373-397",
                        "article-weighted group means and n_articles=47 assertion": "431-447",
                    },
                },
                {
                    "path": "analysis/reb_tr/tr_A2.json",
                    "group_key_line_refs": group_line_refs,
                },
                {
                    "path": "notes/REB_CLAIMS_LEDGER_2026-11-07.md",
                    "line_refs": {"section B settling point and contrasts": "20-38"},
                },
            ],
            "validated_tr_A2_post_share_means": checked_group_means,
            "post_share_mean_check": {
                "method": "For each group, recompute post_share per row, average within each article, then average the 47 article means and round to 8 decimals, matching trace_features.group_dict/boot_unit.",
                "groups_checked": checked_group_means,
                "rounding_decimals": 8,
                "fail_if_absolute_difference_exceeds": 1e-8,
                "max_absolute_difference": max_post_share_abs_diff,
                "result": "all group means match tr_A2.json",
            },
            "cell_audits": cell_audits,
        },
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({len(result['estimands'])} estimands)")


if __name__ == "__main__":
    main()
