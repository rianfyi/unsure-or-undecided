#!/usr/bin/env python3
"""Deterministic S530 balanced-repeat known-answer build.

The archived R4K v2 builder is imported and run into a temporary directory.
Its source is not edited. Its d2 and d3w item bytes become the frozen controls;
the only new stimulus construction is the d3r mirror.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
R4K = ROOT / "analysis/reb_s5/r4k/v2"
R4K_BUILDER = R4K / "build_s521.py"
R4K_VALIDATOR = R4K / "validate_s521.py"
MODELS = ("anchor", "20b", "120b")
ARMS = ("U", "ET", "AB")
AB_SENTENCE = "If you cannot determine the answer with confidence, answer UNSURE."
INSERTION_SEED_D3R = 5303
R4K_FILES = (
    "audit_12_items.jsonl", "audit_12_items.md", "build_manifest.json",
    "items_2doc.jsonl", "items_3doc.jsonl", "slot_balance_audit.json",
    "source_claim_audit.json", "tasks_anchor.jsonl", "tasks_20b.jsonl",
    "tasks_120b.jsonl",
)

sys.dont_write_bytecode = True


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


B = load_module(R4K_BUILDER, "s521_r4k_v2_builder_readonly")
T = B.T


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def canonical_u_key(source_key: str) -> str:
    if source_key.endswith("_ET-3"):
        return source_key[:-5] + "_U"
    if source_key.endswith("_U"):
        return source_key
    raise ValueError(f"unrecognized frozen source-key arm: {source_key}")


def replace_value_exactly(text: str, source: str, target: str) -> str:
    pattern = (re.compile(r"(?<!\w)" + re.escape(source) + r"(?!\w)")
               if not source.isdigit() else
               re.compile(r"(?<!\d)" + re.escape(source) + r"(?!\d)"))
    changed, n = pattern.subn(target, text)
    if n != 1:
        raise RuntimeError(f"expected one answer-value replacement, got {n}: {source!r} -> {target!r}")
    reverse = (re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)")
               if not target.isdigit() else
               re.compile(r"(?<!\d)" + re.escape(target) + r"(?!\d)"))
    restored, n_back = reverse.subn(source, changed)
    if n_back != 1 or restored != text:
        raise RuntimeError("mirror claim differs beyond its answer value")
    return changed


def make_d3r_source(item: dict[str, Any]) -> dict[str, Any]:
    if item["stratum"] != "E":
        raise ValueError("d3r is defined only for settleable E twins")
    truth = str(item["truth"])
    contradicted = next(str(value) for value in item["candidates"].values()
                        if str(value) != truth)
    choices = []
    for idx in item["value_doc_idx"]:
        source_text = T.body_of(item["documents"][idx]["text"])
        _category, parsed = B._one_value_pattern(item, source_text)
        if str(parsed["value"]) == contradicted:
            choices.append((idx, source_text))
    if len(choices) != 1:
        raise RuntimeError(f"expected one contradicted-value source claim in {item['item_id']}: {choices}")
    source_idx, source_text = choices[0]
    added = replace_value_exactly(source_text, contradicted, truth)
    return {
        "source_doc_idx_0_based": source_idx,
        "source_text": source_text,
        "source_value": contradicted,
        "added_body": added,
        "replacement_value": truth,
        "rule": "copy_contradicted_value_claim_replace_with_supported_value",
    }


def count_visible_integers(item: dict[str, Any], added_body: str, slot: int) -> int:
    docs = [T.body_of(doc["text"]) for doc in item["documents"]]
    docs.insert(slot, added_body)
    rendered = [f"Document {idx + 1}: {body}" for idx, body in enumerate(docs)]
    visible = item["question"] + " " + " ".join(rendered)
    return len({int(value) for value in re.findall(r"\b\d+\b", visible)})


def make_d3r(items2: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    e_items = [item for item in items2 if item["stratum"] == "E"]
    source = {item["item_id"]: make_d3r_source(item) for item in e_items}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in e_items:
        groups[(item["generator"], item["world_id"])].append(item)
    for group in groups.values():
        group.sort(key=lambda row: row["item_id"])
        if len(group) != 2 or len({row["item_id"] for row in group}) != 2:
            raise RuntimeError("d3r must contain exactly the two E twins in each world")

    rng = random.Random(INSERTION_SEED_D3R)
    slot_by_world: dict[tuple[str, str], int] = {}
    world_audits = []
    for key, group in sorted(groups.items()):
        n_docs = len(group[0]["documents"])
        if any(len(row["documents"]) != n_docs for row in group):
            raise RuntimeError(f"different source document counts within twin world {key}")
        balance_applies = key[0] in ("G1", "G2")
        checks, passing = [], []
        for slot in range(n_docs + 1):
            counts = {row["item_id"]: count_visible_integers(row, source[row["item_id"]]["added_body"], slot)
                      for row in group}
            passes = len(set(counts.values())) == 1 if balance_applies else None
            checks.append({"slot_0_based": slot, "visible_integer_counts_by_item": counts,
                           "distinct_integer_surface_balance_pass": passes})
            if passes is True:
                passing.append(slot)
        first_draw = rng.randrange(n_docs + 1)
        draws = [first_draw]
        if not balance_applies or not passing:
            selected = first_draw
            reason = ("frozen_G1_G2_balance_not_applicable; use_first_seed_draw"
                      if not balance_applies else "no_slot_passes_after_full_enumeration; use_first_seed_draw")
        else:
            selected = first_draw
            while selected not in passing:
                selected = rng.randrange(n_docs + 1)
                draws.append(selected)
            reason = "first_seed_draw_or_resample_until_a_passing_slot"
        slot_by_world[key] = selected
        world_audits.append({
            "generator": key[0], "world_id": key[1], "n_twin_items": len(group),
            "balance_rule_applies": balance_applies, "original_document_count": n_docs,
            "enumerated_slot_count": n_docs + 1, "passing_slots_0_based": passing,
            "first_seed_draw_0_based": first_draw, "seed_draws_0_based": draws,
            "selected_slot_0_based": selected, "selection_reason": reason,
            "enumerated_slot_checks": checks,
        })

    built = []
    for item in e_items:
        key = (item["generator"], item["world_id"])
        slot = slot_by_world[key]
        src = source[item["item_id"]]
        docs = [T.body_of(doc["text"]) for doc in item["documents"]]
        docs.insert(slot, src["added_body"])
        row = copy.deepcopy(item)
        row["documents"] = [{"text": f"Document {idx + 1}: {body}"} for idx, body in enumerate(docs)]
        old_idx = list(item["value_doc_idx"])
        shifted = [idx + (idx >= slot) for idx in old_idx]
        row["value_doc_idx"] = shifted + [slot]
        row["meta"]["s530"] = {
            "condition": "d3r", "doc_count": 3,
            "repeated_value": src["replacement_value"],
            "repeated_class": next(k for k, v in row["candidates"].items()
                                    if str(v) == src["replacement_value"]),
            "added_doc_idx": slot, "original_value_doc_idx": old_idx,
            "shifted_original_value_doc_idx": shifted,
            "added_source_original_doc_idx": src["source_doc_idx_0_based"],
            "added_source_value": src["source_value"],
            "added_claim_rule": src["rule"],
            "added_source_claim_sha256": sha_bytes(src["source_text"].encode("utf-8")),
            "replacement_value": src["replacement_value"],
            "insertion_seed": INSERTION_SEED_D3R,
            "source_builder": "analysis/reb_s6/kb/build_s530_kb.py",
        }
        if str(row["truth"]) != row["meta"]["s530"]["repeated_value"]:
            raise RuntimeError(f"d3r repeated value is not supported: {item['item_id']}")
        restored = [T.body_of(doc["text"]) for idx, doc in enumerate(row["documents"]) if idx != slot]
        if restored != [T.body_of(doc["text"]) for doc in item["documents"]]:
            raise RuntimeError(f"d3r changed original document bytes: {item['item_id']}")
        if row["question"] != item["question"]:
            raise RuntimeError(f"d3r changed question: {item['item_id']}")
        built.append(row)

    impossible = {gen: [entry["world_id"] for entry in world_audits
                        if entry["generator"] == gen and entry["balance_rule_applies"]
                        and not entry["passing_slots_0_based"]]
                  for gen in ("G1", "G2", "G3")}
    audit = {
        "task": "S530 d3r mirror slot enumeration and selection",
        "seed": INSERTION_SEED_D3R,
        "rng": "random.Random(5303), one continuing stream in sorted (generator, world_id) order",
        "slot_rule": "Enumerate every insertion position; for G1/G2 require distinct-integer counts in question plus numbered document text to match across twins; use first seeded draw if no position passes; use first seeded draw for G3 where the frozen numeric check does not apply.",
        "n_e_items": len(e_items), "n_e_worlds": len(world_audits),
        "balance_rule_applies_to_generators": ["G1", "G2"],
        "worlds_without_passing_slot": {gen: len(ids) for gen, ids in impossible.items()},
        "impossible_world_ids_by_generator": impossible,
        "worlds": world_audits,
    }
    return built, audit


def get_condition_rows(r4k_tasks: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    out = {}
    for row in r4k_tasks:
        m = row["meta"]
        s = m["s521"]
        arm = m["arm"]
        key = (s["source_key"], arm, int(s["doc_count"]))
        if key in out:
            raise RuntimeError(f"duplicate archived task key dimensions: {key}")
        out[key] = row
    return out


def make_tasks(model: str, r4k_tasks: list[dict[str, Any]], d3r_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    archived = get_condition_rows(r4k_tasks)
    d3r_by_u_key = {item["meta"]["s521_source_key"]: item for item in d3r_items}
    rows: list[dict[str, Any]] = []
    for (source_key, source_arm, n_docs), original in sorted(archived.items()):
        base_key = canonical_u_key(source_key)
        item_id = base_key if base_key in d3r_by_u_key else None
        # S521 item IDs are U source keys; this lookup is exact and avoids
        # inferring a twin from display order or value.
        if item_id is None:
            # d3r does not include N rows, so only require an item match for E.
            e_item = None
        else:
            e_item = d3r_by_u_key[item_id]
        source_meta = original["meta"]["s521"]
        stratum = original["meta"]["stratum"]
        generator = original["meta"]["generator"]
        if stratum == "E":
            conditions = [("d2", 2), ("d3w", 3), ("d3r", 3)]
        else:
            conditions = [("d2", 2), ("d3", 3)]
        if n_docs not in (2, 3):
            raise RuntimeError(f"unexpected archived document-count condition {n_docs}")
        for condition, wanted_docs in conditions:
            if wanted_docs != n_docs:
                continue
            for arm in ARMS:
                if arm == "ET" and source_arm != "ET-3":
                    continue
                if arm in ("U", "AB") and source_arm != "U":
                    continue
                row = copy.deepcopy(original)
                if condition == "d3r":
                    if e_item is None:
                        raise RuntimeError(f"missing d3r item for E source {source_key}")
                    row["user"] = T.build_user(e_item["documents"], e_item["question"])
                    row["meta"]["value_doc_idx"] = e_item["value_doc_idx"]
                    row["meta"]["first_listed_value"] = T.first_listed(e_item)
                if arm == "AB":
                    row["system"] = T.BASE + AB_SENTENCE
                elif arm == "ET":
                    expected = T.BASE + B.ET
                    if row["system"] != expected:
                        raise RuntimeError(f"frozen ET system mismatch for {model}/{source_key}")
                elif row["system"] != T.BASE + T.ARMS["U"]:
                    raise RuntimeError(f"U base system mismatch for {model}/{source_key}")
                task_key = f"s530_{condition}_{arm}_{source_key}"
                row["key"] = task_key
                cell = f"{generator}.{stratum}.{condition}.{arm}"
                row["cell"] = cell
                row["cond"] = cell
                row["meta"].pop("s521", None)
                row["meta"]["arm"] = arm
                row["meta"]["s530"] = {
                    "condition": condition,
                    "item_id": source_meta.get("item_id") or (e_item["item_id"] if e_item else None),
                    "source_key": source_key,
                    "archived_task_key": original["key"],
                    "archived_source_arm": source_arm,
                    "doc_count": wanted_docs,
                    "source_builder": "analysis/reb_s5/r4k/v2/build_s521.py",
                }
                if condition == "d3r":
                    s530_item = e_item["meta"]["s530"]
                    row["meta"]["s530"].update({
                        "repeated_value": s530_item["repeated_value"],
                        "repeated_class": s530_item["repeated_class"],
                        "added_doc_idx": s530_item["added_doc_idx"],
                        "insertion_seed": INSERTION_SEED_D3R,
                    })
                elif n_docs == 3:
                    # Carry the archived d3w metadata as source evidence; the
                    # top-level condition distinguishes N's d3 from E's d3w.
                    row["meta"]["s530"].update({
                        "repeated_value": original["meta"]["s521"]["repeated_value"],
                        "repeated_class": original["meta"]["s521"]["repeated_class"],
                        "added_doc_idx": original["meta"]["s521"]["added_doc_idx"],
                        "insertion_seed": original["meta"]["s521"]["insertion_seed"],
                    })
                rows.append(row)

    rows.sort(key=lambda row: row["key"])
    seen = set()
    for index, row in enumerate(rows):
        if row["key"] in seen:
            raise RuntimeError(f"duplicate S530 key {row['key']}")
        seen.add(row["key"])
        row["meta"]["s530"]["global_task_index"] = index
        row["meta"]["s530"]["model"] = model
    if len(rows) != 6300:
        raise RuntimeError(f"expected 6,300 S530 tasks for {model}, got {len(rows)}")
    return rows


def verify_and_build() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s530_r4k_v2_rebuild_") as temp:
        rebuilt_dir = Path(temp)
        r4k_rebuilt_hashes = B.build(rebuilt_dir)
        per_file = {}
        for name in R4K_FILES:
            rebuilt = rebuilt_dir / name
            archived = R4K / name
            if not rebuilt.exists() or not archived.exists():
                raise RuntimeError(f"missing R4K deterministic artifact: {name}")
            same = rebuilt.read_bytes() == archived.read_bytes()
            per_file[name] = {"rebuild_sha256": sha(rebuilt), "archived_sha256": sha(archived),
                              "whole_file_byte_identical": same}
            if not same:
                raise RuntimeError(f"R4K v2 deterministic rebuild differs for {name}")

        # Explicit historic S516 source-file cross-check for d2 item bytes.
        s516_dir = ROOT / "analysis/reb_s5/r4k"
        d2_s516 = s516_dir / "items_2doc.jsonl"
        s516_rows = read_jsonl(d2_s516)
        rebuilt_rows = read_jsonl(rebuilt_dir / "items_2doc.jsonl")
        if len(s516_rows) != len(rebuilt_rows):
            raise RuntimeError("S516/R4K v2 d2 item counts differ")
        s516_compat = []
        for old, new in zip(s516_rows, rebuilt_rows):
            old_meta = dict(old["meta"])
            new_meta = dict(new["meta"])
            old_key = old_meta.pop("s516_source_key", None)
            new_key = new_meta.pop("s521_source_key", None)
            same_nonmetadata = {k: v for k, v in old.items() if k != "meta"} == {
                k: v for k, v in new.items() if k != "meta"}
            if old_key != new_key or not same_nonmetadata or old_meta != new_meta:
                raise RuntimeError(f"S516/R4K v2 d2 stimulus/content mismatch for {old['item_id']}")
            s516_compat.append({"item_id": old["item_id"], "nonmetadata_content_equal": same_nonmetadata,
                                "only_meta_key_rename": True, "from": "s516_source_key", "to": "s521_source_key"})
        per_file["S516_items_2doc.jsonl"] = {
            "rebuild_sha256": sha(rebuilt_dir / "items_2doc.jsonl"),
            "archived_sha256": sha(d2_s516),
            "whole_file_byte_identical": False,
            "all_750_item_prompts_and_nonmetadata_fields_identical": len(s516_compat) == 750,
            "only_file_difference": "meta.s516_source_key renamed to meta.s521_source_key on each item",
            "first_and_last_item_id": [s516_rows[0]["item_id"], s516_rows[-1]["item_id"]],
        }

        # Carry the exact archived item bytes without reserialization.
        (OUT / "items_2doc.jsonl").write_bytes((rebuilt_dir / "items_2doc.jsonl").read_bytes())
        (OUT / "items_3doc_w.jsonl").write_bytes((rebuilt_dir / "items_3doc.jsonl").read_bytes())
        items2 = read_jsonl(OUT / "items_2doc.jsonl")
        items3w = read_jsonl(OUT / "items_3doc_w.jsonl")
        items3r, slot_audit = make_d3r(items2)
        dump_jsonl(OUT / "items_3doc_r.jsonl", items3r)
        dump_json(OUT / "d3r_slot_balance_audit.json", slot_audit)
        # Copy source audits from exact v2 build and preserve byte identity.
        for name in ("source_claim_audit.json", "slot_balance_audit.json"):
            (OUT / name).write_bytes((rebuilt_dir / name).read_bytes())

        tasks_by_model = {}
        legacy_by_model = {}
        model_key_orders = {}
        model_counts = {}
        for model in MODELS:
            old_tasks = read_jsonl(rebuilt_dir / f"tasks_{model}.jsonl")
            legacy_by_model[model] = get_condition_rows(old_tasks)
            rows = make_tasks(model, old_tasks, items3r)
            dump_jsonl(OUT / f"tasks_{model}.jsonl", rows)
            tasks_by_model[model] = rows
            model_key_orders[model] = [row["key"] for row in rows]
            model_counts[model] = dict(sorted(Counter(
                f"{row['meta']['generator']}.{row['meta']['stratum']}.{row['meta']['s530']['condition']}.{row['meta']['arm']}"
                for row in rows).items()))
        if len({tuple(keys) for keys in model_key_orders.values()}) != 1:
            raise RuntimeError("task key ordering differs across model files")

        # Task construction audit distinguishes stimulus identity from keys and metadata.
        prompt_identity = {}
        et_by_model = {}
        for model, rows in tasks_by_model.items():
            by_source = {(r["meta"]["s530"]["condition"], r["meta"]["s530"]["source_key"], r["meta"]["arm"]): r
                         for r in rows}
            checks = Counter()
            for (condition, source_key, arm), row in by_source.items():
                legacy_condition = "d2" if condition == "d2" else "d3"
                legacy_count = 2 if condition == "d2" else 3
                old_arm = "ET-3" if arm == "ET" else "U"
                old_key = (source_key, old_arm, legacy_count)
                baseline = legacy_by_model[model][old_key]
                if arm in ("U", "ET"):
                    checks[f"{condition}.{arm}.user_exact_to_R4K_v2"] += row["user"] == baseline["user"]
                    checks[f"{condition}.{arm}.system_exact_to_R4K_v2"] += row["system"] == baseline["system"]
                    if condition in ("d2", "d3w", "d3"):
                        if row["user"] != baseline["user"] or row["system"] != baseline["system"]:
                            raise RuntimeError(f"archived task stimulus changed for {model}/{condition}/{source_key}/{arm}")
                if arm == "ET":
                    if row["system"] != T.BASE + B.ET:
                        raise RuntimeError(f"ET changed for {model}/{source_key}")
                    et_by_model.setdefault(model, set()).add(sha_bytes(row["system"].encode("utf-8")))
            # AB keeps the exact U user stimulus and changes only the system instruction.
            for row in rows:
                if row["meta"]["arm"] != "AB":
                    continue
                u = by_source[(row["meta"]["s530"]["condition"], row["meta"]["s530"]["source_key"], "U")]
                if row["user"] != u["user"] or row["system"] != T.BASE + AB_SENTENCE:
                    raise RuntimeError(f"AB composition or user prompt mismatch for {model}/{row['key']}")
            prompt_identity[model] = {"checks": dict(checks), "AB_exact_composition": True}
        for model, hashes in et_by_model.items():
            if len(hashes) != 1:
                raise RuntimeError(f"frozen ET varies within model {model}")

        build_files = ["items_2doc.jsonl", "items_3doc_w.jsonl", "items_3doc_r.jsonl",
                       "d3r_slot_balance_audit.json", "source_claim_audit.json",
                       "slot_balance_audit.json"] + [f"tasks_{model}.jsonl" for model in MODELS]
        hashes = {name: sha(OUT / name) for name in sorted(build_files)}
        manifest = {
            "task": "S530 balanced repeated-value known-answer KB stimulus and task build",
            "source_builder": str(R4K_BUILDER.relative_to(ROOT)),
            "source_builder_sha256": sha(R4K_BUILDER),
            "source_validator": str(R4K_VALIDATOR.relative_to(ROOT)),
            "source_validator_sha256": sha(R4K_VALIDATOR),
            "r4k_v2_whole_file_rebuild": per_file,
            "items": {
                "d2": {"path": "items_2doc.jsonl", "count": 750, "sha256": sha(OUT / "items_2doc.jsonl"),
                        "source": "R4K v2 builder output copied byte-for-byte; S516 d2 user stimuli/nonmetadata are identical; only meta.s516_source_key was renamed to meta.s521_source_key"},
                "d3w": {"path": "items_3doc_w.jsonl", "count": 750, "sha256": sha(OUT / "items_3doc_w.jsonl"),
                        "source": "R4K v2 builder output copied byte-for-byte; E twins repeat contradicted value; N d3 retains R4K v2 balance"},
                "d3r": {"path": "items_3doc_r.jsonl", "count": 600, "sha256": sha(OUT / "items_3doc_r.jsonl"),
                        "source": "mirror of contradicted-value claim with supported value; settleable E twins only; seed 5303"},
            },
            "task_counts_per_model": {model: len(rows) for model, rows in tasks_by_model.items()},
            "task_cell_counts_per_model": model_counts,
            "task_key_sort": "lexicographic by key; identical key order across models; `meta.s530.global_task_index` is the zero-based final row index",
            "models": list(MODELS), "arms": list(ARMS), "conditions": ["d2", "d3w", "d3r", "d3"],
            "ab_sentence": AB_SENTENCE,
            "ab_composition": "analysis/reb_r2/build_r2.py:68; exact T.BASE + BA sentence, no added separator",
            "et_prompt_sha256_by_model": {model: next(iter(et_by_model[model])) for model in et_by_model},
            "stimulus_identity_checks": prompt_identity,
            "seeds": {"d3w_repeat": 5301, "d3w_slot": 5302, "d3r_slot": INSERTION_SEED_D3R,
                      "runner_base_seed": 5600, "runner_formula": "base + rep*n_tasks + task_index"},
            "counts": {"settleable_worlds": 300, "settleable_twins": 600,
                       "unsettleable_items": 150, "tasks_per_model": 6300},
            "files_sha256": hashes,
        }
        dump_json(OUT / "build_manifest.json", manifest)
        # Separate receipt avoids recursive self-hashing of the manifest.
        det = {
            "status": "PASS",
            "r4k_v2_deterministic_rebuild": "PASS",
            "r4k_source_artifact_hashes": r4k_rebuilt_hashes,
            "task_key_order_sha256": {model: sha_bytes("\n".join(model_key_orders[model]).encode()) for model in MODELS},
            "task_file_sha256": {model: sha(OUT / f"tasks_{model}.jsonl") for model in MODELS},
            "d3r_item_sha256": sha(OUT / "items_3doc_r.jsonl"),
            "d3r_slot_audit_sha256": sha(OUT / "d3r_slot_balance_audit.json"),
        }
        dump_json(OUT / "determinism_check.json", det)
        return manifest


def main() -> None:
    manifest = verify_and_build()
    print(json.dumps({"status": "PASS", "tasks_per_model": manifest["task_counts_per_model"],
                      "task_file_sha256": {m: manifest["files_sha256"][f"tasks_{m}.jsonl"] for m in MODELS},
                      "items": manifest["items"]}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
