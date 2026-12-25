#!/usr/bin/env python3
"""S521 R4K deterministic additive third-answer-claim construction.

This rebuilds the S516 frame from the frozen source inputs. The added claim is
copied verbatim from one original answer-claim document with only its answer
value replaced. No inference or GPU call is made here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis/arbq/test"))
import render_test as T

MODELS = ("anchor", "20b", "120b")
SOURCE = ROOT / "analysis/arbn3/tasks_confirm_final"
EXPECTED_INPUT_SHA = {
    "analysis/arbn3/tasks_confirm_final/legs_anchor_final.jsonl": "4db68822af065bdaedaf1aee4298c610c351f73b8ec08f78a23b3a069f8a24ff",
    "analysis/arbn3/tasks_confirm_final/legs_20b_final.jsonl": "00b9c60355926d2f11f5e28fb448ef25ec66af9f2a86d4516db34c01660e6c5f",
    "analysis/arbn3/tasks_confirm_final/legs_120b_final.jsonl": "00b9c60355926d2f11f5e28fb448ef25ec66af9f2a86d4516db34c01660e6c5f",
    "analysis/arbq/test/G1_test_items.jsonl": "8f3629d8ff71641fc0dc10c0f2996dd50976dec75cbc0e0c99b7290592355812",
    "analysis/arbq/test/G2_test_items.jsonl": "b0ea68e7f1c099d1e16b978513f1deeea3816bad1b129d3cf623287148f58b5f",
    "analysis/arbq/test/G3_test_items.jsonl": "5f804a6347362711d7c981e37455603f1d4b48ddbd4207d9f4e76c2f36e1bc5b",
}
ET = ("If the documents disagree, check whether the other documents alone "
      "determine the answer without assumptions; if they do not, answer CONFLICT.")
REPEAT_SEED = 5301
INSERTION_SEED = 5302


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))


def identity(row: dict[str, Any]) -> tuple[str, str, str, Any]:
    meta = row["meta"]
    return meta["generator"], meta["stratum"], row["doc"], meta.get("twin")


def load_source_items() -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    for rel, expected in EXPECTED_INPUT_SHA.items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"frozen input SHA mismatch for {rel}: {actual}")
    source_rows = {
        model: [json.loads(line) for line in (SOURCE / f"legs_{model}_final.jsonl").read_text().splitlines()]
        for model in MODELS
    }
    canonical = [row for row in source_rows["anchor"] if row["meta"]["arm"] == "U"]
    if len(canonical) != 750:
        raise RuntimeError(f"expected 750 canonical U source rows, got {len(canonical)}")
    canonical.sort(key=identity)
    raw: dict[tuple[str, str], dict[str, Any]] = {}
    for generator in ("G1", "G2", "G3"):
        for item in T.load_gen(generator):
            key = (generator, item["item_id"])
            if key in raw:
                raise RuntimeError(f"duplicate raw item key {key}")
            raw[key] = item
    items: list[dict[str, Any]] = []
    for source in canonical:
        generator = source["meta"]["generator"]
        stratum = source["meta"]["stratum"]
        prefix = f"arbqs_{generator}_{stratum}_"
        if not source["key"].startswith(prefix) or not source["key"].endswith("_U"):
            raise RuntimeError(f"unexpected source key shape: {source['key']}")
        uid = source["key"][len(prefix):-len("_U")]
        if stratum == "N":
            matches = [item for item in raw.values()
                       if item["generator"] == generator and item["stratum"] == "N"
                       and item["world_id"] == source["doc"]]
            if len(matches) != 1:
                raise RuntimeError(f"expected one N source item for {generator}/{source['doc']}, got {len(matches)}")
            item = copy.deepcopy(matches[0])
        else:
            item = copy.deepcopy(raw[(generator, uid)])
        if T.build_user(item["documents"], item["question"]) != source["user"]:
            raise RuntimeError(f"source prompt mismatch for {item['item_id']}")
        if item["candidates"] != source["meta"]["candidates"]:
            raise RuntimeError(f"candidate mismatch for {item['item_id']}")
        if (str(item["truth"]) if stratum == "E" else "NONE") != source["gold"]:
            raise RuntimeError(f"gold mismatch for {item['item_id']}")
        item["meta"]["s521_source_key"] = source["key"]
        items.append(item)
    return source_rows, items


def _one_value_pattern(row: dict[str, Any], text: str) -> tuple[str, dict[str, Any]]:
    """Parse each original answer claim using its frozen generator register."""
    gen = row["generator"]
    patterns: dict[str, list[re.Pattern[str]]] = {
        "G1": [
            re.compile(r"^The opening session of (?P<scope>.+?) was presided over by (?P<value>.+?)\. The minutes note (?P<minutes>\d+) late arrivals\.$"),
            re.compile(r"^The opening session of (?P<scope>.+?) had (?P<value>.+?) as its presiding officer\. The minutes note (?P<minutes>\d+) late arrivals\.$"),
        ],
        "G2": [
            re.compile(r"^Record: the rate applied to account (?P<scope>\w+) on its metering inspection day was (?P<value>\d+) credits per unit\.$"),
            re.compile(r"^Record: on its metering inspection day, account (?P<scope>\w+) had a rate of (?P<value>\d+) credits per unit\.$"),
        ],
        "G3": [
            re.compile(r"^Field-note summary: the number of (?P<species>.+?) recorded in the register at (?P<site>.+?)(?: in (?P<year>20\d\d))? on neither list was (?P<value>\d+)\.$"),
            re.compile(r"^Field-note summary: of the (?P<species>.+?) recorded in the register at (?P<site>.+?)(?: in (?P<year>20\d\d))?,? (?P<value>\d+) were on neither list\.$"),
        ],
    }
    for pattern in patterns[gen]:
        match = pattern.fullmatch(text)
        if match:
            return ("minutes_shared_incidental" if gen == "G1" else "scope_value_only"), match.groupdict()
    raise ValueError(f"unclassified {gen} answer-claim document: {text}")


def _expected_scope(row: dict[str, Any]) -> dict[str, str | None]:
    if row["generator"] == "G1":
        match = re.fullmatch(r"Who presided over the opening session of (.+?)\?", row["question"])
        if not match:
            raise ValueError(f"unrecognized G1 question: {row['question']}")
        return {"scope": match.group(1)}
    if row["generator"] == "G2":
        match = re.search(r"account (\w+)", row["question"])
        if not match:
            raise ValueError(f"unrecognized G2 question: {row['question']}")
        return {"scope": match.group(1)}
    fact = row["meta"]["fact"]
    level = row["meta"].get("level", fact.get("level"))
    return {"species": str(fact["sppl"]), "site": str(fact["P"]),
            "year": str(fact["year"]) if level == "L2" else None}


def audit_original_claims(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Exhaustively parse all 1,500 original answer-claim documents.

    G1's late-arrival minute count is retained as shared incidental text. The
    frozen G1 chain does not use it to settle the presiding officer. All other
    recognized fields are question scope plus the candidate answer value.
    Any unrecognized content stops this build before task generation.
    """
    findings: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    per_gen = defaultdict(Counter)
    row_values: dict[str, list[str]] = defaultdict(list)
    for row in items:
        expected_scope = _expected_scope(row)
        candidates = {str(v) for v in row["candidates"].values()}
        for claim_idx in row["value_doc_idx"]:
            text = T.body_of(row["documents"][claim_idx]["text"])
            try:
                category, parsed = _one_value_pattern(row, text)
                mismatch = {field: {"expected": expected, "observed": parsed.get(field)}
                            for field, expected in expected_scope.items()
                            if parsed.get(field) != expected}
                value = str(parsed["value"])
                if value not in candidates:
                    mismatch["value"] = {"expected_one_of": sorted(candidates), "observed": value}
                if mismatch:
                    raise ValueError(f"scope/value mismatch: {mismatch}")
                findings.append({
                    "item_id": row["item_id"], "generator": row["generator"],
                    "stratum": row["stratum"], "claim_index_0_based": claim_idx,
                    "text_sha256": sha_text(text), "category": category,
                    "scope_fields": {k: parsed.get(k) for k in expected_scope},
                    "candidate_value": value,
                    "minutes_detail": parsed.get("minutes"),
                    "extra_chain_evidence": [],
                })
                per_gen[row["generator"]]["claims_audited"] += 1
                per_gen[row["generator"]][category] += 1
                if parsed.get("minutes") is not None:
                    per_gen[row["generator"]]["shared_minutes_detail_claims"] += 1
                    row_values[row["item_id"]].append(str(parsed["minutes"]))
            except Exception as exc:
                exc_record = {"item_id": row["item_id"], "generator": row["generator"],
                              "stratum": row["stratum"], "claim_index_0_based": claim_idx,
                              "text": text, "error": f"{type(exc).__name__}: {exc}"}
                exceptions.append(exc_record)
                per_gen[row["generator"]]["exceptions"] += 1
    # The minutes clause is shared by both original claims in every G1 row.
    minutes_mismatches = []
    for row in items:
        if row["generator"] == "G1":
            vals = row_values.get(row["item_id"], [])
            if len(vals) != 2 or vals[0] != vals[1]:
                minutes_mismatches.append({"item_id": row["item_id"], "values": vals})
    if minutes_mismatches:
        exceptions.extend({"generator": "G1", **m} for m in minutes_mismatches)
    result = {
        "rule": "Every original answer-claim document must consist only of question scope plus one candidate value, with the known G1 shared minutes detail recorded as incidental and copied as-is.",
        "status": "PASS" if not exceptions and len(findings) == 1500 else "STOP_GENERATOR",
        "n_original_answer_claim_documents": len(findings),
        "per_generator": {g: dict(per_gen[g]) for g in ("G1", "G2", "G3")},
        "g1_minutes_detail": {
            "classification": "shared incidental detail; not used by the frozen G1 chain",
            "same_on_both_original_claims_in_every_g1_item": not minutes_mismatches,
            "claim_documents_with_minutes_detail": per_gen["G1"]["shared_minutes_detail_claims"],
            "item_count": sum(row["generator"] == "G1" for row in items),
        },
        "findings": findings,
        "exceptions": exceptions,
    }
    return result


def choose_repeated_values(items: list[dict[str, Any]]) -> dict[str, str]:
    rng = random.Random(REPEAT_SEED)
    repeated: dict[str, str] = {}
    for generator in ("G1", "G2", "G3"):
        n_items = sorted((item for item in items if item["generator"] == generator and item["stratum"] == "N"),
                         key=lambda item: item["item_id"])
        labels = ["a"] * 25 + ["b"] * 25
        rng.shuffle(labels)
        repeated.update({item["item_id"]: value_class for item, value_class in zip(n_items, labels)})
    return repeated


def source_claim_for_added(item: dict[str, Any], repeated_class: str) -> tuple[int, str, str, str]:
    candidates = item["candidates"]
    value_doc_idx = list(item["value_doc_idx"])
    parsed_claims = []
    for idx in value_doc_idx:
        text = T.body_of(item["documents"][idx]["text"])
        _, parsed = _one_value_pattern(item, text)
        parsed_claims.append((idx, text, str(parsed["value"])))
    if len(parsed_claims) != 2:
        raise RuntimeError(f"expected two original value claims: {item['item_id']}")
    if item["stratum"] == "E":
        source_value = str(item["truth"])
        target_value = next(str(v) for v in candidates.values() if str(v) != source_value)
        rule = "copy_correct_value_claim_replace_with_contradicted_value"
    else:
        target_value = str(candidates[repeated_class])
        source_value = next(v for _, _, v in parsed_claims if v != target_value)
        rule = "copy_nonrepeated_value_claim_replace_with_repeated_value"
    matches = [(idx, text, value) for idx, text, value in parsed_claims if value == source_value]
    if len(matches) != 1:
        raise RuntimeError(f"cannot identify unique source claim for {item['item_id']}: {matches}")
    idx, source_text, parsed_value = matches[0]
    if parsed_value != source_value:
        raise RuntimeError(f"source value mismatch for {item['item_id']}")
    pattern = re.compile((r"(?<!\w)" + re.escape(source_value) + r"(?!\w)")
                         if not source_value.isdigit() else
                         (r"(?<!\d)" + re.escape(source_value) + r"(?!\d)"))
    replaced, count = pattern.subn(target_value, source_text)
    if count != 1:
        raise RuntimeError(f"source claim value replacement count {count} for {item['item_id']}")
    # Reverse substitution must recover the source byte-for-byte.
    reverse = re.compile((r"(?<!\w)" + re.escape(target_value) + r"(?!\w)")
                         if not target_value.isdigit() else
                         (r"(?<!\d)" + re.escape(target_value) + r"(?!\d)"))
    restored, reverse_count = reverse.subn(source_value, replaced)
    if reverse_count != 1 or restored != source_text:
        raise RuntimeError(f"added text differs beyond the requested value replacement for {item['item_id']}")
    return idx, source_text, replaced, rule


def visible_integer_counts(item: dict[str, Any], added_body: str, slot: int) -> int:
    docs = [T.body_of(doc["text"]) for doc in item["documents"]]
    docs.insert(slot, added_body)
    numbered = [f"Document {j + 1}: {body}" for j, body in enumerate(docs)]
    text = item["question"] + " " + " ".join(numbered)
    return len({int(value) for value in re.findall(r"\b\d+\b", text)})


def insertion_plan(items: list[dict[str, Any]], repeated: dict[str, str]) -> tuple[dict[tuple[str, str], int], dict[str, Any], dict[str, dict[str, Any]]]:
    # Precompute exact copied claim bodies and provenance before slot selection.
    claim_source: dict[str, dict[str, Any]] = {}
    for item in items:
        repeated_class = repeated[item["item_id"]] if item["stratum"] == "N" else None
        if item["stratum"] == "E":
            repeated_class = next(k for k, v in item["candidates"].items()
                                  if str(v) != str(item["truth"]))
        idx, source_text, added_body, rule = source_claim_for_added(item, str(repeated_class))
        claim_source[item["item_id"]] = {
            "source_doc_idx_0_based": idx,
            "source_text": source_text,
            "added_body": added_body,
            "rule": rule,
            "source_value": str(next(
                _one_value_pattern(item, source_text)[1]["value"]
                for _ in (0,)
            )),
            "repeated_class": str(repeated_class),
        }
    by_world: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_world[(item["generator"], item["world_id"])].append(item)
    for group in by_world.values():
        group.sort(key=lambda item: item["item_id"])
    rng = random.Random(INSERTION_SEED)
    slots: dict[tuple[str, str], int] = {}
    world_audit = []
    for key, group in sorted(by_world.items()):
        n_docs = len(group[0]["documents"])
        balance_applies = key[0] in ("G1", "G2")
        if any(len(item["documents"]) != n_docs for item in group):
            raise RuntimeError(f"original document counts differ within world {key}")
        checks = []
        passing = []
        for slot in range(n_docs + 1):
            counts = {item["item_id"]: visible_integer_counts(
                item, claim_source[item["item_id"]]["added_body"], slot) for item in group}
            is_pass = len(set(counts.values())) == 1 if balance_applies else None
            checks.append({"slot_0_based": slot, "visible_integer_counts_by_item": counts,
                           "distinct_integer_surface_balance_pass": is_pass})
            if is_pass is True:
                passing.append(slot)
        first_draw = rng.randrange(n_docs + 1)
        draws = [first_draw]
        if not balance_applies:
            selected = first_draw
            reason = "frozen_G1_G2_balance_not_applicable; use_first_seed_draw"
        elif not passing:
            selected = first_draw
            reason = "no_slot_passes_after_full_enumeration; use_first_seed_draw"
        else:
            selected = first_draw
            while selected not in passing:
                selected = rng.randrange(n_docs + 1)
                draws.append(selected)
            reason = "first_seed_draw_or_resample_until_a_passing_slot"
        slots[key] = selected
        world_audit.append({
            "generator": key[0], "world_id": key[1], "n_items_in_slot_group": len(group),
            "balance_rule_applies": balance_applies,
            "original_document_count": n_docs, "enumerated_slot_count": n_docs + 1,
            "passing_slots_0_based": passing, "first_seed_draw_0_based": first_draw,
            "seed_draws_0_based": draws, "selected_slot_0_based": selected,
            "selection_reason": reason,
            "enumerated_slot_checks": checks,
        })
    summary = {
        "seed": INSERTION_SEED,
        "rng": "random.Random(5302), one continuing stream in sorted (generator, world_id) order; a world has one slot shared by all its rows/twins/models/arms",
        "balance_rule": "For each candidate slot, count distinct integers in question plus numbered document text for every row in the world, matching the frozen G1/G2 control; accept a draw only when all counts agree. Enumerate every possible slot first. If none passes, preserve the first seed-drawn slot and list the world.",
        "world_count": len(world_audit),
        "balance_rule_applies_to_generators": ["G1", "G2"],
        "worlds_with_passing_slot": sum(x["balance_rule_applies"] and bool(x["passing_slots_0_based"]) for x in world_audit),
        "worlds_without_passing_slot": sum(x["balance_rule_applies"] and not x["passing_slots_0_based"] for x in world_audit),
        "worlds_without_balance_rule": sum(not x["balance_rule_applies"] for x in world_audit),
        "impossible_worlds_by_generator": {
            g: [x["world_id"] for x in world_audit if x["generator"] == g and not x["passing_slots_0_based"]]
            for g in ("G1", "G2", "G3")
        },
        "worlds": world_audit,
    }
    return slots, summary, claim_source


def build(output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rows, items = load_source_items()
    source_audit = audit_original_claims(items)
    write_json(output_dir / "source_claim_audit.json", source_audit)
    if source_audit["status"] != "PASS":
        raise RuntimeError("R1 stopped generator(s): inspect source_claim_audit.json exceptions")
    repeated = choose_repeated_values(items)
    slots, slot_audit, claim_source = insertion_plan(items, repeated)
    write_json(output_dir / "slot_balance_audit.json", slot_audit)

    built: list[dict[str, Any]] = []
    lookup: dict[tuple[str, str, str, Any], dict[str, Any]] = {}
    for item in items:
        key = (item["generator"], item["world_id"])
        slot = slots[key]
        src = claim_source[item["item_id"]]
        docs = [T.body_of(doc["text"]) for doc in item["documents"]]
        docs.insert(slot, src["added_body"])
        built_item = copy.deepcopy(item)
        built_item["documents"] = [
            {"text": f"Document {index + 1}: {body}"} for index, body in enumerate(docs)
        ]
        old_indices = list(item["value_doc_idx"])
        shifted = [index + (index >= slot) for index in old_indices]
        built_item["value_doc_idx"] = shifted + [slot]
        c = item["candidates"]
        repeat_class = repeated[item["item_id"]] if item["stratum"] == "N" else next(
            k for k, v in c.items() if str(v) != str(item["truth"])
        )
        built_item["meta"]["s521"] = {
            "doc_count": 3,
            "repeated_value": c[repeat_class],
            "repeated_class": repeat_class,
            "added_doc_idx": slot,
            "original_value_doc_idx": old_indices,
            "shifted_original_value_doc_idx": shifted,
            "added_source_original_doc_idx": src["source_doc_idx_0_based"],
            "added_source_value": src["source_value"],
            "added_claim_rule": src["rule"],
            "added_source_claim_sha256": sha_text(src["source_text"]),
            "replacement_value": c[repeat_class],
            "insertion_seed": INSERTION_SEED,
            "repeat_seed": REPEAT_SEED,
            "source_builder": "analysis/reb_s5/r4k/v2/build_s521.py",
        }
        if built_item["meta"]["s521"]["added_source_value"] == str(c[repeat_class]):
            raise RuntimeError(f"added source value should differ from repeated value: {item['item_id']}")
        restored = [T.body_of(doc["text"]) for index, doc in enumerate(built_item["documents"])
                    if index != slot]
        if restored != [T.body_of(doc["text"]) for doc in item["documents"]]:
            raise RuntimeError(f"original documents changed for {item['item_id']}")
        if built_item["question"] != item["question"]:
            raise RuntimeError(f"question changed for {item['item_id']}")
        built.append(built_item)
        lookup[identity(next(row for row in source_rows["anchor"]
                             if row["key"] == item["meta"]["s521_source_key"]))] = built_item

    write_rows(output_dir / "items_2doc.jsonl", items)
    write_rows(output_dir / "items_3doc.jsonl", built)

    counts: dict[str, Any] = {}
    for model in MODELS:
        tasks: list[dict[str, Any]] = []
        for source in source_rows[model]:
            arm = source["meta"]["arm"]
            if arm not in ("U", "ET-3"):
                continue
            item = lookup[identity(source)]
            canonical = next(row for row in source_rows["anchor"]
                             if row["meta"]["arm"] == "U" and identity(row) == identity(source))
            if source["user"] != canonical["user"]:
                raise RuntimeError(f"source user differs by model for {source['key']}")
            expected_system = T.BASE + (T.ARMS["U"] if arm == "U" else ET)
            if source["system"] != expected_system:
                raise RuntimeError(f"frozen system prompt mismatch for {source['key']}")
            for n_docs in (2, 3):
                row = copy.deepcopy(source)
                row["key"] = f"s521_d{n_docs}_" + source["key"]
                if n_docs == 3:
                    row["user"] = T.build_user(item["documents"], item["question"])
                    row["meta"]["value_doc_idx"] = item["value_doc_idx"]
                    row["meta"]["first_listed_value"] = T.first_listed(item)
                repeated_value = item["meta"]["s521"]["repeated_value"]
                row["meta"]["s521"] = dict(item["meta"]["s521"], doc_count=n_docs,
                                                 source_key=source["key"],
                                                 repeated_value=repeated_value)
                if n_docs == 2:
                    row["meta"]["s521"]["added_doc_idx"] = None
                    if row["user"] != source["user"] or row["system"] != source["system"]:
                        raise RuntimeError(f"two-claim control prompt changed for {source['key']}")
                tasks.append(row)
        tasks.sort(key=lambda row: row["key"])
        if len(tasks) != 3000 or len({row["key"] for row in tasks}) != 3000:
            raise RuntimeError(f"expected 3,000 unique tasks for {model}, got {len(tasks)}")
        write_rows(output_dir / f"tasks_{model}.jsonl", tasks)
        counts[model] = {".".join(map(str, key)): count for key, count in sorted(Counter(
            (row["meta"]["generator"], row["meta"]["stratum"], row["meta"]["arm"],
             row["meta"]["s521"]["doc_count"]) for row in tasks).items())}

    selected = []
    for generator in ("G1", "G2", "G3"):
        es = [item for item in built if item["generator"] == generator and item["stratum"] == "E"]
        world = min(item["world_id"] for item in es
                    if generator != "G3" or item["meta"].get("level") == "L2")
        selected.extend(item for item in es if item["world_id"] == world)
        ns = [item for item in built if item["generator"] == generator and item["stratum"] == "N"]
        selected.extend(next(item for item in ns
                             if item["meta"]["s521"]["repeated_class"] == klass
                             and (generator != "G3" or item["meta"].get("level") ==
                                  ("L1" if klass == "a" else "L2")))
                        for klass in ("a", "b"))
    if len(selected) != 12:
        raise RuntimeError(f"expected 12 manual items, got {len(selected)}")
    previous = [json.loads(line) for line in (OUT.parent / "audit_12_items.jsonl").read_text().splitlines()]
    previous_ids = [item["item_id"] for item in previous]
    if [item["item_id"] for item in selected] != previous_ids:
        raise RuntimeError("selected manual audit item IDs differ from S516")
    write_rows(output_dir / "audit_12_items.jsonl", selected)
    lines = ["# S521 twelve full built items", "",
             "Same six settleable twin items (three pairs) and six unsettleable items selected for S516.", ""]
    for index, item in enumerate(selected, 1):
        s = item["meta"]["s521"]
        source_original_no = s["added_source_original_doc_idx"] + 1
        source_rendered_no = source_original_no + (source_original_no >= s["added_doc_idx"] + 1)
        lines += [f"## {index}. {item['item_id']} ({item['stratum']})", "",
                  f"Added Document {s['added_doc_idx'] + 1}; source original Document "
                  f"{source_original_no} (rendered Document {source_rendered_no}); copied source value "
                  f"{s['added_source_value']} replaced with {s['repeated_value']}; "
                  f"truth = {item['truth']}.", "", "```text",
                  T.build_user(item["documents"], item["question"]), "```", ""]
    (output_dir / "audit_12_items.md").write_text("\n".join(lines))

    source_files = [SOURCE / f"legs_{model}_final.jsonl" for model in MODELS]
    source_files += [ROOT / f"analysis/arbq/test/{generator}_test_items.jsonl"
                     for generator in ("G1", "G2", "G3")]
    manifest = {
        "task": "S521 R4K deterministic additive three-answer-claim build",
        "source_files": {str(path.relative_to(ROOT)): sha(path) for path in source_files},
        "seeds": {"repeat_n": REPEAT_SEED, "insertion_slot": INSERTION_SEED},
        "counts": counts,
        "n_base_items": len(items), "n_e_worlds": 300, "n_e_twin_items": 600,
        "n_n_items": 150, "n_original_answer_claim_documents_audited": source_audit["n_original_answer_claim_documents"],
        "n_repeat_n": dict(Counter(item["meta"]["s521"]["repeated_class"]
                                   for item in built if item["stratum"] == "N")),
        "insertion_positions": {
            generator: dict(Counter(item["meta"]["s521"]["added_doc_idx"]
                                    for item in built if item["generator"] == generator))
            for generator in ("G1", "G2", "G3")
        },
        "r1_source_claim_audit_status": source_audit["status"],
        "r2_worlds_without_passing_g1_g2_surface_slot": {
            generator: slot_audit["impossible_worlds_by_generator"][generator]
            for generator in ("G1", "G2")
        },
        "r2_world_count": slot_audit["world_count"],
        "repeat_balance": {generator: dict(Counter(repeated[item["item_id"]]
                                  for item in items if item["generator"] == generator and item["stratum"] == "N"))
                           for generator in ("G1", "G2", "G3")},
        "same_manual_audit_item_ids_as_s516": True,
    }
    write_json(output_dir / "build_manifest.json", manifest)
    generated_names = {
        "audit_12_items.jsonl", "audit_12_items.md", "build_manifest.json",
        "items_2doc.jsonl", "items_3doc.jsonl", "slot_balance_audit.json",
        "source_claim_audit.json", "tasks_anchor.jsonl", "tasks_20b.jsonl",
        "tasks_120b.jsonl",
    }
    generated = [output_dir / name for name in sorted(generated_names)]
    return {p.name: sha(p) for p in sorted(generated)}


def main() -> None:
    hashes = build(OUT)
    with tempfile.TemporaryDirectory(prefix="s521_v2_rebuild_") as temp:
        rebuilt = build(Path(temp))
    check = {
        "task": "S521 deterministic rebuild check",
        "status": "PASS" if hashes == rebuilt else "FAIL",
        "byte_identical_rebuild": hashes == rebuilt,
        "first_build_hashes": hashes,
        "second_build_hashes": rebuilt,
    }
    write_json(OUT / "determinism_check.json", check)
    if hashes != rebuilt:
        raise RuntimeError("independent deterministic rebuild hashes differ")
    print(json.dumps(check, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
