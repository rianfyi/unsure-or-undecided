#!/usr/bin/env python3
"""Frozen, deterministic R3 task selection for S531.

R3 keeps a generator-stratified half-sample of P1 items and all of the R2 P2
scope. The selection is based only on frozen item identity, never on smoke
results. Every returned task is an original mapping from the supplied bank;
this module does not rewrite task IDs, seeds, or row ordering.
"""
from __future__ import annotations

import collections
import hashlib
import json
from typing import Any, Iterable


FROZEN_TASK_SHA256 = "2d98d1ed35be8450426450b4aceed5ad60084c6d66dce1f08093d4b1626afbfe"
FROZEN_TASK_COUNT = 9152
# Semantic fingerprint of the full frozen task bank: canonical JSON for each
# row (sorted keys, compact separators), sorted by task_id, UTF-8 encoded.
# Unlike the file-byte SHA above, this stays stable if callers pass rows in a
# different order or the JSONL has different whitespace.
FROZEN_TASK_CANONICAL_SHA256 = "3848202f280775d889de5b439ac2d7c4b21bf99a87a78418654becf832137e99"

GENERATORS = ("G1", "G2", "G3")
P1_METHODS = ("MADAM", "U", "ET")
_P1_CELLS = ("E", "N")
_P2_R2_CELLS = {
    ("MADAM", "conflict"),
    ("MADAM", "agree_1"),
    ("U", "conflict"),
    ("ET", "conflict"),
    ("ET", "agree_1"),
    ("AG", "agree_1"),
}
_METHODS_SET = set(P1_METHODS)
_EXPECTED_COMPOSITION = {
    ("P1", "ASTUTE", "E"): 600,
    ("P1", "ASTUTE", "N"): 150,
    ("P1", "ET", "E"): 600,
    ("P1", "ET", "N"): 150,
    ("P1", "MADAM", "E"): 600,
    ("P1", "MADAM", "N"): 150,
    ("P1", "U", "E"): 600,
    ("P1", "U", "N"): 150,
    ("P2", "AG", "agree_1"): 94,
    ("P2", "ASTUTE", "agree_1"): 94,
    ("P2", "ASTUTE", "conflict"): 94,
    ("P2", "ET", "agree_1"): 94,
    ("P2", "ET", "conflict"): 94,
    ("P2", "MADAM", "agree_1"): 94,
    ("P2", "MADAM", "conflict"): 94,
    ("P2", "U", "conflict"): 94,
    ("P3", "ASTUTE", "d3.N"): 150,
    ("P3", "ASTUTE", "d3r.E"): 600,
    ("P3", "ASTUTE", "d3w.E"): 600,
    ("P3", "ET", "d3.N"): 150,
    ("P3", "ET", "d3r.E"): 600,
    ("P3", "ET", "d3w.E"): 600,
    ("P3", "MADAM", "d3.N"): 150,
    ("P3", "MADAM", "d3r.E"): 600,
    ("P3", "MADAM", "d3w.E"): 600,
    ("P3", "U", "d3.N"): 150,
    ("P3", "U", "d3r.E"): 600,
    ("P3", "U", "d3w.E"): 600,
}


def _bank_rows(tasks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate the full frozen bank's size, composition, and semantic identity."""
    rows = list(tasks)
    if len(rows) != FROZEN_TASK_COUNT:
        raise ValueError(
            "R3 selection requires the complete frozen task bank: expected "
            f"{FROZEN_TASK_COUNT} rows, got {len(rows)}"
        )

    seen_ids: set[str] = set()
    composition: collections.Counter[tuple[str, str, str]] = collections.Counter()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("every frozen task row must be a dictionary")
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("every frozen task needs a nonempty task_id")
        if task_id in seen_ids:
            raise ValueError("duplicate task_id in frozen bank: " + task_id)
        seen_ids.add(task_id)
        population, method, cell = row.get("population"), row.get("method"), row.get("cell")
        if not all(isinstance(value, str) and value for value in (population, method, cell)):
            raise ValueError("every frozen task needs population, method, and cell strings: " + task_id)
        composition[(population, method, cell)] += 1

    if composition != collections.Counter(_EXPECTED_COMPOSITION):
        missing = collections.Counter(_EXPECTED_COMPOSITION) - composition
        unexpected = composition - collections.Counter(_EXPECTED_COMPOSITION)
        raise ValueError(
            "frozen task bank cell counts differ from the recorded bank; "
            f"missing={dict(missing)}, unexpected={dict(unexpected)}"
        )

    try:
        canonical = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for row in sorted(rows, key=lambda item: item["task_id"])
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("frozen task bank contains a non-JSON task row") from exc
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != FROZEN_TASK_CANONICAL_SHA256:
        raise ValueError(
            "frozen task bank identity differs from the recorded bank: "
            f"canonical SHA-256 is {digest}"
        )
    return rows


def _selection(rows: list[dict[str, Any]]) -> tuple[set[tuple[str, str, str]], list[dict[str, Any]]]:
    """Return selected (generator, cell, item_key) identities and P1 manifest."""
    e_items: dict[tuple[str, str], dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    n_items: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    methods_by_item: dict[tuple[str, str], set[str]] = collections.defaultdict(set)

    for row in rows:
        if row["population"] != "P1" or row["method"] not in _METHODS_SET:
            continue
        if row["cell"] not in _P1_CELLS:
            continue
        meta = row.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("eligible P1 task lacks metadata: " + row["task_id"])
        generator = meta.get("generator")
        item_key = row.get("item_key")
        if generator not in GENERATORS or not isinstance(item_key, str) or not item_key:
            raise ValueError("eligible P1 task has invalid generator/item identity: " + row["task_id"])
        methods_by_item[(generator, item_key)].add(row["method"])
        if row["cell"] == "E":
            twin_id = meta.get("twin_id")
            twin = meta.get("twin")
            world = meta.get("world")
            # G1/G3 encode twin labels as a/b and lo/hi. G2's frozen source
            # has no twin label, so the ruling's twin_id is the authoritative
            # world key and the two distinct item keys establish the pair.
            if not isinstance(twin_id, str) or not twin_id:
                raise ValueError("settleable P1 task has invalid twin identity: " + row["task_id"])
            if not isinstance(world, str) or not world:
                raise ValueError("settleable P1 task has invalid world identity: " + row["task_id"])
            identity = e_items[(generator, twin_id)].get(item_key)
            row_identity = {"generator": generator, "world": world, "twin": twin, "twin_id": twin_id}
            if identity is not None and identity != row_identity:
                raise ValueError("inconsistent metadata across methods for " + item_key)
            e_items[(generator, twin_id)][item_key] = row_identity
        else:
            if meta.get("twin_id") is not None or meta.get("twin") is not None:
                raise ValueError("unsettleable P1 task unexpectedly has twin metadata: " + row["task_id"])
            identity = n_items[generator].get(item_key)
            row_identity = {"generator": generator, "world": meta.get("world"), "twin_id": None}
            if identity is not None and identity != row_identity:
                raise ValueError("inconsistent metadata across methods for " + item_key)
            n_items[generator][item_key] = row_identity

    if any(methods != _METHODS_SET for methods in methods_by_item.values()):
        raise ValueError("each eligible P1 item must have MADAM, U, and ET task rows")

    selected: set[tuple[str, str, str]] = set()
    manifest: list[dict[str, Any]] = []
    for generator in GENERATORS:
        worlds = {
            twin_id: items
            for (gen, twin_id), items in e_items.items()
            if gen == generator
        }
        if len(worlds) != 100:
            raise ValueError(f"frozen P1 {generator} E scope must contain 100 worlds, got {len(worlds)}")
        ranked_worlds: list[tuple[str, str]] = []
        for twin_id, items in worlds.items():
            if len(items) != 2:
                raise ValueError(f"frozen P1 world {twin_id} must have exactly two twins")
            twins = {identity["twin"] for identity in items.values()}
            world_ids = {identity["world"] for identity in items.values()}
            if len(twins) not in (1, 2) or len(world_ids) != 1:
                raise ValueError(f"frozen P1 world {twin_id} has inconsistent twin identities")
            rank_hash = hashlib.sha256(("S531R3|" + twin_id).encode("utf-8")).hexdigest()
            ranked_worlds.append((rank_hash, twin_id))
        ranked_worlds.sort()
        for rank, (rank_hash, twin_id) in enumerate(ranked_worlds[:50], start=1):
            for item_key in sorted(worlds[twin_id]):
                selected.add((generator, "E", item_key))
                manifest.append({
                    "generator": generator,
                    "cell": "E",
                    "item_key": item_key,
                    "twin_id": twin_id,
                    "hash": rank_hash,
                    "rank": rank,
                })

        unsettleable = n_items.get(generator, {})
        if len(unsettleable) != 50:
            raise ValueError(f"frozen P1 {generator} N scope must contain 50 items, got {len(unsettleable)}")
        ranked_items = sorted(
            (
                hashlib.sha256(("S531R3|" + item_key).encode("utf-8")).hexdigest(),
                item_key,
            )
            for item_key in unsettleable
        )
        for rank, (rank_hash, item_key) in enumerate(ranked_items[:25], start=1):
            selected.add((generator, "N", item_key))
            manifest.append({
                "generator": generator,
                "cell": "N",
                "item_key": item_key,
                "twin_id": None,
                "hash": rank_hash,
                "rank": rank,
            })
    return selected, manifest


def selected_r3_tasks(tasks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the full R3 selection as original frozen task rows in input order.

    The selection contains 1,125 P1 tasks (375 selected items total,
    125 items per generator,
    with MADAM, U, and ET for each) and the unchanged 564 P2 R2 tasks, for 1,689
    tasks total. Full-bank count, cell composition, and semantic identity are
    validated before filtering.
    """
    rows = _bank_rows(tasks)
    selected_p1, _ = _selection(rows)
    out = []
    for row in rows:
        population, method, cell = row["population"], row["method"], row["cell"]
        if population == "P1" and method in _METHODS_SET and cell in _P1_CELLS:
            identity = (row["meta"]["generator"], cell, row["item_key"])
            if identity in selected_p1:
                out.append(row)
        elif population == "P2" and (method, cell) in _P2_R2_CELLS:
            out.append(row)

    p1_count = sum(row["population"] == "P1" for row in out)
    p2_count = sum(row["population"] == "P2" for row in out)
    if (p1_count, p2_count, len(out)) != (1125, 564, 1689):
        raise AssertionError(
            f"R3 selected task counts drifted: P1={p1_count}, P2={p2_count}, total={len(out)}"
        )
    return out


def selected_item_manifest(tasks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the deterministic, unique 375-row P1 item-selection manifest.

    Entries are ordered by generator, then E before N, then selection rank
    (with E twins ordered by item_key). ``hash`` is the exact SHA-256 rank key;
    ``rank`` is its one-based position in that generator/cell's full ordering.
    N entries have ``twin_id: None``.
    """
    rows = _bank_rows(tasks)
    _, manifest = _selection(rows)
    if len(manifest) != 375 or len({entry["item_key"] for entry in manifest}) != 375:
        raise AssertionError("R3 P1 item manifest must contain 375 unique items")
    return manifest


def selected_item_manifest_bytes(tasks: Iterable[dict[str, Any]]) -> bytes:
    """Serialize the item manifest as canonical UTF-8 JSONL for hashing/writing."""
    manifest = selected_item_manifest(tasks)
    text = "".join(
        json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for entry in manifest
    )
    return text.encode("utf-8")


def selection_sha256(tasks: Iterable[dict[str, Any]]) -> str:
    """Return SHA-256 of :func:`selected_item_manifest_bytes` (P1 items only)."""
    return hashlib.sha256(selected_item_manifest_bytes(tasks)).hexdigest()

