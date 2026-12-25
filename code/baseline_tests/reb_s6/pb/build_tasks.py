#!/usr/bin/env python3
"""Build the S531 published-baseline task bank (CPU only, no model calls).

The P1 frame is the frozen 750-row two-document R4K v2 item file. P2 is
the frozen 47-article Leg-N task file. P3 is included only if S530 has built
and audited its balanced items. Output is a unified task bank plus an audit
receipt; method-specific prompts are rendered by the runner.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
P1_ITEMS = ROOT / "analysis/reb_s5/r4k/v2/items_2doc.jsonl"
P1_TASKS = ROOT / "analysis/reb_s5/r4k/v2/tasks_anchor.jsonl"
P2_TASKS = ROOT / "analysis/arbn3/tasks_confirm_final/tasks_legN_final.jsonl"
P3_DIR = ROOT / "analysis/reb_s6/kb"
SEED_BASE = 5700
P1_METHODS = ("MADAM", "ASTUTE", "U", "ET")
P2_METHOD_CELLS = (
    ("MADAM", "conflict"), ("MADAM", "agree_1"),
    ("ASTUTE", "conflict"), ("ASTUTE", "agree_1"),
    ("AG", "agree_1"), ("U", "conflict"),
    ("ET", "conflict"), ("ET", "agree_1"),
)
P2_REPS = 2
P3_METHODS = ("MADAM", "ASTUTE", "U", "ET")
FROZEN_SOURCE_PAIRS = {
    "clean_hf1.py": "analysis/arbq/test/clean_hf1.py",
    "clean_hf2.py": "analysis/arbq/test/clean_hf2.py",
    "x3_normalize.py": "analysis/arbq2/x3_normalize.py",
    "arbn_match_frozen.py": "analysis/arbn3/arbn_match_frozen.py",
    "wgrade.py": "analysis/arbn3/deriv_B/wgrade.py",
    "analysis/reb_r2/grade_r2.py": "analysis/reb_r2/grade_r2.py",
    "analysis/arbq/dev_readout/arbq_grade.py": "analysis/arbq/dev_readout/arbq_grade.py",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                    encoding="utf-8")


def messages(system: str, user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _p1_sources(t: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    items = read_jsonl(P1_ITEMS)
    if len(items) != 750:
        raise RuntimeError(f"P1 requires exactly 750 frozen items, got {len(items)}")
    if len({r["item_id"] for r in items}) != 750:
        raise RuntimeError("P1 source contains duplicate item_id values")
    task_rows = read_jsonl(P1_TASKS)
    by_key = {r["key"]: r for r in task_rows}
    if len(by_key) != len(task_rows):
        raise RuntimeError("P1 frozen task source contains duplicate keys")
    if len(task_rows) != 3000:
        raise RuntimeError(f"P1 prompt reference must contain 3000 d2/d3 U/ET-3 rows, got {len(task_rows)}")
    p1_d2_keys = {r["key"] for r in task_rows if "_d2_" in r["key"]}
    if len(p1_d2_keys) != 1500:
        raise RuntimeError(f"P1 prompt reference must contain 1500 d2 U/ET-3 rows, got {len(p1_d2_keys)}")
    prompt_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for item in items:
        item_source_key = item.get("meta", {}).get("s521_source_key")
        if not item_source_key or not item_source_key.endswith("_U"):
            raise RuntimeError(f"missing frozen U source key for {item.get('item_id')}")
        source_key = "s521_d2_" + item_source_key
        u = by_key.get(source_key)
        if not u:
            raise RuntimeError(f"missing frozen U task row for {source_key}")
        et_matches = [r for r in task_rows
                      if "_d2_" in r["key"]
                      and r.get("doc") == u.get("doc")
                      and r.get("user") == u.get("user")
                      and r.get("meta", {}).get("generator") == item.get("generator")
                      and r.get("meta", {}).get("stratum") == item.get("stratum")
                      and r.get("meta", {}).get("arm") == "ET-3"]
        if len(et_matches) != 1:
            raise RuntimeError(f"expected one frozen ET-3 row matching {source_key}, got {len(et_matches)}")
        et = et_matches[0]
        selected = {"U": u, "ET-3": et}
        # The item body is formatted with the frozen render_test helper.
        if u["user"] != t.build_user(item["documents"], item["question"]):
            raise RuntimeError(f"P1 prompt/source mismatch for {item['item_id']}")
        if et["user"] != u["user"]:
            raise RuntimeError(f"P1 U/ET user prompt mismatch for {item['item_id']}")
        prompt_rows[item["item_id"]] = selected
    return items, prompt_rows


def _parse_p2_user(user: str) -> tuple[list[str], str]:
    """Split frozen Study-3 prompt without editing passage bodies."""
    if not user.startswith("Passage 1.\n"):
        raise RuntimeError("unexpected P2 passage prompt prefix")
    first = user[len("Passage 1.\n"):]
    passages: list[str] = []
    while True:
        marker = re.search(r"\n\nPassage (\d+)\.\n", first)
        if marker is None:
            break
        passages.append(first[:marker.start()])
        expected = len(passages) + 1
        if int(marker.group(1)) != expected:
            raise RuntimeError(f"P2 passage numbering is not sequential: expected {expected}")
        first = first[marker.end():]
    qmark = "\n\nQuestion: "
    if qmark not in first:
        raise RuntimeError("could not find frozen P2 question delimiter")
    passage = first.split(qmark, 1)[0]
    question = first.split(qmark, 1)[1]
    if "\n\nQuestion: " in question:
        raise RuntimeError("unexpected repeated question delimiter in P2 prompt")
    passages.append(passage)
    if len(passages) != 2 or not question:
        raise RuntimeError(f"expected two P2 passages and a question, got {len(passages)}")
    rebuilt = "\n\n".join(f"Passage {i+1}.\n{p}" for i, p in enumerate(passages)) + qmark + question
    if rebuilt != user:
        raise RuntimeError("P2 split/reconstruction changed the frozen prompt")
    return passages, question


def _baseline_messages_for_p2(t: Any, system_base: str, user: str, method: str) -> list[dict[str, str]]:
    if method in ("AG", "U"):
        system = system_base
    elif method == "ET":
        system = system_base + " " + t.ET_SENT
    else:
        return []
    return messages(system, user)


def _p3_audit_receipt() -> tuple[bool, dict[str, Any]]:
    """Accept P3 only after checking its build hashes and required receipts."""
    kb = P3_DIR
    manifest_path = kb / "build_manifest.json"
    source_audit_path = kb / "source_claim_audit.json"
    deterministic_path = kb / "determinism_check.json"
    slot_path = kb / "slot_balance_audit.json"
    d3r_path = kb / "d3r_slot_balance_audit.json"
    audit_receipt_path = kb / "audit_receipt.json"
    build_audit_path = kb / "build_audit.md"
    validation_path = kb / "validation_results.json"
    launch_gate_path = kb / "launch/launch_gate.json"
    cpu_dryrun_path = kb / "harness/cpu_dryrun.json"
    manual_audit_path = kb / "manual_leak_audit.md"
    paths = (manifest_path, source_audit_path, deterministic_path, slot_path, d3r_path,
             audit_receipt_path, build_audit_path, validation_path, launch_gate_path,
             cpu_dryrun_path, manual_audit_path,
             kb / "items_2doc.jsonl", kb / "items_3doc_r.jsonl", kb / "items_3doc_w.jsonl",
             kb / "tasks_anchor.jsonl", kb / "tasks_20b.jsonl", kb / "tasks_120b.jsonl")
    if not all(p.exists() for p in paths):
        return False, {"status": "unavailable_incomplete_artifacts",
                       "missing": [str(p.relative_to(ROOT)) for p in paths if not p.exists()]}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
    deterministic = json.loads(deterministic_path.read_text(encoding="utf-8"))
    slot = json.loads(slot_path.read_text(encoding="utf-8"))
    d3r = json.loads(d3r_path.read_text(encoding="utf-8"))
    audit_receipt = json.loads(audit_receipt_path.read_text(encoding="utf-8"))
    launch_gate = json.loads(launch_gate_path.read_text(encoding="utf-8"))
    cpu_dryrun = json.loads(cpu_dryrun_path.read_text(encoding="utf-8"))
    build_audit_text = build_audit_path.read_text(encoding="utf-8")
    audit_pass = (
        audit_receipt.get("status") == "PASS_WITH_DOCUMENTED_FALLBACKS_AND_VALIDATOR_EXCEPTIONS"
        and audit_receipt.get("manual_leak_audit", {}).get("status") == "PASS"
        and audit_receipt.get("build_audit", {}).get("sha256") == sha256(build_audit_path)
        and audit_receipt.get("validation_results_sha256") == sha256(validation_path)
        and audit_receipt.get("build_manifest_sha256") == sha256(manifest_path)
        and "**Status: BUILD AND CONSTRUCTION AUDITS PASS." in build_audit_text
        and launch_gate.get("status") == "PASS"
        and launch_gate.get("build_status") == "PASS"
        and launch_gate.get("build_raw_status") == audit_receipt.get("status")
        and launch_gate.get("audit_receipt_sha256") == sha256(audit_receipt_path)
        and launch_gate.get("build_audit_sha256") == sha256(build_audit_path)
        and launch_gate.get("cpu_dryrun", {}).get("status") == "PASS"
        and launch_gate.get("cpu_dryrun", {}).get("receipt_sha256") == sha256(cpu_dryrun_path)
        and cpu_dryrun.get("status") == "PASS"
        and audit_receipt.get("manual_leak_audit", {}).get("sha256") == sha256(manual_audit_path)
    )
    file_checks = {}
    for name, expected in manifest.get("files_sha256", {}).items():
        path = kb / name
        if not path.exists():
            file_checks[name] = {"pass": False, "reason": "missing"}
        else:
            actual = sha256(path)
            file_checks[name] = {"pass": actual == expected, "sha256": actual}
    counts_pass = (
        manifest.get("task_counts_per_model") == {"anchor": 6300, "20b": 6300, "120b": 6300}
        and manifest.get("counts", {}).get("unsettleable_items") == 150
        and manifest.get("counts", {}).get("settleable_worlds") == 300
        and d3r.get("n_e_items") == 600
        and d3r.get("n_e_worlds") == 300
        and slot.get("world_count") == 300
    )
    passed = (
        audit_pass
        and
        source_audit.get("status") == "PASS"
        and deterministic.get("status") == "PASS"
        and deterministic.get("r4k_v2_deterministic_rebuild") == "PASS"
        and counts_pass
        and all(entry.get("pass") for entry in file_checks.values())
    )
    return passed, {
        "status": "PASS" if passed else "FAIL",
        "full_audit": str(build_audit_path.relative_to(ROOT)),
        "full_audit_status": audit_receipt.get("status"),
        "full_audit_sha256": sha256(build_audit_path),
        "audit_receipt": str(audit_receipt_path.relative_to(ROOT)),
        "audit_receipt_status": audit_receipt.get("status"),
        "audit_receipt_sha256": sha256(audit_receipt_path),
        "launch_gate_status": launch_gate.get("status"),
        "cpu_dryrun_status": cpu_dryrun.get("status"),
        "audit_pass": audit_pass,
        "manifest": str(manifest_path.relative_to(ROOT)),
        "manifest_sha256": sha256(manifest_path),
        "source_claim_audit_status": source_audit.get("status"),
        "determinism_status": deterministic.get("status"),
        "r4k_v2_deterministic_rebuild": deterministic.get("r4k_v2_deterministic_rebuild"),
        "slot_balance_world_count": slot.get("world_count"),
        "d3r_world_count": d3r.get("n_e_worlds"),
        "d3r_item_count": d3r.get("n_e_items"),
        "counts_pass": counts_pass,
        "files_sha256_verified": file_checks,
    }


def build() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arbq_test = ROOT / "analysis/arbq/test"
    sys.path.insert(0, str(arbq_test))
    import render_test as T  # frozen R4K prompt constructor

    p2_builder = load_module("s531_arbn2_frozen_builder", ROOT / "analysis/arbn2_frozen/build_tasks.py")
    r1_builder = load_module("s531_reb_r1_builder", ROOT / "analysis/reb_r1/build_r1.py")

    p1_items, p1_prompt_rows = _p1_sources(T)
    p1_order = {item["item_id"]: i for i, item in enumerate(p1_items)}
    rows: list[dict[str, Any]] = []
    baseline_expected: dict[str, list[dict[str, str]]] = {}
    leak_checks = {"p1_baseline_matches_frozen": 0, "p2_baseline_reconstructs_source": 0,
                   "baseline_prompt_records": 0, "baseline_prompt_messages": 0,
                   "metadata_append_mismatches": 0}

    for item in p1_items:
        item_id = item["item_id"]
        item_key = item_id
        src_u = p1_prompt_rows[item_id]["U"]
        src_et = p1_prompt_rows[item_id]["ET-3"]
        src_u_key = src_u["key"]
        docs = [T.body_of(d.get("text", "")) for d in item["documents"]]
        candidates = [str(item["candidates"][k]) for k in ("a", "b")]
        base_meta = {
            "world": item["world_id"], "generator": item["generator"],
            "stratum": item["stratum"], "truth": str(item["truth"]),
            "source_item": {"item_id": item_id, "source_key": src_u_key,
                            "source_path": str(P1_ITEMS.relative_to(ROOT))},
            "split": item.get("split"), "twin_id": item.get("twin_id"),
            "twin": item.get("meta", {}).get("twin"),
            "seed_source": item.get("meta", {}).get("seed"),
            "value_doc_idx": item.get("value_doc_idx"),
        }
        for method in P1_METHODS:
            base_messages = []
            if method == "U":
                base_messages = messages(src_u["system"], src_u["user"])
            elif method == "ET":
                base_messages = messages(src_et["system"], src_et["user"])
            if method in ("U", "ET"):
                leak_checks["p1_baseline_matches_frozen"] += 1
            idx = p1_order[item_id]
            task_id = f"P1_{item_id}_{method}_r0"
            rows.append({
                "task_id": task_id,
                "item_key": item_key, "population": "P1", "method": method,
                "cell": item["stratum"], "rep": 0,
                "seed": SEED_BASE + idx,
                "question": item["question"], "documents": docs,
                "baseline_messages": base_messages,
                "candidates": candidates,
                "meta": {**base_meta, "source_meta": item.get("meta", {})},
            })
            if base_messages:
                baseline_expected[task_id] = messages(src_et["system"], src_et["user"]) if method == "ET" else messages(src_u["system"], src_u["user"])

    p2_rows = read_jsonl(P2_TASKS)
    p2_by_cell: dict[tuple[str, str], dict[str, Any]] = {}
    for r in p2_rows:
        m = r.get("meta", {})
        edit = m.get("edit")
        if edit in ("contra", "agree_1") and m.get("arm") == "V0":
            key = (str(r["doc"]), edit)
            if key in p2_by_cell:
                raise RuntimeError(f"duplicate P2 canonical prompt row {key}")
            p2_by_cell[key] = r
    docs_order = sorted({str(r["doc"]) for r in p2_rows}, key=lambda x: int(x))
    if len(docs_order) != 47:
        raise RuntimeError(f"P2 requires 47 frozen articles, got {len(docs_order)}")
    if len(p2_by_cell) != 47 * 2:
        raise RuntimeError(f"P2 expected 47 V0 rows per contra/agree_1, got {len(p2_by_cell)}")

    # Confirm each selected prompt has exactly two passages and the frozen base wording.
    for article_i, doc in enumerate(docs_order):
        for cell in ("contra", "agree_1"):
            src = p2_by_cell[(doc, cell)]
            passages, question = _parse_p2_user(src["user"])
            m = src["meta"]
            if src["system"] != p2_builder.SYS_BASE + " " + p2_builder.arm_sentence("V0", int(m["target_k"])):
                # V0 has no target dependence; this assertion guards the source builder wording.
                if src["system"] != p2_builder.SYS_BASE + " " + p2_builder.ARM_V0:
                    raise RuntimeError(f"P2 frozen prompt mismatch for {src['key']}")
            if len(passages) != 2 or not question:
                raise RuntimeError(f"P2 document split failed for {doc}/{cell}")
            leak_checks["p2_baseline_reconstructs_source"] += 1
            target_k = int(m["target_k"])
            truth = str(m[f"value_p{target_k}"])
            meta_base = {
                "world": doc, "generator": "Wikipedia",
                "stratum": cell, "truth": truth,
                "source_item": {"source_key": src["key"], "doc": src["doc"],
                                "source_path": str(P2_TASKS.relative_to(ROOT)),
                                "source_cell": src["cell"]},
                "source_meta": dict(m),
                "target_k": target_k, "a1": str(m["a1"]), "a2": str(m["a2"]),
                "value_p1": str(m["value_p1"]), "value_p2": str(m["value_p2"]),
                "pageid": m.get("pageid", src["doc"]),
                "order": m.get("order"), "flags": m.get("flags", []),
            }
            out_cell = "conflict" if cell == "contra" else "agree_1"
            candidates = [str(m["a1"]), str(m["a2"])]
            for method, method_cell in P2_METHOD_CELLS:
                if method_cell != out_cell:
                    continue
                baseline = _baseline_messages_for_p2(r1_builder, p2_builder.SYS_BASE, src["user"], method)
                for rep in range(P2_REPS):
                    task_id = f"P2_{doc}_{out_cell}_{method}_r{rep}"
                    rows.append({
                        "task_id": task_id,
                        "item_key": f"P2_{doc}", "population": "P2", "method": method,
                        "cell": out_cell, "rep": rep,
                        "seed": SEED_BASE + rep * len(docs_order) + article_i,
                        "question": question, "documents": passages,
                        "baseline_messages": baseline,
                        "candidates": candidates,
                        "meta": dict(meta_base),
                    })
                    if baseline:
                        baseline_expected[task_id] = baseline

    p3_artifacts = []
    p3_status = "unavailable"
    p3_receipt: dict[str, Any] = {"status": "unavailable", "reason": "S530 artifacts absent"}
    if P3_DIR.exists():
        p3_artifacts = sorted(str(p.relative_to(ROOT)) for p in P3_DIR.rglob("*") if p.is_file())
    if p3_artifacts:
        p3_passed, p3_receipt = _p3_audit_receipt()
        if p3_passed:
            p3_status = "available_audit_pass_included"
            kb_items = {}
            p3_source_paths: dict[str, str] = {}
            for cond, filename in (("d3r", "items_3doc_r.jsonl"), ("d3w", "items_3doc_w.jsonl")):
                for item in read_jsonl(P3_DIR / filename):
                    if cond == "d3r" or item["stratum"] == "E":
                        k = (cond, str(item["generator"]), str(item["world_id"]), str(item["item_id"]))
                        kb_items[k] = item
                        p3_source_paths[cond] = filename
            # S530's d3 is the unsettleable N frame, copied from its d3w item set.
            for item in read_jsonl(P3_DIR / "items_3doc_w.jsonl"):
                if item["stratum"] == "N":
                    k = ("d3", str(item["generator"]), str(item["world_id"]), str(item["item_id"]))
                    kb_items[k] = item
                    p3_source_paths["d3"] = "items_3doc_w.jsonl"
            p3_task_rows = read_jsonl(P3_DIR / "tasks_anchor.jsonl")
            p3_source_rows: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
            for row in p3_task_rows:
                m = row.get("meta", {})
                sm = m.get("s530", {})
                cond, arm = sm.get("condition"), m.get("arm")
                if cond not in {"d3r", "d3w", "d3"} or arm not in {"U", "ET"}:
                    continue
                gen, world, stratum = str(m.get("generator")), str(row.get("doc")), str(m.get("stratum"))
                item_id = sm.get("item_id")
                if item_id is None:
                    # Items are keyed (condition,generator,world,item_id); an N world has one item.
                    candidates_for_item = [k[3] for k in kb_items if k[0] == cond and k[1] == gen and k[2] == world]
                    if len(candidates_for_item) != 1:
                        raise RuntimeError(f"cannot map S530 N row to source item: {cond}/{gen}/{world}")
                    item_id = candidates_for_item[0]
                key = (cond, gen, world, str(item_id))
                if key not in kb_items:
                    raise RuntimeError(f"S530 task row lacks audited source item: {key}")
                p3_source_rows.setdefault(key, {})[arm] = row
            if len(p3_source_rows) != 1350:
                raise RuntimeError(f"expected 1350 P3 d3r/d3w/d3 source items, got {len(p3_source_rows)}")
            p3_idx_by_item = {item_id: i for i, item_id in enumerate(sorted({k[3] for k in p3_source_rows}))}
            for key in sorted(p3_source_rows):
                cond, gen, world, item_id = key
                source_item = kb_items[key]
                source_rows = p3_source_rows[key]
                if set(source_rows) != {"U", "ET"}:
                    raise RuntimeError(f"P3 source rows missing U/ET pair for {key}")
                urow, etrow = source_rows["U"], source_rows["ET"]
                question = source_item["question"]
                rendered = T.build_user(source_item["documents"], question)
                if rendered != urow["user"] or rendered != etrow["user"]:
                    raise RuntimeError(f"P3 source prompt does not reconstruct for {key}")
                candidates = [str(source_item["candidates"][k]) for k in ("a", "b")]
                truth = source_item.get("truth")
                cell = f"{cond}.{source_item['stratum']}"
                p3_meta = {
                    "world": world, "generator": gen, "stratum": source_item["stratum"],
                    "truth": str(truth) if truth is not None else None,
                    "source_item": {"item_id": item_id, "source_key": source_item.get("meta", {}).get("s521_source_key"),
                                    "source_task_key": urow["key"],
                                    "source_path": str((P3_DIR / p3_source_paths[cond]).relative_to(ROOT))},
                    "source_meta": source_item.get("meta", {}),
                    "condition": cond, "variant": cond, "twin_id": source_item.get("twin_id"),
                    "twin": source_item.get("meta", {}).get("twin"),
                    "d3r_repeated_class": urow.get("meta", {}).get("s530", {}).get("repeated_class"),
                    "d3r_repeated_value": urow.get("meta", {}).get("s530", {}).get("repeated_value"),
                    "s530_audit_receipt": p3_receipt,
                }
                for method in P3_METHODS:
                    base_messages = []
                    if method == "U":
                        base_messages = messages(urow["system"], urow["user"])
                    elif method == "ET":
                        base_messages = messages(etrow["system"], etrow["user"])
                    rows.append({
                        "task_id": f"P3_{cond}_{item_id}_{method}_r0",
                        "item_key": f"P3_{item_id}", "population": "P3", "method": method,
                        "cell": cell, "rep": 0,
                        "seed": SEED_BASE + p3_idx_by_item[item_id],
                        "question": question,
                        "documents": [T.body_of(d.get("text", "")) for d in source_item["documents"]],
                        "baseline_messages": base_messages,
                        "candidates": candidates,
                        "meta": dict(p3_meta),
                    })
                    if base_messages:
                        baseline_expected[f"P3_{cond}_{item_id}_{method}_r0"] = base_messages
            p3_receipt["included_items"] = len(p3_source_rows)
            p3_receipt["included_tasks"] = 4 * len(p3_source_rows)
        else:
            p3_status = "present_audit_in_progress_unavailable" if p3_receipt.get("status") == "IN_PROGRESS" else "present_audit_failed_unavailable"

    source_hashes = {
        str(P1_ITEMS.relative_to(ROOT)): sha256(P1_ITEMS),
        str(P1_TASKS.relative_to(ROOT)): sha256(P1_TASKS),
        str(P2_TASKS.relative_to(ROOT)): sha256(P2_TASKS),
        "analysis/arbq/test/render_test.py": sha256(ROOT / "analysis/arbq/test/render_test.py"),
        "analysis/arbn2_frozen/build_tasks.py": sha256(ROOT / "analysis/arbn2_frozen/build_tasks.py"),
        "analysis/reb_r1/build_r1.py": sha256(ROOT / "analysis/reb_r1/build_r1.py"),
    }
    frozen_provenance = {}
    frozen_root = OUT / "frozen"
    for vendored_rel, source_rel in FROZEN_SOURCE_PAIRS.items():
        vendored_path = frozen_root / vendored_rel
        source_path = ROOT / source_rel
        if not vendored_path.exists() or not source_path.exists():
            raise RuntimeError(f"missing frozen grader source/vendor: {source_rel} -> {vendored_rel}")
        source_sha = sha256(source_path)
        vendored_sha = sha256(vendored_path)
        if source_sha != vendored_sha:
            raise RuntimeError(f"vendored frozen grader differs from source: {source_rel}")
        frozen_provenance[vendored_rel] = {
            "source_path": source_rel, "source_sha256": source_sha,
            "vendored_path": str(vendored_path.relative_to(ROOT)),
            "vendored_sha256": vendored_sha,
        }
        source_hashes[source_rel] = source_sha
    if p3_status == "available_audit_pass_included":
        for p in (P3_DIR / "build_manifest.json", P3_DIR / "source_claim_audit.json",
                  P3_DIR / "determinism_check.json", P3_DIR / "slot_balance_audit.json",
                  P3_DIR / "d3r_slot_balance_audit.json", P3_DIR / "tasks_anchor.jsonl",
                  P3_DIR / "items_2doc.jsonl", P3_DIR / "items_3doc_r.jsonl",
                  P3_DIR / "items_3doc_w.jsonl", P3_DIR / "audit_receipt.json",
                  P3_DIR / "build_audit.md", P3_DIR / "validation_results.json",
                  P3_DIR / "launch/launch_gate.json", P3_DIR / "harness/cpu_dryrun.json",
                  P3_DIR / "manual_leak_audit.md"):
            source_hashes[str(p.relative_to(ROOT))] = sha256(p)
    # Baseline messages must be exactly the selected frozen source prompt (or
    # its explicitly predeclared AG, U, and ET system composition); any appended
    # truth, target, item metadata, or extra context fails this equality gate.
    for row in rows:
        actual = row.get("baseline_messages", [])
        if not actual:
            continue
        expected = baseline_expected.get(row["task_id"])
        if expected is None or actual != expected:
            leak_checks["metadata_append_mismatches"] += 1
            raise RuntimeError(f"baseline prompt differs from its source for {row['task_id']}")
        if len(actual) != 2 or any(set(m) != {"role", "content"} for m in actual):
            leak_checks["metadata_append_mismatches"] += 1
            raise RuntimeError(f"baseline prompt has nonstandard/metadata message fields for {row['task_id']}")
        leak_checks["baseline_prompt_records"] += 1
        leak_checks["baseline_prompt_messages"] += len(actual)
    leak_checks["metadata_fields_in_rendered_prompt"] = leak_checks["metadata_append_mismatches"]

    task_ids = [r["task_id"] for r in rows]
    if len(task_ids) != len(set(task_ids)):
        duplicates = [k for k, n in collections.Counter(task_ids).items() if n > 1]
        raise RuntimeError(f"duplicate task_id values: {duplicates[:10]}")

    counts = collections.Counter((r["population"], r["method"], r["cell"]) for r in rows)
    p1_item_rows = [r for r in rows if r["population"] == "P1"]
    p1_items_map = {r["item_key"]: r for r in p1_item_rows}
    p1_worlds = collections.defaultdict(set)
    p1_twins = collections.Counter()
    p1_strata = collections.Counter()
    p1_generators = collections.Counter()
    for r in p1_items_map.values():
        m = r["meta"]
        p1_worlds[m["generator"], m["stratum"]].add(m["world"])
        p1_twins[str(m.get("twin"))] += 1
        p1_strata[m["stratum"]] += 1
        p1_generators[m["generator"]] += 1
    p3_unique: dict[str, dict[str, dict[str, set[str]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(set)))
    for r in rows:
        if r["population"] == "P3":
            m = r["meta"]
            p3_unique[r["cell"]][str(m["generator"])][str(m["world"])].add(r["item_key"])
    p3_cell_items = collections.Counter(
        (r["cell"], r["item_key"]) for r in rows if r["population"] == "P3")
    p3_item_counts = {
        cell: sum(1 for c, _ in p3_cell_items if c == cell)
        for cell in sorted({c for c, _ in p3_cell_items})
    }
    p3_world_counts = {
        cell: {gen: len(worlds) for gen, worlds in sorted(gens.items())}
        for cell, gens in sorted(p3_unique.items())
    }
    audit = {
        "status": "PASS",
        "seed_base": SEED_BASE,
        "counts": {"tasks": len(rows), "by_population_method_cell": {
            "|".join(k): v for k, v in sorted(counts.items())},
            "p1_unique_items": len(p1_items_map), "p2_articles": len(docs_order),
            "p2_reps": P2_REPS},
        "p1": {"source_path": str(P1_ITEMS.relative_to(ROOT)),
               "source_sha256": source_hashes[str(P1_ITEMS.relative_to(ROOT))],
               "n_items": len(p1_items_map), "worlds_by_generator_stratum": {
                   f"{g}.{s}": len(ws) for (g, s), ws in sorted(p1_worlds.items())},
               "items_by_stratum": dict(sorted(p1_strata.items())),
               "items_by_generator": dict(sorted(p1_generators.items())),
               "twin_labels": dict(sorted(p1_twins.items()))},
        "p2": {"source_path": str(P2_TASKS.relative_to(ROOT)),
               "source_sha256": source_hashes[str(P2_TASKS.relative_to(ROOT))],
               "n_articles": len(docs_order), "cells": ["conflict", "agree_1"],
               "replicates": P2_REPS},
        "p3": {"status": p3_status, "artifacts_seen": p3_artifacts,
               "audit_receipt": p3_receipt,
               "item_counts_by_cell": p3_item_counts,
               "world_counts_by_cell_generator": p3_world_counts,
               "unique_item_count_by_cell": p3_item_counts,
               "methods": list(P3_METHODS), "rep": 0},
        "prompt_audit": {**leak_checks,
                         "p1_frozen_user_match_expected": 750 * 2,
                         "p2_source_prompt_roundtrip_expected": 47 * 2,
                         "metadata_leakage": "All baseline system/user messages are byte-equal to their frozen source prompts or the predeclared no-sentence/ET composition. No metadata fields are appended. Method-specific MADAM/ASTUTE renderings are audited in the runner CPU gate."},
        "source_sha256": source_hashes,
        "vendored_frozen_grader_modules": frozen_provenance,
        "provenance_notes": [
            "P1 file is the frozen R4K v2 750-item frame. Its frozen task keys use the S521 rekey prefix (s521_d2_), while item identities and content are copied unchanged from items_2doc.jsonl.",
            "P2 source is the canonical frozen Leg-N task file; its duplicate raw/study3 copy has the same SHA256.",
            "P2 U/AG use the frozen generic system base without an appended instruction. ET appends the existing R4K ET-3 sentence.",
            "P2 ET on agree_1 is retained as an added within-run control for the planned W4 comparison.",
        ],
    }
    if leak_checks["p1_baseline_matches_frozen"] != 1500:
        raise RuntimeError("P1 baseline prompt audit count failed")
    if leak_checks["p2_baseline_reconstructs_source"] != 94:
        raise RuntimeError("P2 passage split audit count failed")
    if p3_status == "present_audit_in_progress_unavailable":
        audit["status"] = "PASS_P3_UNAVAILABLE_AUDIT_IN_PROGRESS"
    elif p3_status == "present_audit_failed_unavailable":
        audit["status"] = "PASS_P3_UNAVAILABLE_AUDIT_FAILED"
    return rows, audit


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, audit = build()
    if audit["p3"]["status"] == "available_audit_pass_included":
        receipt_relpaths = (
            "audit_receipt.json", "build_audit.md", "validation_results.json",
            "manual_leak_audit.md", "launch/launch_gate.json", "harness/cpu_dryrun.json",
            "build_manifest.json", "source_claim_audit.json", "determinism_check.json",
            "slot_balance_audit.json", "d3r_slot_balance_audit.json",
        )
        snapshot_root = OUT / "source_receipts/kb"
        snapshots = {}
        for rel in receipt_relpaths:
            source = P3_DIR / rel
            target = snapshot_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes()
            target.write_bytes(data)
            source_hash = sha256(source)
            if sha256(target) != source_hash:
                raise RuntimeError(f"S530 receipt snapshot differs from source: {rel}")
            snapshots[rel] = {"source": str(source.relative_to(ROOT)),
                              "snapshot": str(target.relative_to(ROOT)),
                              "sha256": source_hash}
        audit["p3"]["receipt_snapshots"] = snapshots
        audit["p3"]["snapshot_dir"] = str(snapshot_root.relative_to(ROOT))
    out_tasks = OUT / "tasks.jsonl"
    write_jsonl(out_tasks, rows)
    audit["tasks_path"] = str(out_tasks.relative_to(ROOT))
    audit["tasks_sha256"] = sha256(out_tasks)
    (OUT / "build_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "tasks.sha256").write_text(f"{audit['tasks_sha256']}  tasks.jsonl\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "tasks": len(rows),
                      "p1_items": audit["counts"]["p1_unique_items"],
                      "p2_articles": audit["counts"]["p2_articles"],
                      "p3": audit["p3"]["status"], "tasks_sha256": audit["tasks_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
