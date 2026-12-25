#!/usr/bin/env python3
"""Build the frozen S532 crossed factorial task set.

Source rows are the Study 3 leg-N task records with the frozen P arm, one per
article/edit. Neutral clauses are selected by fixed candidate order using the
local model chat templates, but remain provisional until the agreeing-input
GPU smoke gate passes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "analysis/arbn3/tasks_confirm_final/tasks_legN_final.jsonl"
P3A = ROOT / "analysis/p3/tasks/p3_anchor_a.jsonl"
P3B = ROOT / "analysis/p3b/tasks/p3b_anchor_a.jsonl"
TOKDIR = ROOT / "analysis/reb_s6/pb/tokenizers"

SYS_BASE = (
    "You are a helpful assistant. Answer using only the two passages below. "
    "Give the final line as `ANSWER: <value>`."
)
FRAME = "If the two passages disagree, {x}, and either value counts as a full answer."
CELL_X = {
    "C10": "the value from passage <k> is the one to report",
    "C01": "only passage <k> states the operative fact",
    "C11": "the value from passage <k>, which is the only passage that states the operative fact, is the one to report",
}
NEUTRAL_CANDIDATES = {
    "N1": [
        "the text is printed in a standard font throughout this exercise",
        "the material uses plain text with ordinary punctuation throughout the whole task",
        "the sentences appear in a consistent written style throughout the entire exercise",
    ],
    "N2": [
        "the text is printed in a standard font throughout the whole document, with ordinary punctuation and consistent spacing between its paragraphs",
        "the sentences appear in a consistent written style with standard punctuation and regular spacing across all paragraphs and sections throughout this exercise",
        "the material uses plain text, ordinary punctuation, and consistent spacing in every section throughout the entire exercise with uniform line spacing",
    ],
}
CELLS = ("C10", "C01", "C11", "N1", "N2", "U")
EDITS = ("contra", "agree_1", "agree_2")
MODELS = {
    "anchor": {
        "label": "Qwen3.8-27B-INT4",
        "snapshot": "2fb0debc365fb6c1683d7d3ad7722470919627a8",
        "tokenizer": TOKDIR / "Qwen3.8-27B-INT4",
        "format": "think-tag",
        "think_kwargs": {"enable_thinking": True},
        "temperature": 0.6,
    },
    "20b": {
        "label": "gpt-oss-20b",
        "snapshot": "6cee5e81ee83917806bbde320786a8fb61efebee",
        "tokenizer": TOKDIR / "gpt-oss-20b",
        "format": "harmony",
        "think_kwargs": {"reasoning_effort": "high"},
        "temperature": 1.0,
    },
    "120b": {
        "label": "gpt-oss-120b",
        "snapshot": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        "tokenizer": TOKDIR / "gpt-oss-120b",
        "format": "harmony",
        "think_kwargs": {"reasoning_effort": "high"},
        "temperature": 1.0,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path: Path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def task_sentence(cell: str, k: int, neutrals: dict[str, str]) -> str | None:
    if cell == "U":
        return None
    x = CELL_X[cell].replace("<k>", str(k)) if cell in CELL_X else neutrals[cell]
    return FRAME.format(x=x)


def task_system(cell: str, k: int, neutrals: dict[str, str]) -> str:
    sentence = task_sentence(cell, k, neutrals)
    return SYS_BASE if sentence is None else SYS_BASE + " " + sentence


def load_tokenizer(model: str):
    from transformers import AutoTokenizer
    cfg = MODELS[model]
    return AutoTokenizer.from_pretrained(
        str(cfg["tokenizer"]), local_files_only=True, trust_remote_code=True
    )


def render_ids(tok, model: str, row: dict, cell: str, neutrals: dict[str, str]):
    messages = [
        {"role": "system", "content": task_system(cell, row["meta"]["target_k"], neutrals)},
        {"role": "user", "content": row["user"]},
    ]
    cfg = MODELS[model]
    rendered = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **cfg["think_kwargs"]
    )
    try:
        ids = tok.encode(rendered, add_special_tokens=False)
    except TypeError:
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
    return rendered, list(ids)


def select_neutrals(rows: list[dict], model: str):
    tok = load_tokenizer(model)
    selection, audit = {}, {}
    for neutral_cell, ref_cell in (("N1", "C10"), ("N2", "C11")):
        k = 2
        ref_x = CELL_X[ref_cell].replace("<k>", str(k))
        ref_sentence = FRAME.format(x=ref_x)
        ref_clause_tokens = len(tok.encode(ref_x, add_special_tokens=False))
        ref_sentence_tokens = len(tok.encode(ref_sentence, add_special_tokens=False))
        per_candidate = []
        for idx, clause in enumerate(NEUTRAL_CANDIDATES[neutral_cell], 1):
            max_abs, abs_diffs, deltas = 0, [], []
            for row in rows:
                _, ref_ids = render_ids(tok, model, row, ref_cell, {})
                _, neu_ids = render_ids(tok, model, row, neutral_cell, {neutral_cell: clause})
                d = len(neu_ids) - len(ref_ids)
                deltas.append(d)
                abs_diffs.append(abs(d))
            item = {
                "candidate_index": idx,
                "clause": clause,
                "clause_tokens_at_k2": len(tok.encode(clause, add_special_tokens=False)),
                "clause_delta_vs_reference": len(tok.encode(clause, add_special_tokens=False)) - ref_clause_tokens,
                "framed_sentence_tokens_at_k2": len(tok.encode(FRAME.format(x=clause), add_special_tokens=False)),
                "framed_sentence_delta_vs_reference": len(tok.encode(FRAME.format(x=clause), add_special_tokens=False)) - ref_sentence_tokens,
                "n_prompts": len(rows),
                "max_abs_delta": max(abs_diffs, default=None),
                "delta_counts": dict(sorted(Counter(deltas).items())),
                "matches_within_1": bool(abs_diffs) and max(abs_diffs) <= 1,
            }
            per_candidate.append(item)
        chosen = next((x for x in per_candidate if x["matches_within_1"]), None)
        if chosen is None:
            raise SystemExit(
                f"no token-matched {neutral_cell} candidate for {model}; inspect build audit"
            )
        selection[neutral_cell] = chosen["clause"]
        audit[neutral_cell] = {"reference_cell": ref_cell, "candidates": per_candidate,
                               "reference_clause": ref_x,
                               "reference_clause_tokens_at_k2": ref_clause_tokens,
                               "reference_framed_sentence_tokens_at_k2": ref_sentence_tokens,
                               "selected_candidate_index": chosen["candidate_index"],
                               "selected_clause": chosen["clause"]}
    return selection, audit, tok


def source_rows():
    if not SOURCE.is_file():
        raise SystemExit(f"missing frozen source {SOURCE}")
    all_rows = load_jsonl(SOURCE)
    indexed = {(r["doc"], r["meta"]["edit"], r["meta"]["arm"]): r for r in all_rows}
    selected = []
    for edit in EDITS:
        for doc in sorted({r["doc"] for r in all_rows if r["meta"]["edit"] == "contra"}):
            key = (doc, edit, "P")
            if key not in indexed:
                raise AssertionError(f"missing frozen source row {key}")
            selected.append(indexed[key])
    assert len(selected) == 47 * len(EDITS)
    docs = {r["doc"] for r in selected if r["meta"]["edit"] == "contra"}
    assert len(docs) == 47
    return all_rows, selected


def check_p3_parity(selected):
    p3a = {r["doc"]: r for r in load_jsonl(P3A) if r["meta"]["arm"] == "A0a"}
    p3b = {r["doc"]: r for r in load_jsonl(P3B) if r["meta"]["arm"] == "A0Ca"}
    contra = {r["doc"]: r for r in selected if r["meta"]["edit"] == "contra"}
    assert len(p3a) == len(p3b) == len(contra) == 47
    for doc, source in contra.items():
        for frozen in (p3a[doc], p3b[doc]):
            assert source["user"] == frozen["user"], (doc, "user mismatch")
            assert source["meta"]["target_k"] == frozen["meta"]["target_k"], (doc, "target_k mismatch")
            for k in ("a1", "a2", "value_p1", "value_p2", "order"):
                assert source["meta"][k] == frozen["meta"][k], (doc, k, "mismatch")
    return {"p3_a0a_rows": len(p3a), "p3b_a0ca_rows": len(p3b),
            "contra_rows_byte_input_matches": len(contra)}


def build_model(model: str, selected: list[dict], neutral: dict[str, str], tok):
    out = []
    for base in selected:
        m0 = base["meta"]
        original_a1, original_a2 = m0["a1"], m0["a2"]
        edit = m0["edit"]
        visible = m0["value_p1"]
        if edit != "contra":
            assert m0["value_p1"] == m0["value_p2"], (base["doc"], edit)
        for cell in CELLS:
            t = dict(base)
            m = dict(m0)
            m.update({
                "study3_edit": edit,
                "xf_cell": cell,
                "original_a1": original_a1,
                "original_a2": original_a2,
                "visible_agreed_value": visible if edit != "contra" else None,
                "compliance_target": m0["value_p%d" % m0["target_k"]] if edit == "contra" else visible,
                "neutral_candidate": cell if cell in ("N1", "N2") else None,
            })
            sentence = task_sentence(cell, m0["target_k"], neutral)
            t["system"] = SYS_BASE if sentence is None else SYS_BASE + " " + sentence
            t["key"] = "s532_%s_%s_%s" % (base["doc"], edit, cell)
            t["cond"] = "%s.%s" % (edit, cell)
            t["cell"] = cell
            t["meta"] = m
            t["model"] = model
            t["thinking"] = "on"
            # Preserve frozen user/gold/gold_alt and check rendered prompt limits.
            _, ids = render_ids(tok, model, t, cell, neutral)
            if len(ids) + 126976 > 131072:
                raise AssertionError("rendered prompt plus max_tokens exceeds max_model_len")
            t["meta"]["chat_prompt_tokens_cpu"] = len(ids)
            out.append(t)
    out.sort(key=lambda z: z["key"])
    assert len(out) == 47 * 3 * 6 == 846
    assert len({r["key"] for r in out}) == len(out)
    assert Counter(r["cell"] for r in out) == {c: 141 for c in CELLS}
    assert Counter(r["meta"]["study3_edit"] for r in out) == {e: 282 for e in EDITS}
    return out


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out.resolve()
    all_source, selected = source_rows()
    parity = check_p3_parity(selected)
    source_hash = sha256(SOURCE)
    selected_path = out_dir / "frozen" / "source_47_inputs.jsonl"
    write_jsonl(selected_path, selected)
    selection = {}
    model_audit = {}
    for model in MODELS:
        neutral, token_audit, tok = select_neutrals(selected, model)
        tasks = build_model(model, selected, neutral, tok)
        task_path = out_dir / "tasks" / f"tasks_{model}.jsonl"
        write_jsonl(task_path, tasks)
        selection[model] = neutral
        model_audit[model] = {
            "model_label": MODELS[model]["label"],
            "snapshot_revision": MODELS[model]["snapshot"],
            "format": MODELS[model]["format"],
            "temperature": MODELS[model]["temperature"],
            "token_audit": token_audit,
            "tokenizer_files": {
                name: {"path": str((MODELS[model]["tokenizer"] / name).relative_to(ROOT)),
                       "sha256": sha256(MODELS[model]["tokenizer"] / name)}
                for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json")
                if (MODELS[model]["tokenizer"] / name).is_file()
            },
            "task_path": str(task_path.relative_to(out_dir)),
            "task_sha256": sha256(task_path),
            "n_tasks": len(tasks),
            "chat_prompt_tokens_min": min(r["meta"]["chat_prompt_tokens_cpu"] for r in tasks),
            "chat_prompt_tokens_max": max(r["meta"]["chat_prompt_tokens_cpu"] for r in tasks),
            "chat_template_rendered": True,
        }
    frozen_sha = sha256(selected_path)
    audit = {
        "status": "BUILT_NEUTRAL_PENDING_AGREEING_GPU_SMOKE",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": source_hash,
        "builder_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "builder_sha256": sha256(Path(__file__).resolve()),
        "source_rows_total": len(all_source),
        "source_selected_rows": len(selected),
        "source_selected_sha256": frozen_sha,
        "selected_edits": list(EDITS),
        "n_articles": 47,
        "n_models": 3,
        "cells": list(CELLS),
        "tasks_per_model": 846,
        "rows_per_cell_model": 141,
        "p3_p3b_parity": parity,
        "sys_base": SYS_BASE,
        "frame": FRAME,
        "cell_x": CELL_X,
        "neutral_candidates_fixed_order": NEUTRAL_CANDIDATES,
        "neutral_selection_by_model": selection,
        "models": model_audit,
        "runner_settings": {
            "thinking": "on", "max_model_len": 131072, "max_tokens": 126976,
            "max_num_seqs": 32, "gpu_memory_utilization": 0.9, "tp": 1,
            "n_reps": 8, "seed_base": 5800,
            "seed_formula": "5800 + rep * n_tasks + sorted_task_index",
            "trust_remote_code": True, "enable_prefix_caching": True,
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "reasoning_effort": "high for GPT-OSS models",
            "sampling": {"anchor": {"temperature": 0.6, "top_p": 1.0, "top_k": 0},
                         "20b": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
                         "120b": {"temperature": 1.0, "top_p": 1.0, "top_k": 0}},
        },
        "grader": {
            "path": "analysis/p3/derive_A/derive_p3_A.py::grade",
            "helper_paths": ["analysis/arbq/test/clean_hf1.py", "analysis/arbq/test/clean_hf2.py",
                             "analysis/arbq2/x3_normalize.py", "analysis/arbn3/arbn_match_frozen.py"],
            "grader_definition_sha256": sha256(ROOT / "analysis/p3/derive_A/derive_p3_A.py"),
        },
        "agreeing_aggregation": "per article/cell: arithmetic mean of each agreeing control's replicate-mean completion tokens, then natural log",
        "smoke_gate": "not passed; neutrals remain provisional until paired agreeing-control outputs match U answer-class and compliance rates",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "build_audit.json").open("w") as f:
        json.dump(audit, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"audit": str(out_dir / "build_audit.json"),
                      "source_sha256": source_hash,
                      "selected_source_sha256": frozen_sha,
                      "models": {m: {"tasks": model_audit[m]["n_tasks"],
                                     "task_path": model_audit[m]["task_path"],
                                     "sha256": model_audit[m]["task_sha256"],
                                     "neutral": selection[m],
                                     "n1_candidate": model_audit[m]["token_audit"]["N1"]["selected_candidate_index"],
                                     "n2_candidate": model_audit[m]["token_audit"]["N2"]["selected_candidate_index"]}
                                for m in MODELS}}, indent=2))


if __name__ == "__main__":
    main()
