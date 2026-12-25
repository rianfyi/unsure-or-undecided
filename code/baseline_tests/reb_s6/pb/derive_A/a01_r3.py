"""Recompute the R3 selection from the frozen bank (implementation A)."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autil import HERE, ROOT, dump, load_jsonl, sha_file

sys.path.insert(0, str(ROOT / "analysis" / "reb_s6" / "pb"))
import r3_selection as R3


def main():
    bank_p = ROOT / "analysis" / "reb_s6" / "pb" / "tasks.jsonl"
    assert sha_file(bank_p) == R3.FROZEN_TASK_SHA256
    tasks = load_jsonl(bank_p)
    sel = R3.selected_r3_tasks(tasks)
    sel_ids = sorted(r["task_id"] for r in sel)
    blob = "\n".join(sel_ids) + "\n"
    out = {
        "bank_sha256": sha_file(bank_p),
        "n_selected": len(sel),
        "task_ids_sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "item_list_sha256": R3.selection_sha256(tasks),
    }
    ref_ids = (ROOT / "analysis" / "reb_s6" / "pb"
               / "r3_selected_task_ids.txt").read_text().split()
    out["matches_task_ids_txt"] = (sel_ids == sorted(ref_ids))
    items = load_jsonl(ROOT / "analysis" / "reb_s6" / "pb"
                       / "r3_selected_items.jsonl")
    man = R3.selected_item_manifest(tasks)
    key = lambda e: (e["generator"], e["cell"], e["item_key"])
    out["manifest_matches_items_file"] = (
        sorted(map(key, man)) == sorted(map(key, items)))
    rows = load_jsonl(HERE / "rows_20b" / "rows.jsonl")
    row_ids = sorted(r["task_id"] for r in rows
                     if r.get("row_type") == "summary")
    out["rows_match_selection"] = (row_ids == sel_ids)
    man_full = json.loads((HERE / "rows_20b"
                           / "stage_manifest.json").read_text())
    out["manifest_match_selection"] = (
        sorted(man_full["full_task_ids"]) == sel_ids)
    out["ok"] = all([out["matches_task_ids_txt"],
                     out["manifest_matches_items_file"],
                     out["rows_match_selection"],
                     out["manifest_match_selection"]])
    dump(out, HERE / "r3_check_20b.json")
    print(json.dumps(out, indent=1))
    assert out["ok"]


if __name__ == "__main__":
    main()
