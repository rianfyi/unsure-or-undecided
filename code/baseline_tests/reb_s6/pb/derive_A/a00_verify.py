"""STEP 0 checks for one S531 bundle (implementation A)."""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autil import HERE, ROOT, dump, load_jsonl, sha_file


def check_bundle(model: str):
    d = HERE / f"rows_{model}"
    out = {"model": model, "dir": str(d)}
    done_p = d / "DONE"
    rows_p = d / "rows.jsonl"
    man_p = d / "stage_manifest.json"
    if not done_p.is_file() or not rows_p.is_file():
        out.update(status="PENDING", reason="DONE or rows.jsonl absent")
        return out
    done = json.loads(done_p.read_text())
    digest = sha_file(rows_p)
    out["done"] = done
    out["rows_sha256"] = digest
    out["done_sha_match"] = (digest == done.get("sha256"))
    rows = load_jsonl(rows_p)
    sums = [r for r in rows if r.get("row_type") == "summary"]
    calls = [r for r in rows if r.get("row_type") == "call"]
    out["n_rows"] = len(rows)
    out["n_summary"] = len(sums)
    out["n_calls"] = len(calls)
    out["count_match"] = (
        len(sums) == done.get("summary_rows") == 1689
        and len(calls) == done.get("call_rows")
        and len(rows) == done.get("rows"))
    tids = [r["task_id"] for r in sums]
    out["task_ids_unique"] = (len(set(tids)) == len(tids))
    man = json.loads(man_p.read_text())
    out["manifest_full_ids_match"] = (
        sorted(tids) == sorted(man.get("full_task_ids", [])))
    out["manifest_sha_match"] = (
        sha_file(man_p) == done.get("stage_manifest_sha256"))
    comp = Counter((r.get("population"), r.get("method"), r.get("cell"))
                   for r in sums)
    out["composition"] = {str(k): v for k, v in sorted(comp.items())}
    # token reconciliation: summary totals equal sum over its calls
    call_by_task: dict = {}
    for r in calls:
        call_by_task.setdefault(r["task_id"], []).append(r)
    bad_tok, bad_c, bad_n = [], [], []
    for r in sums:
        cs = call_by_task.get(r["task_id"], [])
        if r.get("completion_tokens") != sum(c.get("completion_tokens", 0)
                                            for c in cs):
            bad_tok.append(r["task_id"])
        if r.get("reasoning_tokens") != sum(c.get("reasoning_tokens", 0)
                                           for c in cs):
            bad_tok.append(r["task_id"] + "#r")
        if r.get("C") != max(1, sum(c.get("completion_tokens", 0)
                                   for c in cs)):
            bad_c.append(r["task_id"])
        if r.get("calls") != len(cs):
            bad_n.append(r["task_id"])
    out["token_mismatch"] = bad_tok
    out["C_mismatch"] = bad_c
    out["calls_count_mismatch"] = bad_n
    out["ok"] = (out["done_sha_match"] and out["count_match"]
                 and out["task_ids_unique"]
                 and out["manifest_full_ids_match"]
                 and not bad_tok and not bad_c and not bad_n
                 and out["manifest_sha_match"])
    out["status"] = "VERIFIED" if out["ok"] else "MISMATCH"
    return out


if __name__ == "__main__":
    model = sys.argv[1]
    res = check_bundle(model)
    dump(res, HERE / f"integrity_{model}.json")
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("done",)}, indent=1)[:3000])
    print("STATUS", res["status"])
