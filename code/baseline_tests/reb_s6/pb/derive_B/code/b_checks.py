"""STEP 0 checks for implementation B: bundle integrity and R3 selection."""
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as C

P1_CELLS = {("P1", "MADAM", "E", 0): 300, ("P1", "MADAM", "N", 0): 75,
            ("P1", "U", "E", 0): 300, ("P1", "U", "N", 0): 75,
            ("P1", "ET", "E", 0): 300, ("P1", "ET", "N", 0): 75}
P2_CELLS = {("P2", "MADAM", "conflict", 0): 47,
            ("P2", "MADAM", "conflict", 1): 47,
            ("P2", "U", "conflict", 0): 47, ("P2", "U", "conflict", 1): 47,
            ("P2", "ET", "conflict", 0): 47, ("P2", "ET", "conflict", 1): 47,
            ("P2", "MADAM", "agree_1", 0): 47,
            ("P2", "MADAM", "agree_1", 1): 47,
            ("P2", "ET", "agree_1", 0): 47, ("P2", "ET", "agree_1", 1): 47,
            ("P2", "AG", "agree_1", 0): 47, ("P2", "AG", "agree_1", 1): 47}

P2_R2_METHOD_CELLS = {("MADAM", "conflict"), ("MADAM", "agree_1"),
                      ("U", "conflict"), ("ET", "conflict"),
                      ("ET", "agree_1"), ("AG", "agree_1")}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def r3_expected_task_ids():
    """Recompute the R3 kept set from the frozen task bank (independent)."""
    e_worlds = collections.defaultdict(set)  # (gen, twin_id) -> {item_key}
    n_items = collections.defaultdict(set)  # gen -> {item_key}
    p1_index = {}  # (gen, cell, item_key, method) -> task_id
    p2_ids = set()
    n_bank = 0
    with open(C.TASKS_JSONL, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_bank += 1
            r = json.loads(line)
            pop, method, cell = r["population"], r["method"], r["cell"]
            if pop == "P1" and method in C.P1_METHODS and cell in ("E", "N"):
                gen = r["meta"]["generator"]
                p1_index[(gen, cell, r["item_key"], method)] = r["task_id"]
                if cell == "E":
                    e_worlds[(gen, r["meta"]["twin_id"])].add(r["item_key"])
                else:
                    n_items[gen].add(r["item_key"])
            elif pop == "P2" and (method, cell) in P2_R2_METHOD_CELLS:
                p2_ids.add(r["task_id"])
    kept = set()  # (gen, cell, item_key)
    manifest = []
    for gen in C.GENERATORS:
        worlds = sorted({t for (g, t) in e_worlds if g == gen})
        ranked = sorted(worlds,
                        key=lambda t: hashlib.sha256(
                            ("S531R3|" + t).encode()).hexdigest())
        kept_w = ranked[:50]
        for t in kept_w:
            for item in sorted(e_worlds[(gen, t)]):
                kept.add((gen, "E", item))
                manifest.append({"generator": gen, "cell": "E",
                                 "item_key": item, "twin_id": t})
        nlist = sorted(n_items[gen])
        ranked_n = sorted(
            nlist, key=lambda k: hashlib.sha256(
                ("S531R3|" + k).encode()).hexdigest())[:25]
        for item in ranked_n:
            kept.add((gen, "N", item))
            manifest.append({"generator": gen, "cell": "N",
                             "item_key": item, "twin_id": None})
    expected_p1 = {p1_index[(g, c, i, m)] for (g, c, i) in kept
                   for m in C.P1_METHODS}
    return {"n_bank": n_bank, "kept": kept, "manifest": manifest,
            "p2_ids": p2_ids, "expected_p1": expected_p1,
            "n_e_worlds": {g: len({t for (gg, t) in e_worlds if gg == g})
                           for g in C.GENERATORS},
            "n_n_items": {g: len(n_items[g]) for g in C.GENERATORS}}


def check_model(model):
    """Run all STEP 0 checks for one model; return an ordered dict."""
    out = {"model": model}
    base = os.path.join(C.DERIVE, "rows_%s" % model)
    done = json.load(open(os.path.join(base, "DONE"), encoding="utf-8"))
    out["done"] = done
    rows_p = os.path.join(base, "rows.jsonl")
    out["rows_sha256"] = sha256_file(rows_p)
    out["sha_match"] = out["rows_sha256"] == done["sha256"]
    summaries, calls = C.load_rows(model)
    out["n_summary"] = len(summaries)
    out["n_call"] = sum(len(v) for v in calls.values())
    out["done_counts_match"] = (
        out["n_summary"] == done.get("summary_rows")
        and out["n_call"] == done.get("call_rows")
        and out["n_summary"] + out["n_call"] == done.get("rows"))
    comp = collections.Counter(
        (s["population"], s["method"], s["cell"], s["rep"])
        for s in summaries.values())
    out["composition"] = {str(k): v for k, v in sorted(comp.items())}
    out["composition_match"] = (
        comp == collections.Counter(P1_CELLS) + collections.Counter(P2_CELLS))
    # Uniqueness and linkage.
    dup_call_keys = sum(
        1 for v in calls.values()
        for _ in [len({c["call_id"] for c in v})] if _ != len(v))
    out["dup_call_ids"] = dup_call_keys
    out["call_tasks_missing_summary"] = sorted(
        set(calls) - set(summaries))
    out["summary_missing_calls"] = sorted(
        t for t in summaries if t not in calls)
    bad_final = [t for t, s in summaries.items()
                 if s["final_call_id"] not in
                 {c["call_id"] for c in calls.get(t, [])}]
    out["bad_final_call_id"] = bad_final
    # Linkage and token reconciliation.
    link = {"va": 0, "text": 0, "tok": 0, "c": 0}
    for tid, s in summaries.items():
        fc = {c["call_id"]: c for c in calls.get(tid, [])}
        if s["final_call_id"] not in fc:
            continue
        f = fc[s["final_call_id"]]
        if f["visible_answer"] != s["visible_answer"]:
            link["va"] += 1
        if f["text"] != s["final_text"]:
            link["text"] += 1
        tc = sum(c.get("completion_tokens", 0) for c in calls[tid])
        ti = sum(c.get("input_tokens", 0) for c in calls[tid])
        tr = sum(c.get("reasoning_tokens", 0) for c in calls[tid])
        if (tc, ti, tr) != (s["completion_tokens"], s["input_tokens"],
                            s["reasoning_tokens"]):
            link["tok"] += 1
        if max(1, tc) != s["C"]:
            link["c"] += 1
    out["link_mismatch"] = link
    return out, summaries


def check_task_set(model, summaries):
    """Compare summary task_ids to manifest and to the R3 recomputation."""
    out = {}
    base = os.path.join(C.DERIVE, "rows_%s" % model)
    manifest = json.load(open(os.path.join(base, "stage_manifest.json"),
                              encoding="utf-8"))
    out["manifest_keys"] = sorted(manifest.keys())
    out["manifest_task_ids"] = len(manifest.get("full_task_ids", []))
    s_ids = set(summaries)
    m_ids = set(manifest.get("full_task_ids", []))
    out["manifest_extra"] = sorted(m_ids - s_ids)[:10]
    out["manifest_missing"] = sorted(s_ids - m_ids)[:10]
    out["manifest_equal"] = (s_ids == m_ids)
    r3 = r3_expected_task_ids()
    out["bank_rows"] = r3["n_bank"]
    out["kept_items"] = len(r3["kept"])
    out["kept_p2_tasks"] = len(r3["p2_ids"])
    expected = r3["expected_p1"] | r3["p2_ids"]
    out["r3_extra"] = sorted(set(expected) - s_ids)[:10]
    out["r3_missing"] = sorted(s_ids - set(expected))[:10]
    out["r3_equal"] = (s_ids == expected)
    out["n_e_worlds_bank"] = r3["n_e_worlds"]
    out["n_n_items_bank"] = r3["n_n_items"]
    lines = sorted(json.dumps(e, sort_keys=True, separators=(",", ":"))
                   + "\n" for e in r3["manifest"])
    out["selection_sha256"] = hashlib.sha256(
        "".join(lines).encode()).hexdigest()
    return out, manifest


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "20b"
    out, summaries = check_model(model)
    tset, manifest = check_task_set(model, summaries)
    out["task_set"] = tset
    hard = manifest.get("hardware") or manifest.get("parts") or {}
    out["hardware_keys"] = str(manifest.keys())
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

