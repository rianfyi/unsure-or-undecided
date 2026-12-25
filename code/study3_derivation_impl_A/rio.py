"""Inputs: REGISTRY/RUNS readers, task index, row ingest, S0 (spec 1,12)."""
import hashlib
import json
import os
def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()
def load_json(p):
    with open(p) as f:
        return json.load(f)
TDIRS = ("analysis/arbn3/tasks_confirm_final", "analysis/arbq/test")
def resolve_task(root, fn):
    b = os.path.basename(fn)
    for d in TDIRS:
        p = os.path.join(root, d, b)
        if os.path.exists(p):
            return p
    return os.path.join(root, TDIRS[0], b)
def task_index(files):
    idx = {}
    order = []
    for tf in files:
        with open(tf) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    idx[r["key"]] = r
                    order.append(r["key"])
    return idx, sorted(order)
def ingest(tag_files, R, substr, max_tokens, gpt):
    rows = 0
    unique = {}
    dups = inv = torn = 0
    capped = cap_ne = 0
    nofinal = 0
    nosplit = 0
    files = []
    for path, want in tag_files:
        files.append("%s:%s" % (os.path.basename(path), sha16(path)))
        got = sha256(path)
        assert got == want, "RUNS sha256 mismatch " + path
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rows += 1
                try:
                    r = json.loads(line)
                except Exception:
                    torn += 1
                    continue
                try:
                    int(r["completion_tokens"])
                except Exception:
                    inv += 1
                    continue
                k = (r.get("key"), r.get("rep"))
                if k in unique:
                    dups += 1
                    continue
                unique[k] = r
    valid = {}
    for (k, rep), r in unique.items():
        assert isinstance(k, str) and not k.startswith("arbn3pilot_") \
            and not k.startswith("arbq3pilot_"), "pilot key " + str(k)
        assert isinstance(rep, int) and 0 <= rep < R, "rep oor " + str(k)
        assert substr in str(r.get("model", "")), "model substr " + str(k)
        if tag_files and tag_files[0][0] is not None:
            pass
        valid[(k, rep)] = r
    return {"rows": rows, "unique": valid, "dups": dups, "invalid": inv,
            "torn": torn, "files": files, "capped": 0, "cap_ne": 0,
            "nofinal": nofinal, "nosplit": nosplit,
            "max_tokens": max_tokens, "gpt": gpt}
def mark_capped(rec, max_tokens):
    n = ne = 0
    for r in rec["unique"].values():
        try:
            ct = int(r["completion_tokens"])
        except Exception:
            continue
        if r.get("finish_reason") == "length" or ct >= max_tokens:
            n += 1
            if r.get("finish_reason") != "length":
                ne += 1
    rec["capped"] = n
    rec["cap_ne"] = ne
    return rec
def s0_job(task_keys_sorted, base, R):
    n = len(task_keys_sorted)
    pairs = [(task_keys_sorted[i], base + r * n + i)
             for r in range(R) for i in range(n)]
    return {"n_pairs": len(pairs), "pairs": pairs}
def s0_report(jobs):
    seen = {}
    recur = []
    for job, info in jobs.items():
        for k, s in info["pairs"]:
            if (k, s) in seen:
                recur.append("%s|%d|%s" % (k, s, job))
            else:
                seen[(k, s)] = job
    return recur
