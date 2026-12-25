"""Implementation B shared paths and row loading for S534 derive."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DERIVE = os.path.dirname(HERE)
PB = os.path.dirname(DERIVE)
REPO = os.path.dirname(os.path.dirname(PB))

FROZEN = os.path.join(PB, "frozen")
TASKS_JSONL = os.path.join(PB, "tasks.jsonl")
COORDINATOR_RECEIPT = os.path.join(PB, "coordinator_receipt.json")

R4K_TASKS = {
    m: os.path.join(REPO, "reb_s5", "r4k", "v2", "tasks_%s.jsonl" % m)
    for m in ("anchor", "20b", "120b")
}
R4K_CLUSTER_ROWS = {
    m: "/path/to/data/msa/reb_s5/r4k/out_%s/rows.jsonl" % m
    for m in ("anchor", "20b", "120b")
}

GENERATORS = ("G1", "G2", "G3")
P1_METHODS = ("MADAM", "U", "ET")

# numpy default_rng(3500); G1, G2, G3 order; same draws for every method.
BOOT_SEED = 3500
BOOT_DRAWS = 10000


def rows_path(model):
    return os.path.join(DERIVE, "rows_%s" % model, "rows.jsonl")


def load_rows(model):
    """Return (summaries, calls): task_id -> summary; task_id -> [calls]."""
    summaries, calls = {}, {}
    with open(rows_path(model), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("row_type") == "summary":
                summaries[r["task_id"]] = r
            else:
                calls.setdefault(r["task_id"], []).append(r)
    return summaries, calls
