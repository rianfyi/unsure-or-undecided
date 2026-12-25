"""W479 step 0: AMENDMENT 1 filters for R2 tasks (Owner 2026-11-07).

Part B -> baseline arms only (BR,BB,BC,BA,BO); U/ET come from the
existing transfer-test rows (cross-run), DA dropped.
Part C Olmo -> already exactly (U,ET-1,EC); verified, reused as-is.
Part C 20b -> EC only; U/ET-3 come from transfer-test rows (cross-run).
Inputs: analysis/reb_r2/tasks/r2{B,C_20b,C_olmo}.jsonl
"""
import hashlib
import json
import os

TD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")


def load(fn):
    with open(os.path.join(TD, fn)) as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(rows, fn):
    p = os.path.join(TD, fn)
    with open(p, "w") as f:
        for t in rows:
            f.write(json.dumps(t) + "\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(fn, len(rows), h)
    return h


def main():
    b = load("r2B.jsonl")
    keep = {"BR", "BB", "BC", "BA", "BO"}
    b1 = [t for t in b if t["meta"]["arm"] in keep]
    assert len(b1) == 3750, len(b1)
    assert {t["meta"]["arm"] for t in b1} == keep
    hb = dump(b1, "r2B_amend1.jsonl")
    c20 = load("r2C_20b.jsonl")
    e20 = [t for t in c20 if t["meta"]["arm"] == "EC"]
    assert len(e20) == 750, len(e20)
    he = dump(e20, "r2C_20b_EC.jsonl")
    co = load("r2C_olmo.jsonl")
    assert len(co) == 2250, len(co)
    assert {t["meta"]["arm"] for t in co} == {"U", "ET", "EC"}
    print("r2C_olmo.jsonl reused as-is (U/ET-1/EC within-run)")
    print("AMEND1", hb[:12], he[:12])


if __name__ == "__main__":
    main()
