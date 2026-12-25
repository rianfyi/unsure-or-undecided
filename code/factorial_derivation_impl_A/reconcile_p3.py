#!/usr/bin/env python3
"""W449 leaf reconciler A vs B. Rule: floats 1e-9 abs (or 1e-9 rel if max|x|>1);
ints/bools exact; missing leaf = mismatch. Usage: reconcile_p3.py p3_A.json p3_B.json out.csv"""
import csv
import json
import math
import sys

def flat(x, pre=()):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from flat(x[k], pre + (str(k),))
    else:
        yield (".".join(pre), x)

def is_bool(x):
    return isinstance(x, bool)

def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)

def match(a, b):
    if is_bool(a) or is_bool(b):
        return is_bool(a) and is_bool(b) and a == b
    if a is None or b is None:
        return a is None and b is None
    if is_int(a) and is_int(b):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return fa == fb
        if abs(fa - fb) <= 1e-9:
            return True
        m = max(abs(fa), abs(fb))
        return m > 1.0 and abs(fa - fb) / m <= 1e-9
    return a == b

def main():
    pa, pb, po = sys.argv[1], sys.argv[2], sys.argv[3]
    A = json.load(open(pa))
    B = json.load(open(pb))
    da = dict(flat(A))
    db = dict(flat(B))
    rows = []
    for leaf in sorted(set(da) | set(db)):
        ina, inb = leaf in da, leaf in db
        va, vb = da.get(leaf), db.get(leaf)
        ok = ina and inb and match(va, vb)
        rows.append((leaf, json.dumps(va), json.dumps(vb), int(ok)))
    with open(po, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["leaf", "A", "B", "match"])
        w.writerows(rows)
    n = len(rows)
    m = sum(r[3] for r in rows)
    print("leaves=%d matched=%d mismatched=%d" % (n, m, n - m))
    for leaf, va, vb, ok in rows:
        if not ok:
            print("MISMATCH %s A=%s B=%s" % (leaf, va, vb))

if __name__ == "__main__":
    main()
