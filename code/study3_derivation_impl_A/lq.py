"""Leg Q: copy + frozen runs + ET-core + H6 + COMMIT (spec 5)."""
import json
import math
import os
import subprocess
import sys
import numpy as np
from u import M25, boot
def copy_legq(rows, outdir):
    assert "t0" not in os.path.abspath(outdir).lower()
    os.makedirs(outdir, exist_ok=True)
    from tx import load_helpers
    H = load_helpers()
    paths = []
    for g in ("G1", "G2", "G3"):
        fn = "think_G%d.jsonl" % int(g[1])
        rr = [r for r in rows if (r.get("meta", {}) or {}).get("generator") == g
              and (r.get("meta", {}) or {}).get("arm") in
              ("U", "ET-1", "ET-2", "LC", "DA-1", "DA-2", "P-1", "P-2")]
        rr = sorted(rr, key=lambda r: json.dumps(r, sort_keys=True))
        with open(os.path.join(outdir, fn), "w") as f:
            for r in rr:
                r2 = dict(r)
                t = H[3].clean_hf2_text(H[2].clean_text(r2.get("text") or ""))
                r2["text"] = H[1].x3_normalize(t)
                for k in ("key", "cell", "doc", "meta", "text", "thinking",
                          "model", "rep", "completion_tokens",
                          "reasoning_tokens", "answer_tokens"):
                    if k in r and k not in r2:
                        r2[k] = r[k]
                f.write(json.dumps(r2, sort_keys=True,
                                   ensure_ascii=True) + "\n")
        from rio import sha16
        paths.append("%s:%s" % (fn, sha16(os.path.join(outdir, fn))))
    return paths
def run_frozen(aq_a, aq_b, tdir, odir, model="b5c939de"):
    outs = {}
    args = [os.path.join(tdir, "think_G%d.jsonl" % g) for g in (1, 2, 3)]
    pa = subprocess.run([sys.executable, "-B", aq_a, "--rows"] + args +
                        ["--model", model, "--out",
                         os.path.join(odir, "frozenA.json")],
                        capture_output=True, text=True)
    outs["A_stdout"] = pa.stdout
    assert pa.returncode == 0, "frozen A failed: " + pa.stderr[-2000:]
    with open(os.path.join(odir, "frozenA.json")) as f:
        outs["A"] = json.load(f)
    pb = subprocess.run([sys.executable, "-B", aq_b, "--rows"] + args +
                        ["--model", model], capture_output=True, text=True)
    assert pb.returncode == 0, "frozen B failed: " + pb.stderr[-2000:]
    outs["B"] = json.loads(pb.stdout)
    return outs
def h6(worlds, b, s, m):
    vg = {}
    for g in ("G1", "G2", "G3"):
        v = [w["d"] for w in worlds.get(g, []) if w.get("d") is not None]
        if v:
            vg[g] = v
    th = float(np.mean([float(np.mean(v)) for v in vg.values()])) if vg else None
    n = sum(len(v) for v in vg.values())
    o = {"theta": th, "G1": None, "G2": None, "G3": None, "n": n,
         "miss": 0, "lb": None, "ub": None, "p": None, "hold": False,
         "hold_b": False, "discord": False, "deg": None}
    for g in ("G1", "G2", "G3"):
        if vg.get(g):
            o[g] = float(np.mean(vg[g]))
    if not vg:
        return o
    bo, _ = boot(th, vg, s, m, 50)
    o.update({k: bo[k] for k in ("lb", "ub", "p", "deg")})
    o["hold"] = bool(o["p"] is not None and o["p"] < 0.025)
    o["hold_b"] = bool(o["lb"] is not None and o["lb"] > m)
    o["discord"] = bool(o["hold"] != o["hold_b"])
    return o
def commit(worlds):
    flat = [w for gs in worlds.values() for w in gs]
    n = len(flat)
    conf = float(np.mean([1.0 if w else 0.0 for w in flat])) if flat else None
    lo = None
    if flat:
        bo, _ = boot(conf, {g: [1.0 if w else 0.0 for w in worlds.get(g, [])]
                             for g in ("G1", "G2", "G3") if worlds.get(g)},
                     1, 0, 50, kind="q")
        lo = bo["lo"]
    return {"conf": conf, "conf_lo": lo,
            "reported": bool(lo is not None and lo >= 0.95)}
