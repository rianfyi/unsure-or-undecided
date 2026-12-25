"""Q-D quantities (spec 4). Unit = world; bootstrap pinned stream."""
import math
import numpy as np
from u import M25, boot
QA = {"CRQ1": "CR-Q-1", "CRQ2": "CR-Q-2", "PDQ1": "PD-Q-1", "DA1": "DA-1",
      "DA2": "DA-2", "P1": "P-1"}
QS = ["F_CRQ1", "F_CRQ2", "F_DA1", "F_DA2", "F_PDQ1", "VAL_P1"]
def wmean(vals):
    return float(np.mean(vals)) if vals else None
def qcontrast(cells, x, y, b, capmode="prim", frame_n=50):
    vg = {}
    th = None
    allv = []
    for g in ("G1", "G2", "G3"):
        v = []
        for w in cells.get(g, {}).get("worlds", []):
            rx, ry = w.get(x), w.get(y)
            if rx is None or ry is None:
                continue
            if capmode == "capx" and (rx["cap"] or ry["cap"]):
                continue
            bx, by = rx[b], ry[b]
            if bx is None or by is None:
                continue
            if capmode == "cap2":
                if rx["cap"]:
                    bx = bx * 2
                if ry["cap"]:
                    by = by * 2
            if bx > 0 and by > 0:
                v.append(math.log(bx) - math.log(by))
        if v:
            vg[g] = v
            allv.append(float(np.mean(v)))
    th = wmean(allv)
    n = sum(len(vg.get(g, [])) for g in vg)
    return vg, th, n
def qboot(cells, x, y, b, s, m, capmode="prim", frame_n=50):
    vg, th, n = qcontrast(cells, x, y, b, capmode, frame_n)
    miss = cells.get("miss", 0)
    o = {"theta": th, "G1": None, "G2": None, "G3": None, "n": n,
         "miss": miss, "lb": None, "ub": None, "p": None, "hold": False,
         "hold_b": False, "discord": False, "deg": None}
    for g in ("G1", "G2", "G3"):
        if vg.get(g):
            o[g] = float(np.mean(vg[g]))
    if miss > 0 and capmode != "capx":
        o["deg"] = None
        return o
    if not vg:
        return o
    bo, _ = boot(th, vg, s, m, frame_n)
    o.update({k: bo[k] for k in ("lb", "ub", "p", "deg")})
    o["hold"] = bool(o["p"] is not None and o["p"] < 0.025)
    return o
def qshare(cells, arm, frame_n=50):
    vg = {}
    for g in ("G1", "G2", "G3"):
        v = [w[arm]["ind"] for w in cells.get(g, {}).get("worlds", [])
             if w.get(arm) is not None]
        if v:
            vg[g] = [float(x) for x in v]
    th = wmean([float(np.mean(v)) for v in vg.values()]) if vg else None
    n = sum(len(v) for v in vg.values())
    miss = cells.get("miss", 0)
    o = {"mean": th, "G1": None, "G2": None, "G3": None, "n": n,
         "miss": miss, "lo": None, "hi": None, "deg": None, "k": None,
         "cp_lo": None, "gate": "NOT_COMPUTABLE"}
    for g in ("G1", "G2", "G3"):
        if vg.get(g):
            o[g] = float(np.mean(vg[g]))
    if miss > 0 or not vg:
        return o
    bo, _ = boot(th, vg, 1, 0, frame_n, kind="q")
    from u import cp as _cp
    o["lo"], o["hi"] = bo["lo"], bo["hi"]
    flat = [x for v in vg.values() for x in v]
    deg = len(set(flat)) == 1
    o["deg"] = bool(deg)
    if deg:
        k = sum(1 for x in flat if x == 1)
        o["k"] = int(k)
        o["cp_lo"] = float(_cp(n))
        if k == n and o["cp_lo"] > 0.80:
            o["gate"] = "PASS"
        elif k == 0 and (1 - o["cp_lo"]) < 0.80:
            o["gate"] = "FAIL"
        else:
            o["gate"] = "UNRESOLVED"
    elif o["lo"] is not None:
        if o["lo"] > 0.80:
            o["gate"] = "PASS"
        elif o["hi"] < 0.80:
            o["gate"] = "FAIL"
        else:
            o["gate"] = "UNRESOLVED"
    return o
