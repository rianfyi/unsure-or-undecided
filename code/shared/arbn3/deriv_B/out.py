"""B out: JSON leaf helpers."""
import math
def F(x):
    if x is None: return None
    try:
        f=float(x)
        return f if math.isfinite(f) else None
    except Exception: return None
def I(x):
    if x is None: return None
    try: return int(x)
    except Exception: return None
def B(x): return bool(x)
def Tc(d): return {k:I(d.get(k)) for k in ("n","capped","a1","a2","both","neither","conflict","none")}
def Tt(d): return {"mean":F(d.get("mean")),"sd":F(d.get("sd")),"n":I(d.get("n")),"lb":F(d.get("lb")),"ub":F(d.get("ub")),"p":F(d.get("p"))}
def Ts(d): return {"mean":F(d.get("mean")),"sd":F(d.get("sd")),"n":I(d.get("n")),"lo":F(d.get("lo")),"hi":F(d.get("hi")),"deg":d.get("deg"),"k":I(d.get("k")),"cp_lo":F(d.get("cp_lo")),"gate":d.get("gate")}
def Tb(d): return {"theta":F(d.get("theta")),"G1":F(d.get("G1")),"G2":F(d.get("G2")),"G3":F(d.get("G3")),"n":I(d.get("n")),"miss":I(d.get("miss")),"lb":F(d.get("lb")),"ub":F(d.get("ub")),"p":F(d.get("p")),"hold":B(d.get("hold")),"hold_b":B(d.get("hold_b")),"discord":B(d.get("discord")),"deg":d.get("deg")}
def Tq(d): return {"mean":F(d.get("mean")),"G1":F(d.get("G1")),"G2":F(d.get("G2")),"G3":F(d.get("G3")),"n":I(d.get("n")),"miss":I(d.get("miss")),"lo":F(d.get("lo")),"hi":F(d.get("hi")),"deg":d.get("deg"),"k":I(d.get("k")),"cp_lo":F(d.get("cp_lo")),"gate":d.get("gate")}
def Th(d): return {"rule":d.get("rule"),"p":F(d.get("p"))}
