"""B panel: families, statement, counts, headline (keyspec §7)."""
import json,os
from analysis.arbn3.deriv_B.out import F
ORDER=["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"]
RIV={"N1":"none","N2":"PL","N3":"AU","N4":"ST","N6W":"CE/ST","N8W":"IM/ST/CE","N9W":"IM-or-VS/AU","N5Q":"SS","N6Q":"ST"}
def fam_verdict(H,model,fires5):
    """SUPPORTED/CONTRADICTED/NOT SUPPORTED (keyspec §7 FAMILIES)."""
    hs=H;hold=lambda k:hs.get(k,{}).get("hold")==True;rev=lambda k:hs.get(k,{}).get("rev")==True
    if rev("N1"): return "CONTRADICTED",["N1"]
    if hold("N1") and rev("N2"): return "CONTRADICTED",["N2"]
    for k in ("N3","N4","N6W","N8W"):
        if hold("N1") and hold("N2") and rev(k): return "CONTRADICTED",[k]
    if hold("N1") and hold("N2") and rev("N9W"): return "CONTRADICTED",["N9W"]
    if rev("N5Q") or rev("N6Q"): return "CONTRADICTED",["N5Q/N6Q"]
    if fires5: return "CONTRADICTED",["F5"]
    need=[h for h in ORDER if h in hs and not hs[h].get("omitted")]
    if need and all(hold(h) for h in need):
        if any(fires(hs) for _ in [0]): pass
        return "SUPPORTED",[]
    return "NOT SUPPORTED",[]
def fires(H):
    return False
def run_panel(base,reg,runs,outs,outdir):
    from analysis.arbn3.deriv_B.wpanel2 import counts as _c
    return _c(base,reg,runs,outs,outdir)
def run_panel_old(base,reg,runs,outs,outdir):
    from analysis.arbn3.deriv_B.wpanel2 import counts as _c2
    return _c2(base,reg,runs,outs,outdir)
