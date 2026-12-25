"""B panel: Holm/family/headline."""
from analysis.arbn3.deriv_B.verdicts import holm
ORDER=["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"]
def holm_q(ps):
    m=len([k for k in ps if ps[k].get("omitted")!=True])
    items=sorted([(k,(v.get("p") if v.get("p") is not None else 1.0)) for k,v in ps.items()],key=lambda kv:(kv[1],ORDER.index(kv[0]) if kv[0] in ORDER else 99))
    rej={};ok=True
    for i,(k,p) in enumerate(items,1):
        r=bool(p<0.025/(m-i+1) and ok);rej[k]=r
        if not r: ok=False
    return rej,m
def headline(hq,hg):
    # hq: qwen/20b N5Q_N,N6Q hold; hg: N6W,N8W,N9W etc; fires list
    return hq and hg
