"""B panel counts + headline + S0 (keyspec §7, §10-12)."""
import json,os
from analysis.arbn3.deriv_B.out import F
PROSP=["N5Q","N6W","N6Q","N8W","N9W"];REPL=["N1","N2","N3","N4"]
RIV={"N1":"nothing","N2":"PL","N3":"AU","N4":"ST","N6W":"CE/ST","N8W":"IM/ST/CE","N9W":"IM-or-VS/AU","N5Q":"SS","N6Q":"ST"}
def H_(o,h): return o.get(f"H.{h}",{})
def ishold(o,h): return H_(o,h).get("hold")==True
def counts(base,reg,runs,outs,outdir):
    from analysis.arbn3.deriv_B.wpanel3 import finish
    fams={"Qwen":"qwen","gpt-oss":"gptoss20b","Olmo":"olmo7t"}
    fam={}
    for f,M in list(fams.items())+[("120b","gptoss120b")]:
        o=outs.get(M,{})
        H={h:o.get(f"H.{h}",{}) for h in ["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"]}
        hold=lambda k:H.get(k,{}).get("hold")==True;rev=lambda k:H.get(k,{}).get("rev")==True
        f5=o.get("F.F5a",{}).get("fires") or o.get("F.F5b",{}).get("fires")
        trig=[]
        if rev("N1"): v="CONTRADICTED";trig=["N1"]
        elif hold("N1") and rev("N2"): v="CONTRADICTED";trig=["N2:PL"]
        elif hold("N1") and hold("N2") and any(rev(k) for k in ("N3","N4","N6W","N8W")):
            v="CONTRADICTED";trig=[k+":"+RIV[k] for k in ("N3","N4","N6W","N8W") if rev(k)]
        elif hold("N1") and hold("N2") and rev("N9W"): v="CONTRADICTED";trig=["N9W"]
        elif rev("N5Q") or rev("N6Q"): v="CONTRADICTED";trig=["N5Q/N6Q"]
        elif f5: v="CONTRADICTED";trig=["F5"]
        else:
            need=[h for h in ["N1","N2","N3","N4","N5Q","N6W","N6Q","N8W","N9W"] if h in H and not H[h].get("omitted")]
            firedany=any((outs.get(M,{}).get(f"F.{f}",{}) or {}).get("fires") for f in ("F1a","F1b","F2a","F2b","F2Q","F3.N.1","F3.N.2","F4a","F4b","F5a","F5b","F6a","F6b","F7.R2","F7.R3","F8a","F8b","F9a","F9b","F10a","F10b"))
            if need and all(hold(h) for h in need) and not firedany: v="SUPPORTED"
            else: v="NOT SUPPORTED"
        fam[f]={"model":M,"verdict":v,"triggers":sorted(trig),"counted":(f!="120b")}
    p={"fam":fam}
    sup=[f for f in ("Qwen","gpt-oss","Olmo") if fam[f]["verdict"]=="SUPPORTED"]
    contra=[f for f in ("Qwen","gpt-oss","Olmo","120b") if fam[f]["verdict"]=="CONTRADICTED"]
    strong=bool(len(sup)>=2 and any(f!="Qwen" for f in sup) and not contra)
    p["stmt"]={"k":len(sup),"m":3,"strong":strong,"contradicted":sorted(contra),"flr":0.05}
    cnt={}
    for grp,hs in (("prosp",PROSP),("repl",REPL)):
        for h in hs:
            ms=[M for M in ("qwen","gptoss20b","olmo7t") if not (outs.get(M,{}).get(f"H.{h}",{}) or {}).get("omitted")]
            ho=sorted([M for M in ms if (outs.get(M,{}).get(f"H.{h}",{}) or {}).get("hold")==True])
            cnt[f"{grp}.{h}"]={"k":len(ho),"m":len(ms),"models":sorted(ms),"holders":ho}
    cnt["nopremium"]=sorted([M for M in ("qwen","gptoss20b","olmo7t") if not ishold(outs.get(M,{}),"N1")])
    p["count"]=cnt
    return finish(base,reg,runs,outs,outdir,p)
