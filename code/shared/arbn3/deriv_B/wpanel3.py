"""B headline branch + S.panel + S0 (keyspec §7 HEADLINE; §10-12)."""
import json,os
def H_(o,h): return o.get(f"H.{h}",{})
def ishold(o,h): return H_(o,h).get("hold")==True
def finish(base,reg,runs,outs,outdir,p):
    q=outs.get("qwen",{});b=outs.get("gptoss20b",{});l=outs.get("olmo7t",{});s=outs.get("gptoss120b",{})
    i=bool(ishold(q,"N5Q_N") and ishold(q,"N6Q") and ishold(b,"N5Q_N") and ishold(b,"N6Q"))
    p6={}
    for M,o in (("qwen",q),("gptoss20b",b),("olmo7t",l),("gptoss120b",s)):
        a=H_(o,"N6W");c=H_(o,"N8W")
        pa=a.get("p");pc=c.get("p")
        ok=bool(a.get("hold") and c.get("hold"))
        pm=max([x for x in (pa,pc) if x is not None] or [1.0]) if ok else 1.0
        p6[M]={"p_N6W":pa,"p_N8W":pc,"p":pm,"reject":False}
    ms=["gptoss20b","olmo7t"]
    bys=sorted(ms,key=lambda M:(p6[M]["p"],ms.index(M)))
    okall=True
    for idx,M in enumerate(bys,1):
        r=bool(p6[M]["p"]<0.025/(len(ms)-idx+1) and okall)
        p6[M]["reject"]=r
        if not r: okall=False
    p6["qwen"]["reject"]=bool(p6["qwen"]["p"]<0.025)
    anyholm=any(p6[M]["reject"] for M in ("gptoss20b","olmo7t"))
    ii=bool(ishold(q,"N6W") and ishold(q,"N8W") and anyholm and ishold(q,"N9W"))
    fired=[]
    for M,o in (("qwen",q),("gptoss20b",b),("olmo7t",l),("gptoss120b",s)):
        for f in ("F1a","F1b","F2a","F2b","F2Q","F3.N.1","F3.N.2","F4a","F4b","F5a","F5b","F6a","F6b","F7.R2","F7.R3","F8a","F8b","F9a","F9b","F10a","F10b"):
            if (o.get(f"F.{f}") or {}).get("fires"): fired.append(f"{M}:{f}")
    iii=not fired
    title="Deciding, Not Knowing" if (i and ii and iii) else "What Removes the Reasoning Cost of Conflicting Sources?"
    failed=[]
    for M,o in (("qwen",q),("gptoss20b",b),("olmo7t",l)):
        for h in ("N5Q","N5Q_N","N6W","N6Q","N8W","N9W"):
            if H_(o,h).get("omitted"): continue
            if not ishold(o,h): failed.append(f"{M}:{h}")
    head={"i":bool(i),"ii":bool(ii),"iii":bool(iii),"title":title,"fired":sorted(fired),"failed_prosp":sorted(failed)}
    for M in ("qwen","gptoss20b","olmo7t"): head[f"ii_detail.{M}"]={"p":p6[M]["p"],"reject":p6[M]["reject"]}
    p["head"]=head
    qs=bool((outs.get("qwen",{}).get("S.CORE") or {}).get("rule")=="HOLDS")
    q2=bool((outs.get("gptoss20b",{}).get("S.CORE") or {}).get("rule")=="HOLDS")
    q12=bool((outs.get("gptoss120b",{}).get("S.CORE") or {}).get("rule")=="HOLDS")
    holds=[qs,q2,q12]
    if all(holds): sent=["GENERALISES"]
    elif sum(holds)==2 and q12: sent=["PARTIAL"]
    else: sent=["NOT SHOWN"]
    sent.append("The development check called GO; on every model it called GO the rule held." if all(holds) else "The development check called GO.")
    sent.append("The rule cannot help a model that cannot tell settled from unsettled evidence (Olmo-3-7B-Think fails the settleable-item premise, 101/300 pairs unresolved).")
    p["S.panel"]={"qualified_safe":bool(all(holds)),"sentences":sent}
    json.dump(p,open(os.path.join(outdir,"keys_B_panel.json"),"w"),sort_keys=True)
    return p
