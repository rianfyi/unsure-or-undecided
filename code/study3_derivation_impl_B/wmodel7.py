"""B H/F final assembly (keyspec §7-8, §10)."""
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B import fals
from analysis.arbn3.deriv_B.hf import legn_labels,build_H,apply_holm,WITHHOLD
def rdiv_val(rav,a,b):
    if not rav: return "R n/a"
    return bool(a!=b)
def legn_F(o,bun,unsolv,cohort,rav,W):
    pre12=bun["h"].get(("all","prim","C","N1"))=="HOLDS" and bun["h"].get(("all","prim","C","N2"))=="HOLDS"
    pre1=bun["h"].get(("all","prim","C","N1"))=="HOLDS"
    for fid,spec in [(t[0],t) for t in fals.TABLE]:
        rawC=fals.raw_of(spec,bun,"all","prim","C");rawR=fals.raw_of(spec,bun,"all","prim","R")
        rd=rdiv_val(rav,rawC,rawR)
        pre=pre12 if spec[5]=="N1N2" else pre1
        itt=fid.startswith("F9") or fid.startswith("F10")
        co=(fid=="F2a" and cohort)
        o[f"F.{fid}"]=fals.emit(fid,spec,bun,pre,unsolv,rd,cohort=co,itt_only=itt)
def legn_Hinfo(Lg,W,bun,unsolv,cohort,comps,denoms,rav,qwen,capinfo,omit=()):
    info={}
    R0=Lg["R"][("all","prim","C")]
    for h in ("N1","N2","N3","N4","N6W","N8W","N9W"):
        rl,p=R0["H"][h]
        rd=rdiv_val(rav,W.get(("all","prim","C"),{}).get(h),W.get(("all","prim","R"),{}).get(h))
        lab=legn_labels(h,W,unsolv,cohort,comps,denoms,({h:rd} if isinstance(rd,bool) else {}),qwen,capinfo)
        if rd=="R n/a": lab=sorted(set(lab))
        hold0=(rl=="HOLDS" and not (set(lab)&WITHHOLD))
        rev0=(rl=="REVERSED" and not (set(lab)&WITHHOLD))
        info[h]={"rule":rl,"p":F(p),"omitted":(h in omit),"labels":lab,"hold0":hold0,"rev0":rev0,"rdiv":rd}
    return info
