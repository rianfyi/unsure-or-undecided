"""B nb lists + C23/P70 emission (keyspec §9 nb; §3.6; §10)."""
import collections
from analysis.arbn3.deriv_B.out import F
from analysis.arbn3.deriv_B.emit_legn import cell_tc
def nb_of(rows,cls_of,ct_of):
    c=collections.Counter()
    for r in rows:
        c[(cls_of(r),ct_of(r))]+=1
    out=[]
    for (cl,ct),n in sorted(c.items(),key=lambda kv:(-kv[1],kv[0][1],kv[0][0])):
        out.append(f"{n}|{cl}|{ct}")
    return out
def emit_c23(o,C):
    byc=C["byc"];aids=C["aids"]
    for arm in ("D","P","PD"):
        for e in ("contra","agree_1","agree_2"):
            rs=[]
            for a in aids: rs.extend(byc.get((a,arm,e),[]))
            o[f"C23.cell.{arm}.{e}"]=cell_tc(rs)
    for (rd,b),R in C["R"].items():
        for (a,x),v in R["arts"].items():
            o[f"C23.art.{a}.{x}.{b}"]={"mu_c":F(v.get("mu_c")),"mu_a1":F(v.get("mu_a1")),"mu_a2":F(v.get("mu_a2")),"mu_g":F(v.get("mu_g")),"LR":F(v.get("LR")),"F":F(v.get("F")),"VAL":F(v.get("VAL"))}
def emit_c23_cap(o,C,n6w23):
    """C23.<rd>.<b>.{d.P-PD(Tt), s.F_D/F_PD/VAL_P(full Ts), h.N6W23} (keyspec §3.6)."""
    from analysis.arbn3.deriv_B.stats import t_contrast,share_gate
    from analysis.arbn3.deriv_B.out import F as _F
    for (rd,b),R in C["R"].items():
        arts=R["arts"];use=R["use"]
        xs=[arts[(a,"P")]["LR"] for a in use];ys=[arts[(a,"PD")]["LR"] for a in use]
        J=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None]
        r=t_contrast([x-y for x,y in J],direc="gt");r["n"]=len(J)
        o[f"C23.{rd}.{b}.d.P-PD"]={"mean":_F(r.get("mean")),"sd":_F(r.get("sd")),"n":r.get("n"),"lb":_F(r.get("lb")),"ub":_F(r.get("ub")),"p":_F(r.get("p"))}
        for x,qs in (("D","F_D"),("PD","F_PD"),("P","VAL_P")):
            vs=[arts[(a,x)]["VAL" if x=="P" else "F"] for a in use]
            g=share_gate([v for v in vs if v is not None])
            o[f"C23.{rd}.{b}.s.{qs}"]={"mean":_F(g.get("mean")),"sd":_F(g.get("sd")),"n":g.get("n"),"lo":_F(g.get("lo")),"hi":_F(g.get("hi")),"deg":g.get("deg"),"k":g.get("k"),"cp_lo":_F(g.get("cp_lo")),"gate":g.get("gate")}
        rl,p=n6w23(R)
        o[f"C23.{rd}.{b}.h.N6W23"]={"rule":rl,"p":_F(p)}
