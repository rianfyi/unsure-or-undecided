"""B jbuild: emit all JSON leaves."""
from analysis.arbn3.deriv_B.out import F,I,B,Tc,Tt,Ts,Tb,Tq,Th
from analysis.arbn3.deriv_B.const import LEG_N_ARMS
def legn_json(prefix,cells,arts,solv,hypsets):
    o={}
    for arm in LEG_N_ARMS:
        for e in ("contra","agree_1","agree_2"):
            c=cells.get((arm,e),{})
            o[f"{prefix}.cell.{arm}.{e}"]={"n":I(c.get("n",0)),"capped":I(c.get("capped",0)),"a1":I(c.get("a1",0)),"a2":I(c.get("a2",0)),"both":I(c.get("both",0)),"neither":I(c.get("neither",0)),"conflict":I(c.get("conflict",0)),"none":I(c.get("none",0))}
    for (aid,arm,b),v in arts.items():
        o[f"{prefix}.art.{aid}.{arm}.{b}"]={"mu_c":F(v.get("mu_c")),"mu_a1":F(v.get("mu_a1")),"mu_a2":F(v.get("mu_a2")),"mu_g":F(v.get("mu_g")),"LR":F(v.get("LR")),"F":F(v.get("F")),"VAL":F(v.get("VAL")),"LRpp":F(v.get("LRpp"))}
    for aid,v in solv.items(): o[f"{prefix}.solv.{aid}"]=F(v)
    o[f"{prefix}.incomplete"]=[];o[f"{prefix}.nb"]=[]
    return o
def tb_null(): return {"theta":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lb":None,"ub":None,"p":None,"hold":False,"hold_b":False,"discord":False,"deg":None}
def tq_null(): return {"mean":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lo":None,"hi":None,"deg":None,"k":None,"cp_lo":None,"gate":"NOT_COMPUTABLE"}
def th_null(): return {"rule":None,"p":None}
