"""B nulls: emit every applicable leaf (keyspec §10 EXISTENCE)."""
def tb(): return {"theta":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lb":None,"ub":None,"p":None,"hold":False,"hold_b":False,"discord":False,"deg":None}
def tq(): return {"mean":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lo":None,"hi":None,"deg":None,"k":None,"cp_lo":None,"gate":"NOT_COMPUTABLE"}
def th(): return {"rule":None,"p":None}
def fill(o,M,tags,ran):
    hasQ=("qd" in ran) or ("legq" in ran)
    if "qd" in ran:
        for s in ("N","M"):
            o.setdefault(f"Q.elig.{s}",{"rule":None,"cut":False,"final":False})
    if hasQ and "qd" in ran:
        for s in ("N","M"):
            for arm in ("CR-Q-1","CR-Q-2","PD-Q-1","DA-1","DA-2","P-1"):
                if s=="M" and arm in ("PD-Q-1","P-1"): continue
                o.setdefault(f"Q.{s}.capped.{arm}",None)
            for rd in ("prim","cap2","capx"):
                for b in ("C","R","A"):
                    for q in ("CRQ1-DA1","CRQ2-DA2","P1-PDQ1"): o.setdefault(f"Q.{s}.{rd}.{b}.d.{q}",tb())
                    for qs in ("F_CRQ1","F_CRQ2","F_DA1","F_DA2","F_PDQ1","VAL_P1"): o.setdefault(f"Q.{s}.{rd}.{b}.s.{qs}",tq())
            for q in ("CRQ1-DA1","CRQ2-DA2"): o.setdefault(f"Q.{s}.tokgap.{q}",{"mean":None,"lo":None,"hi":None})
        for h in ("N5Q","N5Q_N","N6Q"): o.setdefault(f"Q.h.{h}",th())
        o.setdefault("Q.N.desc.P1-CRQ1",{"theta":None,"lb":None,"ub":None})
        o.setdefault("Q.nb",[])
        if "stored" in ran:
            for b in ("C","R","A"): o.setdefault(f"Q.drift.{b}",{"theta":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lb":None,"ub":None,"p":None,"lo":None,"hi":None,"deg":None,"outside":False})
    if "legq" in ran:
        o.setdefault("LQ.copy",[])
        for k in ("H1.N.ET-1","H1.N.ET-2","H1.M.ET-1","H1.M.ET-2","H3p.E.ET-1","H3p.E.ET-2","H4.N.ET-1","H4.N.ET-2"): o.setdefault(f"LQ.ETcore.c.{k}",None)
        o.setdefault("LQ.ETcore.p",None)
        for w in ("A","B"):
            for h in ("H1","H2","H3p","H4","H5"): o.setdefault(f"LQ.frozen.{w}.{h}",{"p":None,"holm":None})
        for r in ("R2","R3"):
            for b in ("C","R"): o.setdefault(f"LQ.H6.{r}.{b}",tb())
        for s in ("N","M"): o.setdefault(f"LQ.commit.{s}",{"conf":None,"conf_lo":None,"reported":False,"theta":None,"lb":None,"ub":None})
    if "legs" in ran:
        o.setdefault("S.S6.note",None)
        o.setdefault("S.S1",{"theta":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lb":None,"ub":None,"p":None,"hold":False,"hold_b":False,"discord":False,"deg":None,"b":None,"ub_cp":None})
        for b in ("C","R","A"):
            o.setdefault(f"S.S2.{b}",{"theta":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lb":None,"ub":None,"p":None,"hold":False,"hold_b":False,"discord":False,"deg":None})
            o.setdefault(f"S.S4.{b}",{"theta":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lb":None,"ub":None,"p":None,"hold":False,"hold_b":False,"discord":False,"deg":None})
            o.setdefault(f"S.S5.{b}",{"pi":None,"pi_lb":None,"pi_ub":None,"L":None,"L_lb":None,"L_ub":None,"p":None,"hold":False,"hold_b":False,"discord":False,"applicable":False})
        o.setdefault("S.S3",{"mean":None,"G1":None,"G2":None,"G3":None,"n":None,"miss":None,"lo":None,"hi":None,"p":None,"hold":False,"hold_b":False,"discord":False,"deg":None,"k":None,"cp_lo":None,"per_g":{}})
        o.setdefault("S.CORE",{"rule":None,"p":None,"comp":{}});o.setdefault("S.calls",{"et3":None,"guard":None,"qual_qwen":None,"qual_gptoss20b":None,"qual_gptoss120b":None,"GO":False,"qualified_safe":False,"norebuild":False,"runav":False})
        o.setdefault("S.nb",[])
    _hh=["N1","N2","N3","N4","N6W","N8W","N9W"]
    if "c23" in ran: _hh+=["N6W23","N6W70"]
    if "qd" in ran: _hh+=["N5Q","N5Q_N","N6Q"]
    for h in _hh:
        o.setdefault(f"H.{h}",{"rule":None,"p":None,"verdict":None,"omitted":False,"labels":[],"hold":False,"rev":False,"holm":None,"quoted":False,"rdiv":False})
    for f in ("F1a","F1b","F2a","F2b","F4a","F4b","F5a","F5b","F6a","F6b","F8a","F8b","F9a","F9b","F10a","F10b"):
        o.setdefault(f"F.{f}",{"defined":False,"raw":False,"withheld":False,"fires":False,"unsolv":False,"bound":None,"ratio":None,"c":None,"rdiv":False})
    return o
