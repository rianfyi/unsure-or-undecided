"""Leg-S stage (spec 6)."""
import bd
import md_ls
import sw
import sz
def legs(M, L, hs, F, recs, tasks, H, reg, rdiv_na):
    mx = reg["models"][M]["max_tokens"]
    import id as _id
    _id.qd(tasks["legs"])
    g = bd.grade_qd(recs["legs"], tasks["legs"], H, mx, frozen=True)
    Ew, Nw = sw.build(g, tasks["legs"])
    S = sz.run(Ew, Nw)
    Sr = {rd: sz.run(Ew, Nw, capmode=rd) for rd in ("cap2", "capx")}
    def hff(k):
        return (S[("C", k)][0].get("hold", False),
                S[("C", k)][0].get("fail", S[("C", k)][0].get("harm", False)))
    holds, fails, lab = {}, {}, {}
    for k in ("S1", "S2", "S3", "S4"):
        h, f = hff(k)
        ll = []
        if k in ("S2", "S4"):
            if h != S[("R", k)][0].get("hold", False) and not rdiv_na:
                ll.append("R-DIVERGENT")
            words = {(S[(b, k)][0].get("hold"), S[(b, k)][0].get("fail"))
                     for b in ("C", "R")}
            words |= {(Sr[rd][(b, k)][0].get("hold"),
                       Sr[rd][(b, k)][0].get("fail")) for rd in Sr for b in ("C", "R")}
            if len(words) > 1:
                ll.append("CAP-SENSITIVE")
        if ll:
            h, f = False, False
        holds[k], fails[k], lab[k] = bool(h), bool(f), ";".join(ll)
    if all(holds.values()):
        core = "HOLDS"
    elif any(fails.values()):
        core = "REFUTED"
    else:
        core = "INCONCLUSIVE"
    ps = [S[("C", k)][0].get("p") if S[("C", k)][0].get("p") is not None else 1.0
          for k in ("S1", "S2", "S3", "S4")]
    comp = {k: {"hold": bool(holds[k]), "fail": bool(fails[k]),
                "label": lab[k]} for k in holds}
    O = {"rule": core, "p": max(ps), "comp": comp}
    hs["CORE"] = {"rule": core, "p": max(ps), "hold": core == "HOLDS",
                  "rev": core == "REFUTED"}
    q = reg.get("qualification", {})
    calls = {"et3": q.get("et3", "ET-3e"), "guard": q.get("guard", "PASS"),
             "GO": [], "qualified_safe": False, "norebuild": False,
             "runav": False}
    for mm, tag in (("qwen", "anchor"), ("gptoss20b", "gptoss20b"),
                    ("gptoss120b", "gptoss120b")):
        calls["qual_%s" % mm] = q.get(tag, q.get(mm, "NO-GO"))
        if calls["qual_%s" % mm] == "GO":
            calls["GO"].append(mm)
    L.update(md_ls.assemble(S, O, calls))
    from collections import Counter
    c = Counter()
    for (gg, w), d in list(Ew.items()) + list(Nw.items()):
        for rs in d.values():
            for r in rs:
                c[(r["cls"], r.get("content", ""))] += 1
    L["S.nb"] = ["%d|%s|%s" % (c[k], k[0], k[1]) for k in
                 sorted(c, key=lambda k: (-c[k], k[0], k[1]))]
    for (gg, w), d in list(Ew.items()) + list(Nw.items()):
        for arm, rs in d.items():
            cc = {}
            for r in rs:
                cc[r["cls"]] = cc.get(r["cls"], 0) + 1
            L["S.cell.%s.%s" % ("E" if (gg, w) in Ew else "N", arm)] = \
                dict(n=len(rs), capped=sum(1 for r in rs if r["cap"]),
                     a=cc.get("a", 0), b=cc.get("b", 0),
                     BOTH=cc.get("BOTH", 0), OTHER=cc.get("OTHER", 0),
                     CONFLICT=cc.get("CONFLICT", 0), NONE=cc.get("NONE", 0))
    for (w, arm), d in sw.worlds(Ew, Nw).items():
        for b in ("C", "R", "A"):
            L["S.world.%s.%s.%s" % (w, arm, b)] = d
    return g
