"""Task/row identity asserts (spec 1; tx sets paths)."""
from pilot_exclusions import ARBN2_47, COHORT23_IDS
def legn(tasks, is_c23):
    seen = {}
    for k, t in tasks.items():
        m = t.get("meta", {})
        assert t.get("cell") == m["edit"] + "." + m["arm"], "cell " + k
        if is_c23:
            assert m["arm"] in ("D", "P", "PD")
            assert m["question_ID"] in COHORT23_IDS, "qid " + k
            aid = "Q%03d" % int(m["question_ID"])
            assert aid in k, "aid " + k
        else:
            assert m["arm"] in ("V0", "V1", "V1b", "D", "Db", "P", "Pb",
                                "PD", "PDb", "PA", "PAb")
            assert int(m["pageid"]) in ARBN2_47, "pageid " + k
            aid = str(int(m["pageid"]))
            assert aid in k, "aid " + k
        assert m["edit"] in ("contra", "agree_1", "agree_2")
        sig = (m.get("order"), m.get("target_k"), m.get("a1"), m.get("a2"),
               tuple(m.get("flags", [])))
        assert seen.setdefault(aid, sig) == sig, "aid sig " + aid
def qd(tasks):
    for k, t in tasks.items():
        m = t.get("meta", {})
        g, s, arm = m["generator"], m["stratum"], m["arm"]
        assert t.get("cell") == "%s.%s.%s" % (g, s, arm), "cell " + k
        assert t.get("doc", "") in k, "doc " + k
def rows(unique, tasks, need_think):
    for (k, rep), r in unique.items():
        t = tasks.get(k)
        assert t is not None, "unknown key " + str(k)
        if r.get("cell") is not None:
            assert r["cell"] == t.get("cell"), "row cell " + str(k)
        if r.get("doc") is not None:
            assert r["doc"] == t.get("doc"), "row doc " + str(k)
        if need_think:
            assert r.get("thinking") == "on", "thinking " + str(k)
