"""Panel: Holm, families, statement, counts, headline (spec 7,10)."""
import math
from u import M25
from vf import holm, fam_verdict, headline
ORDER = ["N1", "N2", "N3", "N4", "N5Q", "N6W", "N6Q", "N8W", "N9W"]
def holm9(hs, omitted):
    ps = []
    for h in ORDER:
        if h in omitted:
            ps.append(1.0)
            continue
        p = (hs.get(h) or {}).get("p", 1.0)
        ps.append(p if p is not None else 1.0)
    rej = holm(ps, list(range(9)))
    return {h: bool(r) for h, r in zip(ORDER, rej)}
def panel(models):
    fams = {}
    for fam, M, hold in [("Qwen", "qwen", None), ("gpt-oss", "gptoss20b", None),
                         ("Olmo", "olmo7t", None)]:
        hs = models.get(M, {}).get("hs", {})
        ff = models.get(M, {}).get("f5fire", False)
        v, trg = fam_verdict(hs, ff)
        fams[fam] = {"model": M, "verdict": v, "triggers": trg, "counted": True}
    fams["120b"] = {"model": "gptoss120b", "verdict":
                    models.get("gptoss120b", {}).get("fam120", "NOT SUPPORTED"),
                    "triggers": "", "counted": False}
    sup = [f for f in ("Qwen", "gpt-oss", "Olmo") if fams[f]["verdict"] == "SUPPORTED"]
    con = [f for f in ("Qwen", "gpt-oss", "Olmo", "120b")
           if fams[f]["verdict"] == "CONTRADICTED"]
    k, m = len(sup), 3
    strong = bool(k >= 2 and any(f in sup for f in ("gpt-oss", "Olmo")) and not con)
    stmt = {"k": k, "m": m, "strong": strong, "contradicted": sorted(con),
            "flr": (m - 1) * 0.025}
    count = {}
    for grp, hs_ in [("prosp", ("N5Q", "N6W", "N6Q", "N8W", "N9W")),
                     ("repl", ("N1", "N2", "N3", "N4"))]:
        for h in hs_:
            ms = [M for M in ("qwen", "gptoss20b", "olmo7t")
                  if h in models.get(M, {}).get("hs", {})]
            hd = [M for M in ms if models[M]["hs"][h].get("hold")]
            count.setdefault(grp, {})[h] = {"k": len(hd), "m": len(ms),
                                            "models": sorted(ms),
                                            "holders": sorted(hd)}
    nop = [M for M in ("qwen", "gptoss20b", "olmo7t")
           if not models.get(M, {}).get("hs", {}).get("N1", {}).get("hold")]
    return fams, stmt, count, nop
def head(models, fams):
    def hh(M, h):
        return bool(models.get(M, {}).get("hs", {}).get(h, {}).get("hold"))
    i = hh("qwen", "N5Q_N") and hh("qwen", "N6Q") and hh("gptoss20b", "N5Q_N") \
        and hh("gptoss20b", "N6Q")
    ps = {}
    okm = {}
    for M in ("qwen", "gptoss20b", "olmo7t"):
        a = models.get(M, {}).get("hs", {}).get("N6W", {})
        b = models.get(M, {}).get("hs", {}).get("N8W", {})
        if a.get("hold") and b.get("hold"):
            ps[M] = max(a.get("p", 1.0), b.get("p", 1.0))
        else:
            ps[M] = 1.0
        okm[M] = bool(a.get("hold") and b.get("hold"))
    rej = holm([ps["qwen"], ps["gptoss20b"], ps["olmo7t"]], [0, 1, 2])
    rj = dict(zip(("qwen", "gptoss20b", "olmo7t"), rej))
    ii = okm["qwen"] and rj["qwen"] and \
        ((okm["gptoss20b"] and rj["gptoss20b"]) or (okm["olmo7t"] and rj["olmo7t"])) \
        and hh("qwen", "N9W")
    fired = []
    for M in ("qwen", "gptoss20b", "olmo7t", "gptoss120b"):
        for f, d in (models.get(M, {}) or {}).get("F", {}).items():
            if d.get("fires"):
                fired.append("%s:%s" % (M, f))
    iii = not fired
    failed = []
    for M in ("qwen", "gptoss20b", "olmo7t"):
        for h in ("N5Q", "N5Q_N", "N6W", "N6Q", "N8W", "N9W"):
            if h in models.get(M, {}).get("hs", {}) and \
                    not models[M]["hs"][h].get("hold"):
                failed.append("%s:%s" % (M, h))
    return {"i": bool(i), "ii": bool(ii), "iii": bool(iii),
            "title": headline(i, ii, iii), "fired": sorted(fired),
            "failed_prosp": sorted(failed),
            "ii_detail": {M: {"reject": bool(rj[M]), "p": ps[M]} for M in rj}}
