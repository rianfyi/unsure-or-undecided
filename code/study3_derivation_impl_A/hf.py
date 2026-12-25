"""H/F leaves: cascade, withholding, Holm (spec 7,8,10)."""
WITH = {"COMPLIANCE-SENSITIVE", "CAP-SENSITIVE", "UNSTABLE",
        "COHORT-UNSTABLE", "R-DIVERGENT", "DENOMINATOR-SENSITIVE",
        "UNSOLVABLE"}
CAS = {"N2", "N3", "N4", "N6W", "N6W23", "N6W70", "N8W", "N9W"}
def h_entry(h, rule, p, run, omitted, labels, n1hold, n2hold, holm, rdiv):
    if not run:
        return {"rule": None, "p": None, "verdict": "NOT_RUN",
                "omitted": bool(omitted), "labels": [], "hold": False,
                "rev": False, "holm": None, "quoted": None, "rdiv": rdiv}
    if h in CAS and not n1hold:
        ver = "NOT_APPLICABLE"
        hold = rev = False
    else:
        ver = rule
        blk = h in CAS and n1hold and not n2hold
        if h in labels:
            pass
        hold = rule == "HOLDS" and not (set(labels) & WITH) and not blk
        rev = rule == "REVERSED" and not (set(labels) & WITH) and not blk
        if blk and "CASCADE-BLOCKED" not in labels:
            labels = sorted(labels + ["CASCADE-BLOCKED"])
    return {"rule": rule, "p": p, "verdict": ver,
            "omitted": bool(omitted), "labels": sorted(labels),
            "hold": bool(hold), "rev": bool(rev),
            "holm": holm, "quoted": bool(holm and hold) if holm is not None else None,
            "rdiv": rdiv}
def f_entry(d, cval=None):
    o = {"defined": bool(d.get("defined")), "raw": bool(d.get("raw")),
         "withheld": bool(d.get("withheld")), "fires": bool(d.get("fires")),
         "unsolv": bool(d.get("unsolv")), "bound": d.get("bound"),
         "ratio": d.get("ratio"), "c": cval, "rdiv": d.get("rdiv", False)}
    if not o["defined"]:
        o.update({"raw": False, "withheld": False, "fires": False,
                  "bound": None, "ratio": None, "c": None})
    return o
