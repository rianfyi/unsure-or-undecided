"""Per-model pipeline (spec 1-10). Returns leaves + summaries."""
import os
import rio as _io
import js
import bd
import mz
import cz
import qz
import md_legn
import md_qd
import md_lq
import md_ls
import sw
import sz
import hf
import fl as _fl
TDIR = "analysis/arbn3/tasks_confirm_final"
def _res(root, fn):
    return os.path.join(root, TDIR, os.path.basename(fn))
def model(M, reg, runs, tasks, H, root, outdir):
    rm = reg["models"][M]
    um = (runs.get("rows") or {}).get(M, {})
    fin = (runs.get("final") or {}).get(M, {})
    nrp = (runs.get("notrun_post") or {}).get(M, {})
    gpt = M[0] == "g"
    L, hs, F = {}, {}, {}
    recs = {}
    stop = []
    for tag in ("legN", "c23", "qd", "stored", "legq", "legs"):
        ti = rm["tags"].get(tag)
        if not ti or ti.get("status") != "run" or tag in nrp:
            recs[tag] = None
            continue
        rf = um.get(tag, [])
        rec = _io.ingest([((p["path"] if os.path.isabs(p["path"]) else
                            os.path.join(root, p["path"])), p["sha256"])
                          for p in rf],
                         ti["R"], rm["substr"], rm["max_tokens"], gpt)
        rec["gpt"] = gpt
        _io.mark_capped(rec, rm["max_tokens"])
        import id as _id
        TT = tasks.get(tag, {})
        _id.rows(rec["unique"], TT, tag != "stored")
        ns = sum(1 for r in rec["unique"].values()
                 if r.get("think_closed") is False or "reasoning_tokens" not in r)
        rec["nosplit"] = ns
        if gpt and tag != "stored":
            rec["nofinal"] = sum(1 for r in rec["unique"].values()
                                 if "<|channel|>final<|message|>" not in
                                 str(r.get("text", "")))
            L["in.%s.nofinal" % tag] = rec["nofinal"]
        recs[tag] = rec
        exp = len(TT) * ti["R"]
        L["in.%s" % tag] = dict(js.integ(rec),
                                missing=max(0, exp - len(rec["unique"])))
        L["R.%s.nosplit" % tag] = ns
        if tag in ("stored", "legq", "legs"):
            te = 0
            for (k, rep) in rec["unique"]:
                m = (TT.get(k, {}).get("meta", {}) or {})
                tw, s = m.get("twin"), m.get("stratum")
                ok = tw in (1, "1", "a", "Ea", "E1", "Elo", 2, "2", "b",
                            "Eb", "E2", "Ehi", None)
                if not ok or (s == "E") == (tw is None):
                    te += 1
            L["in.%s.twin_err" % tag] = te
        if tag in "qd stored legq legs".split() and not fin.get(tag):
            stop.append(tag)
    if stop:
        raise SystemExit("STOP: %s" % ",".join(stop))
    return L, hs, F, recs, {"fin": fin, "nrp": nrp, "gpt": gpt, "R": rm}
def legn(M, L, hs, F, recs, meta, tasks, H, reg, rdiv_na=True):
    R = meta["R"]["tags"]["legN"]["R"]
    mx = reg["models"][M]["max_tokens"]
    import id as _id
    _id.legn(tasks["legN"], False)
    aria = bd.grade_legn(recs["legN"], tasks["legN"], H, mx)
    st = mz.build(aria, R)
    R_ = mz.rules(st)
    L.update(md_legn.assemble(st, R_, aria, R, True, False, False, True, M == "qwen"))
    cu = False
    if recs.get("c23"):
        import mc
        _id.legn(tasks["c23"], True)
        a23 = bd.grade_legn(recs["c23"], tasks["c23"], H, mx)
        c = cz.c23(a23, R)
        p7 = cz.p70(aria, a23, R)
        from ln import hyd as _h
        d47 = _h(st["arts"][("all", "prim")], "P", "PD", ">>", False)
        cu = cz.unstable({"F_PD": st["shares"][("all", "prim")]["F_PD"],
                          "VAL_P": st["shares"][("all", "prim")]["VAL_P"]},
                         d47["C"]["mean"], c["gates"], c["mean"]["C"])
        L.update(mc.leaves(c["st"], c["N6W23"], p7["st"], p7["N6W70"], a23,
                           rdiv_na))
        for h, (e, s) in mc.hentries(c["N6W23"], p7["N6W70"], True,
                                     rdiv_na).items():
            L["H.%s" % h] = e
            hs[h] = s
    L["N.cu"] = bool(cu)
    return st, R_, aria, cu
