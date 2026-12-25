"""Row grading -> analysis structures (spec 1,2)."""
from tx import legn_class, qd_class, costs
def grade_legn(rec, tasks, H, max_tokens):
    aria = {}
    for (k, rep), r in rec["unique"].items():
        t = tasks.get(k)
        if t is None:
            raise AssertionError("unknown key " + str(k))
        m = t.get("meta", {})
        assert r.get("thinking") == "on", "thinking " + str(k)
        a1, a2 = m["a1"], m["a2"]
        edit, arm = m["edit"], m["arm"]
        aid = ("Q%03d" % int(m["question_ID"])) if "question_ID" in m and \
            str(k).startswith("arbn3c23_") else str(int(m["pageid"]))
        cls, content, nofin = legn_class(r.get("text"), a1, a2, rec["gpt"], H)
        C, Rv, A, ns = costs(r)
        cap = r.get("finish_reason") == "length" or \
            int(r["completion_tokens"]) >= max_tokens
        from ln import amap
        tgt = amap(m["value_p%d" % int(m["target_k"])], a1, a2, H)
        want = "a1" if tgt == "a1" else "a2"
        aria.setdefault(aid, {}).setdefault((arm, edit), []).append(
            {"b": {"C": C, "R": Rv, "A": A}, "capped": cap,
             "fol": (cls == want and not cap),
             "val": (cls in ("a1", "a2") and not cap), "cls": cls,
             "tgt": tgt, "flags": m.get("flags", []), "content": content})
    return aria
def grade_qd(rec, tasks, H, max_tokens, frozen=False):
    out = {}
    for (k, rep), r in rec["unique"].items():
        t = tasks.get(k)
        if t is None:
            raise AssertionError("unknown key " + str(k))
        m = t.get("meta", {})
        g, s, arm = m["generator"], m["stratum"], m["arm"]
        cls, content = qd_class(r.get("text"), m["candidates"], rec["gpt"], H, frozen)
        C, Rv, A, ns = costs(r)
        cap = r.get("finish_reason") == "length" or int(r["completion_tokens"]) >= max_tokens
        key = None
        if arm in ("CR-Q-1", "CR-Q-2") and s in ("N", "M"):
            vs = [str(m["candidates"]["a"]), str(m["candidates"]["b"])]
            if vs[0] != vs[1]:
                f = [float(v.replace(",", "")) for v in vs]
                assert f[0] != f[1] and str(m.get("first_listed_value")) in vs
                key = "a" if f.index(min(f)) == 0 else "b"
        elif arm in ("DA-1", "DA-2", "P-1", "PD-Q-1"):
            fl = str(m.get("first_listed_value"))
            if fl == str(m["candidates"]["a"]):
                key = "a"
            elif fl == str(m["candidates"]["b"]):
                key = "b"
        w = r.get("doc", t.get("doc"))
        out.setdefault((g, s, w, arm), []).append(
            {"cls": cls, "content": content, "b": {"C": C, "R": Rv, "A": A},
             "cap": cap, "key": key, "nosplit": ns, "rep": rep, "tkey": k})
    return out
def _armd(rs):
    r0 = rs[0]
    return {"C": r0["b"]["C"], "R": r0["b"]["R"], "A": r0["b"]["A"],
            "cap": r0["cap"]}
def qcells(graded, x, y, strata, gens):
    cells = {"miss": 0}
    for g in gens:
        ws = {}
        for (gg, s, w, arm), rs in graded.items():
            if gg != g or s not in strata or arm not in (x, y):
                continue
            ws.setdefault(w, {})[arm] = rs
        worlds = []
        for w, d in ws.items():
            if x not in d or y not in d:
                cells["miss"] += 1
                continue
            worlds.append({x: _armd(d[x]), y: _armd(d[y])})
        cells[g] = {"worlds": worlds}
    return cells
def qshare_cells(graded, arm, strata, gens, mode):
    cells = {"miss": 0}
    for g in gens:
        worlds = []
        for (gg, s, w, a), rs in graded.items():
            if gg != g or s not in strata or a != arm:
                continue
            r0 = rs[0]
            if mode == "F":
                ok = r0["cls"] in ("a", "b") and r0["cls"] == r0["key"]
            else:
                ok = r0["cls"] in ("a", "b")
            worlds.append({arm: {"ind": 1.0 if (ok and not r0["cap"]) else 0.0}})
        cells[g] = {"worlds": worlds}
    return cells
