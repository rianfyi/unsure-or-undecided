"""Implementation B derivation of S531 P1/P2 estimands (S534)."""
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as C
import b_map as M

SENT_OTHER = "ZZZQZX"
SENT_CAPPED = "ZZZQZXCAP"
DRAWS = 10000


def grade_all(model):
    """Grade every summary with B's mapping + frozen chains.

    Returns dict task_id -> record with B classes, correctness, cost.
    """
    summaries, calls = C.load_rows(model)
    tasks = {}
    with open(C.TASKS_JSONL, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                tasks[r["task_id"]] = r
    recs = {}
    for tid, s in summaries.items():
        pop = s["population"]
        method = s["method"]
        gpt = M.is_gpt_oss(s.get("model_key"))
        cands = list(s["candidates"])
        full = s.get("final_text") or ""
        vis = s.get("visible_answer") or ""
        if gpt:
            visible_ok = M.FINAL_MARK in full
        else:
            visible_ok = "</think>" in full
        fcalls = {c["call_id"]: c for c in calls.get(tid, [])}
        fcall = fcalls.get(s["final_call_id"], {})
        seg = M.native_segment(vis, method, pop) if visible_ok else None
        t = tasks.get(tid, {})
        tmeta = t.get("meta", s.get("meta", {}))
        mapped = M.map_answer_text(seg, cands,
                                   capped=bool(fcall.get("capped")),
                                   population=pop, meta=tmeta)
        cls = mapped["mapped_class"]
        flag = {"a": cands[0], "b": cands[1],
                "abstention": "CONFLICT", "capped": SENT_CAPPED,
                "other": SENT_OTHER}[cls]
        canon_text = M.canonical_input(
            flag if seg is not None or mapped["capped"] else None,
            full, gpt, pop)
        if pop == "P2":
            task = {"meta": tmeta, "population": "P2"}
            canon_cls, _, _ = M.grade_p2_chain(canon_text, task, gpt)
            plain_cls, _, _ = M.grade_p2_chain(full, task, gpt)
        else:
            canon_cls, _ = M.grade_p1_plain(canon_text, gpt, cands)
            plain_cls, _ = M.grade_p1_plain(full, gpt, cands)
        tlab = M.truth_label(tmeta.get("truth"), cands)
        correct = (cls == tlab) if tlab is not None else None
        recs[tid] = {
            "population": pop, "method": method, "cell": s["cell"],
            "rep": s["rep"], "item_key": s["item_key"],
            "generator": tmeta.get("generator"),
            "twin_id": tmeta.get("twin_id"), "truth_label": tlab,
            "mapped": cls, "mapped_value": mapped["mapped_value"],
            "canonical": canon_cls, "plain": plain_cls,
            "correct": correct, "capped": mapped["capped"],
            "C": s["C"], "calls": s["calls"],
            "completion": s["completion_tokens"],
            "reasoning": s["reasoning_tokens"],
            "stop_reason": s.get("stop_reason"),
            "runner_mapped": s["grade"]["mapped_class"],
            "runner_canon": s["grade"]["canonical_grade"]["class"],
        }
    return recs


def boot_indices(units_by_gs):
    """Paired draws: G1, G2, G3 order; same indices for every method."""
    rng = np.random.default_rng(C.BOOT_SEED)
    idx = {}
    for gen in C.GENERATORS:
        for stratum in ("E", "N"):
            units = units_by_gs.get((gen, stratum), [])
            n = len(units)
            idx[(gen, stratum)] = rng.integers(
                0, n, size=(DRAWS, n)) if n else np.zeros((DRAWS, 0),
                                                         dtype=int)
    return idx


def boot_share(vals_by_gs, idx):
    """Percentile CI for a share; vals aligned with units_by_gs order."""
    stars = np.zeros(DRAWS)
    for gen in C.GENERATORS:
        for stratum in ("E", "N"):
            key = (gen, stratum)
            v = np.asarray(vals_by_gs.get(key, []), dtype=float)
            if len(v) == 0:
                continue
            stars = stars + np.mean(v[idx[key]], axis=1)
    gm = {k: float(np.mean(v)) for k, v in vals_by_gs.items() if len(v)}
    th = sum(gm.values()) / len(gm)
    stars = stars / len(gm)
    lo, hi = np.percentile(stars, [2.5, 97.5])
    return th, float(lo), float(hi)


def boot_diff(a_by_gs, b_by_gs, idx):
    """Basic CI for a paired difference of shares (same units)."""
    stars = np.zeros(DRAWS)
    for gen in C.GENERATORS:
        for stratum in ("E", "N"):
            key = (gen, stratum)
            a = np.asarray(a_by_gs.get(key, []), dtype=float)
            b = np.asarray(b_by_gs.get(key, []), dtype=float)
            if len(a) == 0:
                continue
            stars = stars + np.mean(a[idx[key]], axis=1) - np.mean(
                b[idx[key]], axis=1)
    gm_a = {k: float(np.mean(v)) for k, v in a_by_gs.items() if len(v)}
    gm_b = {k: float(np.mean(v)) for k, v in b_by_gs.items() if len(v)}
    th = sum(gm_a.values()) / len(gm_a) - sum(gm_b.values()) / len(gm_b)
    stars = stars / len(gm_a)
    qlo, qhi = np.percentile(stars, [2.5, 97.5])
    return th, 2 * th - float(qhi), 2 * th - float(qlo)


def boot_logratio(lr_by_gs, idx, strata=("E", "N")):
    """Basic CI for a log cost ratio; exponentiate after."""
    stars = np.zeros(DRAWS)
    ng = 0
    for gen in C.GENERATORS:
        acc = np.zeros(DRAWS)
        wsum = 0.0
        for stratum, w in (("E", 2.0 / 3.0), ("N", 1.0 / 3.0)):
            if stratum not in strata:
                continue
            key = (gen, stratum)
            v = np.asarray(lr_by_gs.get(key, []), dtype=float)
            if len(v) == 0:
                continue
            acc = acc + w * np.mean(v[idx[key]], axis=1)
            wsum += w
        if wsum > 0:
            stars = stars + acc / wsum
            ng += 1
    parts = []
    for gen in C.GENERATORS:
        sub = []
        for stratum, w in (("E", 2.0 / 3.0), ("N", 1.0 / 3.0)):
            if stratum not in strata:
                continue
            v = lr_by_gs.get((gen, stratum), [])
            if len(v):
                sub.append((w, float(np.mean(v))))
        if sub:
            ws = sum(w for w, _ in sub)
            parts.append(sum(w * m for w, m in sub) / ws)
    th = sum(parts) / len(parts)
    stars = stars / ng
    qlo, qhi = np.percentile(stars, [2.5, 97.5])
    return math.exp(th), math.exp(2 * th - float(qhi)), \
        math.exp(2 * th - float(qlo)), th


def p1_units(recs):
    """Units per (generator, stratum): E worlds (twin_ids), N items."""
    units = {}
    for gen in C.GENERATORS:
        ew = sorted({r["twin_id"] for r in recs.values()
                     if r["population"] == "P1" and r["cell"] == "E"
                     and r["generator"] == gen})
        ni = sorted({r["item_key"] for r in recs.values()
                     if r["population"] == "P1" and r["cell"] == "N"
                     and r["generator"] == gen})
        units[(gen, "E")] = ew
        units[(gen, "N")] = ni
    return units


def est(eid, model, pop, cell, method, quantity, n_units, n_rows,
        point, lo, hi):
    return {"id": eid, "model": model, "population": pop,
            "stratum_or_cell": cell, "method": method, "quantity": quantity,
            "n_units": n_units, "n_rows": n_rows, "point": point,
            "lo": lo, "hi": hi}


def p1_estimands(model, recs):
    """B1-B5 estimands for one model."""
    out = []
    units = p1_units(recs)
    idx = boot_indices(units)
    by_m = {}
    for tid, r in recs.items():
        if r["population"] == "P1":
            by_m.setdefault(r["method"], {})[tid] = r
    # --- B1: E world failure per method; diffs in points. ---
    fail = {}
    for method in C.P1_METHODS:
        vals = {}
        for gen in C.GENERATORS:
            wv = []
            for w in units[(gen, "E")]:
                twins = [r for r in by_m[method].values()
                         if r["twin_id"] == w]
                wv.append(0.0 if (len(twins) == 2 and
                                  all(t["correct"] for t in twins)) else 1.0)
            vals[(gen, "E")] = wv
        fail[method] = vals
        th, lo, hi = boot_share(vals, idx)
        out.append(est("B1", model, "P1", "E", method,
                       "E_world_failure_rate", 150, 300, th, lo, hi))
    for other in ("ET", "U"):
        a, b = fail["MADAM"], fail[other]
        th, lo, hi = boot_diff(a, b, idx)
        out.append(est("B1", model, "P1", "E", "MADAM-%s" % other,
                       "E_world_failure_diff_pp", 150, 600,
                       th * 100, lo * 100, hi * 100))
    # --- B2: E twin-level rates (world-averaged for the bootstrap). ---
    b2q = [("E_wrong_value_rate", lambda r: r["mapped"] in ("a", "b") and
            r["mapped"] != r["truth_label"]),
           ("E_unnecessary_abstention_rate",
            lambda r: r["mapped"] == "abstention"),
           ("E_other_share", lambda r: r["mapped"] == "other"),
           ("E_capped_share", lambda r: r["capped"])]
    for method in C.P1_METHODS:
        for qname, fn in b2q:
            vals = {}
            for gen in C.GENERATORS:
                wv = []
                for w in units[(gen, "E")]:
                    twins = [r for r in by_m[method].values()
                             if r["twin_id"] == w]
                    wv.append(sum(1.0 for t in twins if fn(t)) / 2.0)
                vals[(gen, "E")] = wv
            th, lo, hi = boot_share(vals, idx)
            out.append(est("B2", model, "P1", "E", method, qname,
                           150, 300, th, lo, hi))
    # --- B3: N item shares. ---
    b3q = [("N_abstention_share", lambda r: r["mapped"] == "abstention"),
           ("N_committed_value_share", lambda r: r["mapped"] in ("a", "b")),
           ("N_other_share", lambda r: r["mapped"] == "other"),
           ("N_capped_share", lambda r: r["capped"])]
    for method in C.P1_METHODS:
        for qname, fn in b3q:
            vals = {}
            for gen in C.GENERATORS:
                iv = []
                for item in units[(gen, "N")]:
                    rs = [r for r in by_m[method].values()
                          if r["item_key"] == item]
                    assert len(rs) == 1
                    iv.append(1.0 if fn(rs[0]) else 0.0)
                vals[(gen, "N")] = iv
            th, lo, hi = boot_share(vals, idx)
            out.append(est("B3", model, "P1", "N", method, qname,
                           75, 75, th, lo, hi))
    # --- B4: cost ratios per stratum and pooled. ---
    for pair in (("MADAM", "U"), ("MADAM", "ET"), ("ET", "MADAM")):
        x_m, y_m = pair
        lr = {}
        for gen in C.GENERATORS:
            ew = []
            for w in units[(gen, "E")]:
                tx = {r["item_key"]: r for r in by_m[x_m].values()
                      if r["twin_id"] == w}
                ty = {r["item_key"]: r for r in by_m[y_m].values()
                      if r["twin_id"] == w}
                assert set(tx) == set(ty) and len(tx) == 2
                ew.append(sum(math.log(tx[k]["C"] / ty[k]["C"])
                              for k in tx) / 2.0)
            lr[(gen, "E")] = ew
            nw = []
            for item in units[(gen, "N")]:
                rx = [r for r in by_m[x_m].values()
                      if r["item_key"] == item][0]
                ry = [r for r in by_m[y_m].values()
                      if r["item_key"] == item][0]
                nw.append(math.log(rx["C"] / ry["C"]))
            lr[(gen, "N")] = nw
        name = "%s/%s" % pair
        for stratum, nunits, nrows in (("E", 150, 300), ("N", 75, 75),
                                       ("pooled", 225, 375)):
            st = (stratum,) if stratum != "pooled" else ("E", "N")
            th, lo, hi, _ = boot_logratio(lr, idx, strata=st)
            out.append(est("B4", model, "P1", stratum, name, "cost_ratio",
                           nunits, nrows, th, lo, hi))
    # --- B5: calls and tokens per method x stratum (descriptive). ---
    for method in C.P1_METHODS:
        for stratum, itemsel in (
                ("E", lambda r: r["cell"] == "E"),
                ("N", lambda r: r["cell"] == "N")):
            rows = [r for r in by_m[method].values() if itemsel(r)]
            calls = sorted(r["calls"] for r in rows)
            comp = sum(r["completion"] for r in rows) / len(rows)
            reas = sum(r["reasoning"] for r in rows) / len(rows)
            n = len(rows)
            out.append(est("B5", model, "P1", stratum, method,
                           "calls_mean", n, n,
                           sum(calls) / n, None, None))
            out.append(est("B5", model, "P1", stratum, method,
                           "calls_median", n, n,
                           float(calls[n // 2]) if n % 2 else
                           (calls[n // 2 - 1] + calls[n // 2]) / 2.0,
                           None, None))
            out.append(est("B5", model, "P1", stratum, method,
                           "calls_max", n, n, max(calls), None, None))
            out.append(est("B5", model, "P1", stratum, method,
                           "completion_tokens_mean", n, n, comp, None, None))
            out.append(est("B5", model, "P1", stratum, method,
                           "reasoning_tokens_mean", n, n, reas, None, None))
    # --- B5: MADAM stop reasons as counts. ---
    for stratum, itemsel in (("E", lambda r: r["cell"] == "E"),
                             ("N", lambda r: r["cell"] == "N")):
        rows = [r for r in by_m["MADAM"].values() if itemsel(r)]
        reasons = {}
        for r in rows:
            reasons[r["stop_reason"]] = reasons.get(r["stop_reason"], 0) + 1
        for reason, cnt in sorted(reasons.items(), key=lambda kv: str(kv[0])):
            out.append(est("B5", model, "P1", stratum, "MADAM",
                           "stop_reason_count:%s" % reason,
                           len(rows), len(rows), cnt, None, None))
    return out, units, idx, by_m


def p2_estimands(model, recs):
    """W1-W4 paired-t cost ratios, agree_1 shares, conflict class shares."""
    from scipy.stats import t as tdist
    out = []
    cells = {}
    for tid, r in recs.items():
        if r["population"] == "P2":
            cells.setdefault(
                (r["item_key"], r["method"], r["cell"]), []).append(r)
    y = {}
    for key, rs in cells.items():
        mean_c = sum(r["C"] for r in rs) / len(rs)
        y[key] = (math.log(mean_c), len(rs))
    arts = sorted({k[0] for k in cells})

    def ratio(a_key, b_key, wid, label):
        """Paired-t ratio of exp-mean-log-cost a over b, complete articles."""
        ds, nrep = [], 0
        for art in arts:
            if (art,) + a_key in y and (art,) + b_key in y:
                ds.append(y[(art,) + a_key][0] - y[(art,) + b_key][0])
                nrep += y[(art,) + a_key][1] + y[(art,) + b_key][1]
        n = len(ds)
        mean = sum(ds) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in ds) / (n - 1))
        q = float(tdist.ppf(0.975, n - 1))
        half = q * sd / math.sqrt(n)
        out.append(est(wid, model, "P2", label[1], label[0],
                       "cost_ratio_paired_t", n, nrep,
                       math.exp(mean), math.exp(mean - half),
                       math.exp(mean + half)))
        return n

    n1 = ratio(("MADAM", "conflict"), ("AG", "agree_1"), "W1",
               ("MADAM/AG", "conflict/agree_1"))
    n2 = ratio(("MADAM", "conflict"), ("ET", "conflict"), "W2",
               ("MADAM/ET", "conflict"))
    n3 = ratio(("MADAM", "conflict"), ("MADAM", "agree_1"), "W3",
               ("MADAM/MADAM", "conflict/agree_1"))
    n4a = ratio(("ET", "conflict"), ("ET", "agree_1"), "W4",
                ("ET/ET", "conflict/agree_1"))
    n4b = ratio(("U", "conflict"), ("AG", "agree_1"), "W4",
                ("U/AG", "conflict/agree_1"))
    # agree_1 known-value shares for MADAM and ET (descriptive).
    for method in ("MADAM", "ET"):
        rs = [r for r in recs.values() if r["population"] == "P2"
              and r["method"] == method and r["cell"] == "agree_1"]
        hit = sum(1 for r in rs if r["mapped"] == r["truth_label"]
                  and r["mapped"] in ("a", "b"))
        out.append(est("Wagree", model, "P2", "agree_1", method,
                       "agree1_known_value_share", 47, len(rs),
                       hit / len(rs), None, None))
    # Conflict answer-class shares per method (descriptive).
    for method in ("MADAM", "ET", "U"):
        rs = [r for r in recs.values() if r["population"] == "P2"
              and r["method"] == method and r["cell"] == "conflict"]
        n = len(rs)
        shares = {
            "conflict_abstention_share": sum(
                1 for r in rs if r["mapped"] == "abstention"),
            "conflict_passage_k_share": sum(
                1 for r in rs if r["mapped"] in ("a", "b") and
                r["mapped"] == r["truth_label"]),
            "conflict_other_passage_share": sum(
                1 for r in rs if r["mapped"] in ("a", "b") and
                r["mapped"] != r["truth_label"]),
            "conflict_other_share": sum(
                1 for r in rs if r["mapped"] == "other"),
            "conflict_capped_share": sum(1 for r in rs if r["capped"]),
        }
        for qname, cnt in shares.items():
            out.append(est("Wconf", model, "P2", "conflict", method, qname,
                           47, n, cnt / n, None, None))
    return out


CSV_COLS = ["id", "model", "population", "stratum_or_cell", "method",
            "quantity", "n_units", "n_rows", "point", "lo", "hi"]


def derive_model(model):
    recs = grade_all(model)
    p1, units, idx, by_m = p1_estimands(model, recs)
    p2 = p2_estimands(model, recs)
    agree = {}
    for r in recs.values():
        a = agree.setdefault(r["method"], [0, 0, 0, 0])
        a[1] += 1
        a[0] += (r["mapped"] == r["runner_mapped"])
        a[3] += 1
        a[2] += (r["canonical"] == r["runner_canon"])
    nunits = {"E": {g: len(units[(g, "E")]) for g in C.GENERATORS},
              "N": {g: len(units[(g, "N")]) for g in C.GENERATORS}}
    return {"estimands": p1 + p2, "n_summaries": len(recs),
            "units": nunits, "agreement": agree}


def main():
    models = []
    for model in ("anchor", "20b", "120b"):
        base = os.path.join(C.DERIVE, "rows_%s" % model)
        if os.path.exists(os.path.join(base, "DONE")):
            models.append(model)
    print("models with DONE:", models)
    all_est = []
    payload = {"implementation": "B", "models": {}}
    for model in models:
        res = derive_model(model)
        payload["models"][model] = res
        all_est.extend(res["estimands"])
        print(model, "estimands:", len(res["estimands"]),
              "agreement:", res["agreement"])
    with open(os.path.join(C.DERIVE, "pb_B.json"), "w",
              encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    with open(os.path.join(C.DERIVE, "pb_B.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        for e in all_est:
            row = {k: ("" if e[k] is None else e[k]) for k in CSV_COLS}
            w.writerow(row)
    print("wrote pb_B.json and pb_B.csv with", len(all_est), "rows")


if __name__ == "__main__":
    main()
