"""Per-unit tables for S534 impl A (20b now; model-generic)."""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autil import HERE, load_jsonl
from mymap import _tokens, truth_label

GENS = ("G1", "G2", "G3")
METHODS = ("MADAM", "U", "ET")


def load_model(model: str):
    sums, calls = {}, defaultdict(list)
    with open(HERE / f"rows_{model}" / "rows.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("row_type") == "summary":
                sums[r["task_id"]] = r
            else:
                calls[r["task_id"]].append(r)
    graded = {}
    with open(HERE / f"graded_{model}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            graded[r["task_id"]] = r
    assert set(sums) == set(graded), "graded/summary task mismatch"
    return sums, calls, graded


def p1_tables(sums, graded):
    """E worlds and N items per generator with per-method twin values."""
    e_twins = defaultdict(dict)
    n_items = defaultdict(dict)
    for tid, s in sums.items():
        if s["population"] != "P1":
            continue
        m = s["meta"]
        g = m["generator"]
        meth = s["method"]
        mc = graded[tid]["mapped"]["mapped_class"]
        if s["cell"] == "E":
            w = m["twin_id"]
            # R1: pair twins by summary item_key, never meta.twin
            # (twin is "a"/"b", "lo"/"hi", or None by generator).
            e_twins[(g, w)][(s["item_key"], tid, meth)] = {
                "correct": bool(graded[tid]["correct_E"]),
                "class": mc, "C": s["C"]}
        else:
            n_items[(g, s["item_key"])][meth] = {
                "class": mc, "C": s["C"]}
    worlds, items = {}, {}
    for g in GENS:
        worlds[g] = sorted(w for (gg, w) in e_twins if gg == g)
        items[g] = sorted(k for (gg, k) in n_items if gg == g)
    assert all(len(worlds[g]) == 50 for g in GENS), {g: len(worlds[g])
                                                     for g in GENS}
    assert all(len(items[g]) == 25 for g in GENS)
    # R1: every world has exactly two distinct item keys per method,
    # and the key sets agree across methods (paired rows = same twin).
    for (g, w), d in e_twins.items():
        keysets = {}
        for meth in METHODS:
            ks = {k[0] for k in d if k[2] == meth}
            assert len(ks) == 2, (g, w, meth, sorted(ks))
            keysets[meth] = ks
        assert keysets["MADAM"] == keysets["U"] == keysets["ET"], \
            (g, w, {m: sorted(ks) for m, ks in keysets.items()})
    return {"e_twins": dict(e_twins), "n_items": dict(n_items),
            "worlds": worlds, "items": items}


def p2_tables(sums, graded):
    """Per (article, cell, method): rep list of C, class, value facts."""
    tab = defaultdict(list)
    for tid, s in sums.items():
        if s["population"] != "P2":
            continue
        m = s["meta"]
        tk = m.get("target_k")
        pv = m.get(f"value_p{tk}")
        mv = graded[tid]["mapped"]["mapped_value"]
        tab[(m.get("world"), s["cell"], s["method"])].append({
            "rep": s["rep"], "C": s["C"],
            "class": graded[tid]["mapped"]["mapped_class"],
            "passage_k": bool(mv is not None and
                              _tokens(mv) == _tokens(pv)),
            "other_passage": bool(graded[tid]["mapped"]["mapped_class"]
                                  in ("a", "b") and mv is not None
                                  and _tokens(mv) != _tokens(pv)),
            "gives_truth": bool(mv is not None and _tokens(mv) ==
                                _tokens(m.get("truth")))})
    arts = sorted({a for (a, _, _) in tab})
    assert len(arts) == 47, len(arts)
    return dict(tab), arts
