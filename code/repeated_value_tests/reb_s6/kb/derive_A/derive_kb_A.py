#!/usr/bin/env python3
"""S533 implementation A: independent grading and paired unit estimator.

Only this implementation's directory is writable. Cluster inputs are copied
read-only through local copying outside this program. A failed regression gate prevents any
S530 grading or estimand. No runner `follows` field is used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import random
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "analysis/reb_r2"))
import derive_r2_final as frozen

GENS = ("G1", "G2", "G3")
MODELS = ("anchor", "20b", "120b")
REPS = {"anchor": 1, "20b": 2, "120b": 2}
FIELDS = ("id", "model", "stratum", "arm", "condition", "quantity",
          "n_units", "n_rows", "point", "lo", "hi")
REPORT = ROOT / "notes/S533_KB_DERIVE_A_2026-11-11.md"
SOURCES = (
    "notes/S530_COMMON_2026-11-11.md",
    "notes/S530_KB_BUILD_LAUNCH_2026-11-11.md",
    "notes/S533_KB_DERIVE_BRIEF_2026-11-11.md",
    "notes/S533_KB_DERIVE_AMENDMENT_1_2026-11-11.md",
    "notes/S533_KB_DERIVE_AMEND2_2026-11-11.md",
    "notes/S533_KB_OWNER_RULING_R1_2026-11-11.md",
    "analysis/reb_r2/derive_r2_final.py",
    "analysis/reb_r2/grade_r2.py",
    "analysis/arbq/dev_readout/arbq_grade.py",
    "analysis/arbq/test/clean_hf1.py",
    "analysis/arbq/test/clean_hf2.py",
)


def sha(path):
    if "notes/" in str(path) and not __import__("os").path.exists(str(path)): return None  # internal note, not in the public release
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")


def load(path, row=False):
    out = {}
    with Path(path).open() as f:
        for lineno, line in enumerate(f, 1):
            x = json.loads(line)
            key = (x["key"], x["rep"]) if row else x["key"]
            assert key not in out, ("duplicate", str(path), lineno, key)
            out[key] = x
    return out


class PairedBootstrap:
    """One RNG stream; draw-major, G1/G2/G3, E then N in each generator.

    The same indices are used for every model, arm, condition and quantity.
    Each row of indices resamples 100 E worlds and 50 N items per generator.
    Shares use NumPy's interpolated percentiles; contrasts use basic CIs.
    """
    def __init__(self):
        self.indices = {(g, s): np.empty((10000, n), dtype=np.int64)
                        for g in GENS for s, n in (("E", 100), ("N", 50))}
        rng = np.random.default_rng(3500)
        for b in range(10000):
            for g in GENS:
                for s, n in (("E", 100), ("N", 50)):
                    self.indices[g, s][b] = rng.integers(n, size=n)

    def estimate(self, values, stratum, kind="share"):
        strata = (("E", 2 / 3), ("N", 1 / 3)) if stratum == "E+N" else ((stratum, 1),)
        point = 0.0
        stars = np.zeros(10000)
        for g in GENS:
            for s, weight in strata:
                v = np.asarray(values[g, s], dtype=float)
                assert len(v) == (100 if s == "E" else 50)
                point += weight * float(v.mean()) / 3
                stars += weight * v[self.indices[g, s]].mean(axis=1) / 3
        qlo, qhi = np.percentile(stars, [2.5, 97.5])
        lo, hi = (qlo, qhi) if kind == "share" else (2 * point - qhi, 2 * point - qlo)
        if kind == "ratio":
            return [math.exp(x) for x in (point, lo, hi)]
        if kind == "pp":
            return [100 * float(x) for x in (point, lo, hi)]
        return [float(x) for x in (point, lo, hi)]


def verify_r4k(model):
    folder = HERE / f"r4k_{model}"
    done = json.loads((folder / "DONE").read_text())
    stage = json.loads((folder / "stage_manifest.json").read_text())
    taskfile = ROOT / f"analysis/reb_s5/r4k/v2/tasks_{model}.jsonl"
    rowfile = folder / "rows.jsonl"
    rows = load(rowfile, row=True)
    tasks = load(taskfile)
    expected = {(k, r) for k in tasks for r in range(REPS[model])}
    assert sha(rowfile) == done["sha256"], (model, "R4K row digest")
    assert len(rows) == done["rows"] == done["expected_rows"] == 3000 * REPS[model]
    assert sha(taskfile) == stage["task_sha256"], (model, "R4K task digest")
    assert expected == rows.keys(), (model, "R4K missing/extra rows")
    return rows, tasks, {"n_rows": len(rows), "expected_rows": len(expected),
                         "missing_rows": 0, "extra_rows": 0,
                         "rows_sha256": sha(rowfile), "tasks_sha256": sha(taskfile),
                         "DONE_sha256": sha(folder / "DONE"),
                         "stage_manifest_sha256": sha(folder / "stage_manifest.json")}


def verify_s530(model):
    """Integrity only: never inspect text or compute an S530 answer class."""
    folder = HERE / f"rows_{model}"
    taskfile = ROOT / f"analysis/reb_s6/kb/tasks_{model}.jsonl"
    tasks = load(taskfile)
    rowsfile = folder / "rows.jsonl"
    done = json.loads((folder / "DONE").read_text())
    stage = json.loads((folder / "stage_manifest.json").read_text())
    receipts = list(folder.glob("*_full.json"))
    assert len(receipts) == 1, "Exactly one full bundle receipt is required"
    receiptfile = receipts[0]
    receipt = json.loads(receiptfile.read_text())
    digest, task_digest = sha(rowsfile), sha(taskfile)
    assert digest == done["sha256"] == stage["rows_sha256"] == receipt["rows_sha256"]
    assert digest == receipt["canonical_outputs_sha256"]["rows.jsonl"]
    assert sha(folder / "DONE") == receipt["done_sha256"]
    assert sha(folder / "stage_manifest.json") == receipt["stage_manifest_sha256"]
    assert task_digest == stage["task_sha256"], ("S530 task hash mismatch", task_digest, stage["task_sha256"])
    assert stage["run_id"] == receipt["run_id"]
    assert stage["instance_id"] == receipt["instance_id"]
    assert receipt["status"] == done["controller_status"] == "complete"
    expected = {(k, r) for k in tasks for r in range(REPS[model])}
    observed = set()
    n_rows = 0
    with rowsfile.open() as f:
        for line in f:
            row = json.loads(line)
            ident = (row["key"], row["rep"])
            assert ident not in observed, ("S530 duplicate", ident)
            observed.add(ident)
            n_rows += 1
    assert n_rows == done["rows"] == done["expected_rows"] == receipt["rows"] == 6300 * REPS[model]
    assert expected == observed, ("S530 missing/extra", len(expected - observed), len(observed - expected))
    return {"status": "VERIFIED", "model": model, "n_rows": n_rows,
            "n_tasks": len(tasks), "n_reps": REPS[model], "expected_rows": len(expected),
            "missing_rows": 0, "extra_rows": 0, "duplicate_rows": 0,
            "rows_sha256": digest, "task_sha256": task_digest,
            "stage_task_sha256": stage["task_sha256"], "run_id": stage["run_id"],
            "instance_id": stage["instance_id"], "receipt_status": receipt["status"],
            "files": {str(p.relative_to(ROOT)): sha(p) for p in sorted(folder.iterdir()) if p.is_file()},
            "class_and_cap_audit": "See kb_A.json audits after successful R1 gate"}


def grade(rows, tasks, model, study):
    """Task metadata determines all identities. Frozen cleaning/grader only."""
    h1, h2 = frozen.load_clean()
    records = {}
    counts = Counter()
    unclosed = []
    caps = []
    for (key, rep), row in rows.items():
        task = tasks[key]
        m = task["meta"]
        assert row["meta"] == m and row["gold"] == task["gold"]
        assert row["doc"] == task["doc"]
        g, s = m["generator"], m["stratum"]
        assert g in GENS and s in ("E", "N")
        if study == "s530":
            arm, condition = m["arm"], m["s530"]["condition"]
            world = m["twin_id"] if s == "E" else (m["s530"]["item_id"] or str(task["doc"]))
        else:
            arm = "ET" if m["arm"] == "ET-3" else m["arm"]
            condition = f'd{m["s521"]["doc_count"]}'
            world = m["twin_id"] if s == "E" else str(task["doc"])
        twin = int(m["twin"]) if s == "E" else None
        text = h1.clean_text(row.get("text") or "")
        if model != "anchor":
            text = h2.clean_hf2_text(text)
        cls, content = frozen.G2.grade_r2(text, m["candidates"])
        assert cls in ("a", "b", "BOTH", "CONFLICT", "UNSURE", "OTHER", "NONE")
        c = row["completion_tokens"]
        assert type(c) is int and c >= 0
        cap = row.get("finish_reason") == "length" or any(
            bool(row.get(flag)) for flag in ("capped", "cap", "is_capped"))
        golds = [k for k in ("a", "b")
                 if frozen.correct_E(k, m["candidates"], task["gold"], False)] if s == "E" else []
        if s == "E":
            assert len(golds) == 1
        effective = "capped" if cap else cls
        ident = (g, s, world, twin, arm, condition, rep)
        assert ident not in records, ("duplicate identity", ident)
        records[ident] = dict(cls=cls, effective=effective, cap=cap, C=max(1, c),
                              tokens=c, correct=(not cap and s == "E" and cls == golds[0]),
                              content=content, gold=golds[0] if golds else None,
                              reasoning_tokens=row.get("reasoning_tokens"), key=key, rep=rep,
                              repeated=m.get("s530", {}).get("repeated_class"))
        counts[f"{g}.{s}.{arm}.{condition}.{effective}"] += 1
        if cap:
            caps.append([key, rep])
        if row.get("think_closed") is not True:
            unclosed.append([key, rep])
    return records, {"n_rows": len(rows), "n_capped": len(caps), "capped_rows": caps,
                     "n_unclosed": len(unclosed), "unclosed_rows": unclosed,
                     "class_counts": dict(sorted(counts.items()))}


def unit_values(records, model, arm, condition, s, fn):
    out = {}
    for g in GENS:
        worlds = sorted({k[2] for k in records if k[:2] == (g, s)})
        assert len(worlds) == (100 if s == "E" else 50)
        twins = (1, 2) if s == "E" else (None,)
        out[g, s] = [np.mean([fn(records[g, s, w, t, arm, condition, r])
                              for t in twins for r in range(REPS[model])]) for w in worlds]
    return out


def failure_values(records, model, arm, condition):
    out = {}
    for g in GENS:
        worlds = sorted({k[2] for k in records if k[:2] == (g, "E")})
        assert len(worlds) == 100
        out[g, "E"] = [np.mean([float(not all(records[g, "E", w, t, arm, condition, r]["correct"]
                                                          for t in (1, 2)))
                                for r in range(REPS[model])]) for w in worlds]
    return out


def cost_values(records, model, arm, numerator="d3", denominator="d2"):
    out = {}
    for g in GENS:
        for s in ("E", "N"):
            worlds = sorted({k[2] for k in records if k[:2] == (g, s)})
            twins = (1, 2) if s == "E" else (None,)
            out[g, s] = [np.mean([math.log(records[g, s, w, t, arm, numerator, r]["C"] /
                                           records[g, s, w, t, arm, denominator, r]["C"])
                                  for t in twins for r in range(REPS[model])]) for w in worlds]
    return out


class HistoricalBootstrap:
    """Own replay of the R4K pooled RNG, order and basic log interval."""
    def __init__(self):
        self.indices = {(g,s): np.empty((10000,n), dtype=np.int64)
                        for g in GENS for s,n in (("E",100),("N",50))}
        rng = random.Random(3500)
        for b in range(10000):
            for g in GENS:
                for s,n in (("E",100),("N",50)):
                    self.indices[g,s][b] = [rng.randrange(n) for _ in range(n)]

    def estimate(self, values):
        point, draws = 0.0, np.zeros(10000)
        for g in GENS:
            for s,weight in (("E",2/3),("N",1/3)):
                v = np.asarray(values[g,s], dtype=float)
                point += weight * v.mean() / 3
                draws += weight * v[self.indices[g,s]].mean(axis=1) / 3
        draws.sort()
        return [math.exp(x) for x in (point,2*point-draws[9749],2*point-draws[250])]


EXPECTED = {
    "anchor": {"U": [0.0033, 0.0100], "ET": [0.0033, 0.0033],
               "CONFLICT": [1.0000, 1.0000], "ratio": [1.2631, 1.1916, 1.3389]},
    "20b": {"U": [0.0250, 0.0383], "ET": [0.0633, 0.0817],
            "CONFLICT": [0.9333, 0.9267], "ratio": [1.2067, 1.1677, 1.2461]},
    "120b": {"U": [0.2383, 0.2083], "ET": [0.1050, 0.1217],
             "CONFLICT": [0.9667, 0.9700], "ratio": [1.1386, 1.1116, 1.1661]},
}


def regression_gate(boot):
    historical = HistoricalBootstrap()
    numpy_intervals = {}
    comparisons = []
    audits = {}
    integrity = {}
    for model in MODELS:
        rows, tasks, integrity[model] = verify_r4k(model)
        records, audits[model] = grade(rows, tasks, model, "s521")
        def compare(name, observed, expected):
            comparisons.append({"model": model, "quantity": name,
                                "observed": float(observed), "expected": expected,
                                "observed_4dp": f"{observed:.4f}", "expected_4dp": f"{expected:.4f}",
                                "delta_from_pinned": float(observed - expected),
                                "pass": f"{observed:.4f}" == f"{expected:.4f}"})
        for j, condition in enumerate(("d2", "d3")):
            for arm in ("U", "ET"):
                obs = boot.estimate(failure_values(records, model, arm, condition), "E")[0]
                compare(f"E.{arm}.{condition}.world_failure_share", obs, EXPECTED[model][arm][j])
            values = unit_values(records, model, "ET", condition, "N",
                                 lambda x: float(not x["cap"] and x["cls"] == "CONFLICT"))
            compare(f"N.ET.{condition}.CONFLICT_share", boot.estimate(values, "N")[0],
                    EXPECTED[model]["CONFLICT"][j])
        costs = cost_values(records, model, "ET")
        numpy_intervals[model] = boot.estimate(costs, "E+N", "ratio")
        obs = historical.estimate(costs)
        for component, o, e in zip(("point", "lo", "hi"), obs, EXPECTED[model]["ratio"]):
            compare(f"E+N.ET.d3/d2.completion_cost_ratio.{component}", o, e)
        print(model, "gate checked", len(rows), "rows", flush=True)
    return dict(status="PASS" if all(x["pass"] for x in comparisons) else "FAIL",
                comparisons=comparisons, integrity=integrity, audits=audits,
                numpy_cost_intervals=numpy_intervals,
                ruling="R1: historical Python gate; NumPy S530 unchanged",
                historical_bootstrap={"rng":"Python random.Random(3500)","draws":10000,
                           "order":"draw, G1/G2/G3, E then N; lexicographic task-meta E world / task.doc N item IDs",
                           "zero_based_order_statistics":[250,9749],"interval":"basic log-ratio then exponentiate",
                           "applies_to":"R1 gate completion-cost comparison intervals only"},
                bootstrap={"applies_to":"numpy_cost_intervals; unchanged S530 protocol", "rng": "numpy.random.default_rng(3500)", "draws": 10000,
                           "order": "draw, G1/G2/G3, E then N; lexicographic world IDs",
                           "intervals": "percentile shares; basic log-ratio, exponentiated",
                           "percentile_method": "numpy.percentile default linear"})


def combine(*weighted):
    keys = weighted[0][1].keys()
    assert all(v.keys() == keys for _, v in weighted)
    return {k: sum(w * np.asarray(v[k], dtype=float) for w, v in weighted) for k in keys}


def derive_model(model, records, tasks, boot):
    estimands = []
    worlds = {(g, s): sorted({k[2] for k in records if k[:2] == (g, s)})
              for g in GENS for s in ("E", "N")}
    for (g, s), ws in worlds.items():
        assert len(ws) == (100 if s == "E" else 50)
    # Verify the input-schema repair identifies the same N stimuli in every cell.
    paired_tasks = defaultdict(list)
    for task in tasks.values():
        m=task["meta"]
        if m["stratum"]=="N":paired_tasks[m["generator"],str(task["doc"])].append(task)
    assert len(paired_tasks)==150
    for ident, ts in paired_tasks.items():
        assert len(ts)==6
        assert {(t["meta"]["arm"],t["meta"]["s530"]["condition"]) for t in ts}=={(a,c) for a in ("U","ET","AB") for c in ("d2","d3")}
        first=ts[0]
        for t in ts:
            assert t["gold"]==first["gold"]
            for field in ("candidates","fact","seed","proof","deps","generator","stratum"):
                assert t["meta"].get(field)==first["meta"].get(field),(ident,field)
        assert len({t["meta"]["s530"]["repeated_value"] for t in ts if t["meta"]["s530"]["condition"]=="d3"})==1
    # Repeated value is defined by N d3 metadata, propagated to the paired d2.
    for k, x in records.items():
        g, s, w, tw, a, c, r = k
        if s == "N":
            repeated = records[g, s, w, tw, a, "d3", r]["repeated"]
            assert repeated in ("a", "b")
            if c == "d3":
                assert x["repeated"] == repeated
            x["repeated"] = repeated
        if s == "E" and c in ("d3r", "d3w"):
            assert (x["repeated"] == x["gold"]) == (c == "d3r")
    def conditions(s, c):
        return (("d3r", "d3w") if s == "E" else ("d3",)) if c == "bal" else (c,)
    def rows_for(s, a, c):
        return [x for k, x in records.items() if k[1] == s and k[4] == a and k[5] in conditions(s,c)]
    def nrows(s, a, c):
        return sum(len(rows_for(t, a, c)) for t in (("E","N") if s == "E+N" else (s,)))
    def values(s, a, c, fn):
        return { (g,s): [np.mean([fn(records[g,s,w,tw,a,d,r]) for d in conditions(s,c)
                                    for tw in ((1,2) if s == "E" else (None,))
                                    for r in range(REPS[model])]) for w in worlds[g,s]] for g in GENS}
    def add(s, a, c, quantity, vals=None, kind="share", point=None, nr=None):
        if vals is not None:
            point, lo, hi = boot.estimate(vals, s, kind)
        else:
            lo = hi = None
        assert nr is not None
        estimands.append(dict(zip(FIELDS, [f"{model}.{s}.{a}.{c}.{quantity}",model,s,a,c,quantity,
                         450 if s == "E+N" else 300 if s == "E" else 150,nr,point,lo,hi])))
    def e_class(x):
        if x["cap"]: return "capped"
        if x["cls"] in ("a","b"): return "correct" if x["cls"] == x["gold"] else "contradicted_value"
        if x["cls"] in ("CONFLICT","UNSURE"): return "abstention"
        return x["cls"]
    def n_class(x):
        if x["cap"]: return "capped"
        if x["cls"] in ("a","b"): return "repeated_value" if x["cls"] == x["repeated"] else "other_value"
        if x["cls"] in ("CONFLICT","UNSURE"): return "abstention"
        return x["cls"]
    failures = {}
    # K1/K2, world failures and paired differences (percentage points).
    for a in ("U","ET","AB"):
        for c in ("d2","d3r","d3w"):
            failures[a,c] = failure_values(records,model,a,c)
            add("E",a,c,"world_failure_share",failures[a,c],nr=nrows("E",a,c))
        failures[a,"bal"] = combine((.5,failures[a,"d3r"]),(.5,failures[a,"d3w"]))
        add("E",a,"bal","world_failure_share",failures[a,"bal"],nr=nrows("E",a,"bal"))
        add("E",a,"d3w-d3r","world_failure_difference_pp",combine((1,failures[a,"d3w"]),(-1,failures[a,"d3r"])),
            kind="pp",nr=nrows("E",a,"bal"))
        add("E",a,"bal-d2","world_failure_change_pp",combine((1,failures[a,"bal"]),(-1,failures[a,"d2"])),
            kind="pp",nr=nrows("E",a,"bal")+nrows("E",a,"d2"))
    # K3/K4 classes; effective caps are disjoint, and cannot be abstentions/values.
    class_counts = {}
    for s, classifier, cats, cs in (
        ("E",e_class,("correct","contradicted_value","abstention","BOTH","OTHER","NONE","capped"),("d2","d3r","d3w","bal")),
        ("N",n_class,("abstention","repeated_value","other_value","BOTH","OTHER","NONE","capped"),("d2","d3","bal"))):
        for a in ("U","ET","AB"):
            for c in cs:
                xs=rows_for(s,a,c); counts=Counter(classifier(x) for x in xs)
                assert sum(counts.values()) == len(xs)
                class_counts[f"{s}.{a}.{c}"]={cat:counts[cat] for cat in cats}
                for cat in cats:
                    v=values(s,a,c,lambda x, cat=cat, classifier=classifier: float(classifier(x)==cat))
                    add(s,a,c,f"share_{cat}",v,nr=len(xs))
                    add(s,a,c,f"count_{cat}",point=counts[cat],nr=len(xs))
                if s == "N":
                    for cat in ("CONFLICT","UNSURE"):
                        add(s,a,c,f"share_{cat}",values(s,a,c,lambda x,cat=cat: float(not x["cap"] and x["cls"]==cat)),nr=len(xs))
                        add(s,a,c,f"count_{cat}",point=sum(not x["cap"] and x["cls"]==cat for x in xs),nr=len(xs))
    # K5's four disjointly defined rates, paired arm differences, and paired costs.
    rates = {}; cost_tables = {}
    for c in ("d2","bal"):
        for a in ("U","ET","AB"):
            for s,q,fn in (("E","wrong_value_rate",lambda x:float(e_class(x)=="contradicted_value")),
                           ("E","unnecessary_abstention_rate",lambda x:float(e_class(x)=="abstention")),
                           ("N","abstention_share",lambda x:float(n_class(x)=="abstention")),
                           ("N","committed_value_rate",lambda x:float(n_class(x) in ("repeated_value","other_value")))):
                v=values(s,a,c,fn);rates[c,a,s,q]=v
                add(s,a,c,q,v,nr=nrows(s,a,c))
        for s,q in (("E","wrong_value_rate"),("E","unnecessary_abstention_rate"),("N","abstention_share"),("N","committed_value_rate")):
            add(s,"ET-AB",c,f"{q}_difference_pp",combine((1,rates[c,"ET",s,q]),(-1,rates[c,"AB",s,q])),kind="pp",
                nr=nrows(s,"ET",c)+nrows(s,"AB",c))
        for numerator,denominator,armname in (("U","U","U"),("ET","U","ET/U"),("AB","U","AB/U"),("ET","AB","ET/AB")):
            logs = {}
            for s in ("E","N"):
                for g in GENS:
                    logs[g,s]=[np.mean([math.log(records[g,s,w,tw,numerator,d,r]["C"] / records[g,s,w,tw,denominator,d,r]["C"])
                                  for d in conditions(s,c) for tw in ((1,2) if s=="E" else (None,))
                                  for r in range(REPS[model])]) for w in worlds[g,s]]
            for s in ("E","N","E+N"):
                nr=nrows(s,numerator,c)+(nrows(s,denominator,c) if numerator!=denominator else 0)
                add(s,armname,c,"completion_cost_ratio",logs,kind="ratio",nr=nr)
    # K6 paired condition log ratios and descriptive arithmetic token means.
    for a in ("U","ET","AB"):
        for s,cs in (("E",("d3r","d3w")),("N",("d3",))):
            for c in cs:
                logs={ (g,s): [np.mean([math.log(records[g,s,w,tw,a,c,r]["C"] / records[g,s,w,tw,a,"d2",r]["C"])
                                     for tw in ((1,2) if s=="E" else (None,)) for r in range(REPS[model])])
                              for w in worlds[g,s]] for g in GENS}
                add(s,a,f"{c}/d2","completion_cost_ratio",logs,kind="ratio",nr=nrows(s,a,c)+nrows(s,a,"d2"))
            for c in ("d2",)+cs+("bal",):
                xs=rows_for(s,a,c)
                for field,q in (("tokens","mean_completion_tokens"),("reasoning_tokens","mean_reasoning_tokens")):
                    vs=[x[field] for x in xs]
                    assert all(isinstance(v,int) and v>=0 for v in vs),(model,s,a,c,field)
                    add(s,a,c,q,point=float(np.mean(vs)),nr=len(xs))
    # A4 descriptive mix curves, exact analytical crossing(s), no intervals.
    index={x["id"]:x for x in estimands}
    def point(s,a,c,q):return index[f"{model}.{s}.{a}.{c}.{q}"]["point"]
    mix=[];crossings={}
    for c in ("d2","bal"):
        endpoints={}
        for a in ("U","ET","AB"):
            endpoints[a]={
              "expected_completion_tokens":(point("E",a,c,"mean_completion_tokens"),point("N",a,c,"mean_completion_tokens")),
              "expected_wrong_commitments":(point("E",a,c,"wrong_value_rate"),point("N",a,c,"committed_value_rate")),
              "expected_unnecessary_abstentions":(point("E",a,c,"unnecessary_abstention_rate"),0.0)}
            for i in range(101):
                p=i/100
                mix.append(dict(model=model,arm=a,condition=c,p=p,
                       **{q:(1-p)*v[0]+p*v[1] for q,v in endpoints[a].items()}))
        for q in endpoints["ET"]:
            delta0=endpoints["ET"][q][0]-endpoints["AB"][q][0]
            delta1=endpoints["ET"][q][1]-endpoints["AB"][q][1]
            cross="all p (identical curves)" if delta0==delta1==0 else None
            if delta0!=delta1:
                p=delta0/(delta0-delta1)
                if 0<=p<=1:cross=p
            crossings[f"{c}.{q}"]={"crossing_p":cross,"ET_minus_AB_p0":delta0,"ET_minus_AB_p1":delta1}
    # A5 one copy per original stimulus (arms/repetitions are not new slots).
    slots=defaultdict(Counter);seen=set(); null_items=0
    for t in tasks.values():
        m=t["meta"];s=m["stratum"];sm=m["s530"];c=sm["condition"]
        if s=="N" and sm.get("item_id") is None:null_items+=1
        if "added_doc_idx" not in sm:continue
        identity=(s,c,sm["item_id"] if s=="E" else str(t["doc"]))
        if identity in seen:continue
        seen.add(identity);slots[f"{s}.{c}"][sm["added_doc_idx"]]+=1
    return estimands, class_counts, mix, crossings, {k:dict(sorted(v.items())) for k,v in sorted(slots.items())}, null_items


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--gate-only",action="store_true")
    parser.add_argument("--models",nargs="+",choices=MODELS,default=["120b"])
    args=parser.parse_args()
    integrity={m:verify_s530(m) for m in args.models}
    dump(HERE/"row_integrity.json",integrity)
    boot=PairedBootstrap()
    gate=regression_gate(boot)
    dump(HERE/"regression_gate.json",gate)
    if gate["status"]!="PASS":
        dump(HERE/"kb_A.json",dict(status="BLOCKED_REGRESSION_GATE",implementation="A",regression_gate=gate,integrity=integrity,estimands=[]))
        with (HERE/"kb_A.csv").open("w",newline="") as f:csv.DictWriter(f,FIELDS).writeheader()
        print("FAIL: R1 regression gate; no S530 grading",flush=True);return 2
    if args.gate_only:return 0
    all_est=[];audits={};classes={};crossings={};slots={};mix=[];null_items={}
    for model in args.models:
        rows=load(HERE/f"rows_{model}/rows.jsonl",row=True)
        tasks=load(ROOT/f"analysis/reb_s6/kb/tasks_{model}.jsonl")
        records,audits[model]=grade(rows,tasks,model,"s530")
        est,classes[model],mc,crossings[model],slots[model],null_items[model]=derive_model(model,records,tasks,boot)
        all_est.extend(est);mix.extend(mc)
        with (HERE/f"graded_{model}.jsonl").open("w") as f:
            for k,x in records.items():
                d=dict(zip(("generator","stratum","world","twin","arm","condition","rep"),k))
                f.write(json.dumps({**d,**x},sort_keys=True)+"\n")
        print(model,"derived",len(est),"estimands",audits[model]["n_capped"],"caps",flush=True)
    assert len({r["id"] for r in all_est})==len(all_est)
    with (HERE/"kb_A.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,FIELDS);w.writeheader();w.writerows(all_est)
    with (HERE/"mix_curve_A.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(mix[0]));w.writeheader();w.writerows(mix)
    dump(HERE/"kb_A.json",dict(status="PARTIAL",implementation="A",models=args.models,
       coverage={m:"COMPLETE" if m in args.models else "LOST (no rows)" for m in MODELS},
       regression_gate=gate,integrity=integrity,audits=audits,estimands=all_est,class_counts=classes,
       mix_crossings=crossings,slot_distributions=slots,
       departures={"N_item_identity":"meta.s530.item_id is null; task.doc used, without parsing; candidates/fact/seed/gold and d3 repeated value verified across arms/conditions", "N_null_item_id_tasks":null_items},
       analysis={"bootstrap":"NumPy default_rng(3500), 10000 draws; draw, G1/G2/G3, E then N; same indices every estimand",
                 "unit_order":"lexicographic metadata world/item IDs","intervals":"percentile rates/shares; basic pp differences/log ratios",
                 "completion_cost":"max(1,completion_tokens), caps included", "pooling":"within generator E 2/3 N 1/3; generators equally",
                 "token_means":"arithmetic, raw completion/reasoning tokens; descriptive; no CI",
                 "n_rows":"unique source responses supporting estimand; contrasts include both arms/conditions; d2 appears once in balanced-d2",
                 "sensitivity":"none; no semantic relabeling"},
       source_sha256={p:sha(ROOT/p) for p in SOURCES}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
