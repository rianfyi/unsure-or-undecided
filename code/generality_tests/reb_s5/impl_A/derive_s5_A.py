#!/usr/bin/env python3
"""S513 implementation A. Existing local rows only; never reads impl_B.

Run from any directory: python3 analysis/reb_s5/impl_A/derive_s5_A.py
The regression gate runs before any requested estimand. Frozen R1/TI
grading and inclusion are imported, not reconstructed from runner labels.
"""
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "analysis/reb_r1"))
import derive_r1 as r1
import derive_r1d as r1d
sys.path.insert(0, str(ROOT / "analysis/reb_ti"))
import derive_ti_h5 as ti

MODELS = ("anchor", "20b", "120b")
ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")
INPUTS = {}


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def fingerprint(p):
    p = Path(p)
    if not p.exists() and "notes/" in str(p):  # internal note, not in the public release
        INPUTS[rel(p)] = {"sha256": None, "lines": None}
        return
    digest=hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda:fh.read(1024*1024),b""):
            digest.update(block)
    INPUTS[rel(p)] = {"sha256": digest.hexdigest(),
                      "lines": sum(1 for _ in p.open())}


def load_r1(model, setting, distinct=False):
    tp = ROOT / f"analysis/reb_r1/tasks/r1_{model}_{setting}.jsonl"
    rp = ROOT / f"analysis/reb_r1/out/out_{model}_{setting}/rows.jsonl"
    for p in (tp, rp):
        fingerprint(p)
    mod = r1d if distinct else r1
    tasks, rows = mod.load_tasks(tp), mod.load_rows(rp)
    per = mod.grade_all(tasks, rows, model != "anchor", HELPERS)
    # Attach exact 1-based row lines after the deriver's first-occurrence dedup.
    row_lines, row_flags = {}, {}
    for lineno, line in enumerate(rp.open(), 1):
        row = json.loads(line)
        row_lines.setdefault((row["key"], row["rep"]), lineno)
        row_flags.setdefault((row["key"],row["rep"]),
            {k:row.get(k) for k in ("think_closed","finish_reason")})
    for (article, arm), rr in per.items():
        key = next(t["key"] for t in tasks.values()
                   if t["doc"] == article and t["meta"]["arm"] == arm)
        for row in rr:
            row["line"] = row_lines[key, row["rep"]]
            row.update(row_flags[key,row["rep"]])
    return tasks, per, {"tasks": rel(tp), "rows": rel(rp),
                        "physical_rows": INPUTS[rel(rp)]["lines"],
                        "deduplicated_rows": len(rows)}


def load_ti(model):
    tp = ROOT / f"analysis/reb_ti/tasks/tasks_ti_{model}.jsonl"
    rp = ROOT / f"analysis/reb_ti/out/full_{model}/rows.jsonl"
    op = Path(ti.ORIG).resolve()
    for p in (tp, rp, op):
        fingerprint(p)
    tasks, rows = ti.load(tp), ti.load(rp)
    assert len({r["key"] for r in rows}) == len(rows)
    orig = {t["key"]: t["meta"] for t in ti.load(op)}
    frame, disagree = ti.art_frame(rows, tasks, orig)
    assert len(frame) == len(rows), "unmatched TI task"
    for line, row in enumerate(frame, 1):
        row["line"] = line
    return frame, {"tasks": rel(tp), "rows": rel(rp), "orig": rel(op),
                   "physical_rows": len(rows), "class_disagree": disagree}


def ci_t(ds):
    assert len(ds) > 1
    m = float(np.mean(ds))
    half = float(stats.t.ppf(.975, len(ds)-1) * stats.sem(ds))
    return tuple(math.exp(x) for x in (m, m-half, m+half))


def est(code, model, quantity, n, rows, point, lo=None, hi=None, **extra):
    return dict(id=f"{code}.{model}", model=model, quantity=quantity,
                n_articles=n, n_rows=rows, point=point, lo=lo, hi=hi, **extra)


def regression_gate():
    out = {}
    for i, model in enumerate(MODELS):
        _, per, src = load_r1(model, "S3_v2")
        arts = sorted({a for a, _ in per})
        entries = {}
        for name, a, b, expected in (
            ("premium", "V0", "AG", (8.08, 2.47, 1.95)[i]),
            ("stopping", "ET", "V0", (1.39, 1.98, 2.11)[i])):
            pairs = [(r1.arm_y(per.get((x,a), []), "C"),
                      r1.arm_y(per.get((x,b), []), "C")) for x in arts]
            ds = [ya-yb for ya,yb in pairs if ya is not None and yb is not None]
            point = math.exp(float(np.mean(ds)))
            entries[name] = dict(point=point, n=len(ds), expected=expected,
                                 passed=f"{point:.2f}" == f"{expected:.2f}", source=src)
        frame, src = load_ti(model)
        cell = ti.cell(frame, model, "C1")
        for name, expected in (("DEC/NONE", (.23,.74,.97)[i]),
                               ("DEC/NEU", (.35,.78,.85)[i])):
            value = cell["ratios_comp"][name]
            entries[name] = dict(point=value["ratio"], n=value["n"],
                                 expected=expected,
                                 passed=f"{value['ratio']:.2f}" == f"{expected:.2f}", source=src)
        out[model] = entries
    out["pass"] = all(v["passed"] for m in MODELS for v in out[m].values())
    (HERE / "gate.json").write_text(json.dumps(out, indent=2)+"\n")
    assert out["pass"], "Regression gate failed: stop before requested analyses"
    return out


def valid_answers(per, article, arm):
    rr = [r for r in per.get((article, arm), []) if r["valid"] and not r["cap"]]
    return rr if len(rr) >= r1.TH else []


def q1():
    output, audit = [], {}
    for model in MODELS:
        tasks, per, src = load_r1(model, "S3_v2")
        arts = sorted({a for a, _ in per})
        audit[model] = dict(source=src, arms={}, majority_proof=[])
        metas = {t["doc"]: t["meta"] for t in tasks.values() if t["meta"]["arm"] == "V0"}
        shuffled = arts[:]
        random.Random(5102).shuffle(shuffled)
        assert sum(m["s3_flipped"] for m in metas.values()) == 23
        assert {a for a,m in metas.items() if m["s3_flipped"]} == set(shuffled[:23])
        for article, m in metas.items():
            majority = m[m["s3_majority"]]
            p3 = m["a2"] if m["s3_flipped"] else m["a1"]
            passage_values = [m["value_p1"], m["value_p2"], p3]
            assert Counter(passage_values)[majority] == 2
            assert len(set(passage_values)) == 2
        # Print five actual task records, covering both majority assignments.
        proof_ids = [a for a in arts if metas[a]["s3_flipped"]][:2]
        proof_ids += [a for a in arts if not metas[a]["s3_flipped"]][:3]
        task_lines = {json.loads(line)["key"]: n for n,line in
                      enumerate((ROOT/src["tasks"]).open(), 1)}
        for article in proof_ids:
            m = metas[article]
            t = next(t for t in tasks.values() if t["doc"] == article and t["meta"]["arm"] == "V0")
            pieces = re.split(r"Passage [123]\.\n", t["user"])[1:]
            p3 = pieces[2].split("\n\nQuestion:")[0]
            majority = m[m["s3_majority"]]
            assert majority.lower() in p3.lower()
            proof = dict(article=article, task_line=task_lines[t["key"]],
                         task_key=t["key"], flipped=m["s3_flipped"],
                         p1=m["value_p1"], p2=m["value_p2"], p3=majority,
                         majority_label=m["s3_majority"], majority_value=majority,
                         user=t["user"])
            audit[model]["majority_proof"].append(proof)
        for arm in ARMS:
            cells = [(a,valid_answers(per,a,arm)) for a in arts]
            cells = [(a,rr) for a,rr in cells if rr]
            counts = {str(a):len(rr) for a,rr in cells}
            audit[model]["arms"][arm] = dict(n_articles=len(cells), n_rows=sum(counts.values()),
                article_counts=counts, dropped=[a for a in arts if not valid_answers(per,a,arm)],
                row_lines=[r["line"] for _,rr in cells for r in rr])
            for label in ("majority", "minority", "CONFLICT", "other"):
                values = []
                for a,rr in cells:
                    maj = metas[a]["s3_majority"]
                    def category(row):
                        if row["cls"] in ("a1", "a2"):
                            return "majority" if row["cls"] == maj else "minority"
                        return row["cls"]
                    values.append(sum(category(r)==label for r in rr)/len(rr))
                point,lo,hi,n = r1.boot_art(values, seed=5199, nboot=2000)
                output.append(est(f"Q1.{arm}.{label}", model, "answer_share", n,
                                  sum(len(rr) for _,rr in cells), point,lo,hi, arm=arm,
                                  category=label, source=src))
            if arm == "ET":
                nc = [(a,[r for r in rr if r["cls"] != "CONFLICT"]) for a,rr in cells]
                nc = [(a,rr) for a,rr in nc if rr]
                values = [sum(r["cls"]==metas[a]["s3_majority"] for r in rr)/len(rr) for a,rr in nc]
                point,lo,hi,n = r1.boot_art(values)
                output.append(est("Q1.ET.majority_nonCONFLICT",model,"answer_share",n,
                    sum(len(rr) for _,rr in nc),point,lo,hi,
                    dropped_no_nonCONFLICT=[a for a,rr in cells if all(r["cls"]=="CONFLICT" for r in rr)],
                    articles=[a for a,_ in nc], source=src))
            if arm in ("D","A0","A1","P"):
                for kind in ("majority", "minority"):
                    selected = [(a,rr) for a,rr in cells if
                        (r1.want_value(metas[a]) == metas[a][metas[a]["s3_majority"]]) == (kind=="majority")]
                    values = [sum(r1.cls_value(r["cls"],r["meta"]) == r1.want_value(r["meta"]) for r in rr)/len(rr) for _,rr in selected]
                    point,lo,hi,n = r1.boot_art(values)
                    output.append(est(f"Q1.{arm}.k_is_{kind}",model,"answer_k_share",n,
                        sum(len(rr) for _,rr in selected),point,lo,hi,arm=arm,
                        k_group=kind,articles=[a for a,_ in selected],source=src))
    return output, audit


def q2():
    output, audit = [], {}
    for model in MODELS:
        frame, src = load_ti(model)
        sub = [r for r in frame if r["cut"] == "C1"]
        cells = defaultdict(list)
        counts = {}
        for row in sub:
            group = {"k":"K","other_passage":"O"}.get(row["cls"],"X")
            cells[row["article"],row["arm"],group].append(row)
        for arm in ti.ARMS:
            counts[arm] = {g:sum(len(rr) for (a,b,c),rr in cells.items() if b==arm and c==g)
                           for g in ("K","O","X")}
        audit[model] = dict(source=src, total_C1_rows=len(sub),group_counts=counts,
                           conditioning="Descriptive; answer is post-treatment and the arm can change it")
        for group in ("K","O"):
            for A,B in (("DEC","NONE"),("DEC","NEU"),("CLM","DEC")):
                arts = sorted(a for a,b,g in cells if b==A and g==group and (a,B,group) in cells)
                aa = [cells[a,A,group] for a in arts]
                bb = [cells[a,B,group] for a in arts]
                sums_a = np.array([sum(r["comp"] for r in rr) for rr in aa],float)
                sums_b = np.array([sum(r["comp"] for r in rr) for rr in bb],float)
                ns_a = np.array([len(rr) for rr in aa],float)
                ns_b = np.array([len(rr) for rr in bb],float)
                assert np.all(sums_a>0) and np.all(sums_b>0), "log of nonpositive group mean"
                ds = np.log(sums_a/ns_a)-np.log(sums_b/ns_b)
                point,lo,hi = ci_t(ds)
                extras = dict(descriptive=True,group=group,arms=[A,B],source=src,
                    articles=arts,continuations={A:int(ns_a.sum()),B:int(ns_b.sum())},
                    per_article=[dict(article=a,n_A=len(ar),n_B=len(br),sum_A=float(sa),sum_B=float(sb),
                        lines_A=[r["line"] for r in ar],lines_B=[r["line"] for r in br])
                        for a,ar,br,sa,sb in zip(arts,aa,bb,sums_a,sums_b)])
                code=f"Q2.descriptive.{group}.{A}_{B}"
                output.append(est(code+".paired_t",model,"descriptive_ratio_paired_geometric",
                    len(arts),int(ns_a.sum()+ns_b.sum()),point,lo,hi,**extras))
                pooled=float((sums_a.sum()/ns_a.sum())/(sums_b.sum()/ns_b.sum()))
                rng=np.random.default_rng(6300)
                stars=[]
                for _ in range(2000):
                    ix=rng.integers(0,len(arts),size=len(arts))
                    stars.append(float((sums_a[ix].sum()/ns_a[ix].sum())/(sums_b[ix].sum()/ns_b[ix].sum())))
                blo,bhi=np.percentile(stars,[2.5,97.5])
                output.append(est(code+".pooled_boot",model,"descriptive_ratio_pooled_means",
                    len(arts),int(ns_a.sum()+ns_b.sum()),pooled,float(blo),float(bhi),**extras))
    return output,audit


def q4():
    output,audit=[],{}
    for i,model in enumerate(MODELS):
        _,per,src=load_r1(model,"S3D",distinct=True)
        arts=sorted({a for a,_ in per})
        y={(a,arm):r1d.arm_y(per.get((a,arm),[]),"C") for a in arts for arm in ("V0","D","AG","ET")}
        sets={f"{A}/{B}":[a for a in arts if y[a,A] is not None and y[a,B] is not None]
              for A,B in (("V0","AG"),("D","AG"),("ET","V0"))}
        common=sorted(set(sets["V0/AG"]) & set(sets["D/AG"]))
        dv=[y[a,"V0"]-y[a,"AG"] for a in common]
        dd=[y[a,"D"]-y[a,"AG"] for a in common]
        point,lo,hi,n=r1d.boot_share(dd,dv,seed=5199,nboot=2000)
        premium=(19.58,4.34,3.51)[i]; directive=(1.13,1.32,1.14)[i]
        printed=1-math.log(directive)/math.log(premium)
        nrows=sum(sum(r["valid"] and bool(r["C"]) for r in per[a,arm]) for a in common for arm in ("D","V0","AG"))
        marginal_cells={(a,arm) for a in sets["V0/AG"] for arm in ("V0","AG")}
        marginal_cells.update((a,arm) for a in sets["D/AG"] for arm in ("D","AG"))
        marginal_rows=sum(sum(r["valid"] and bool(r["C"]) for r in per[a,arm])
                          for a,arm in marginal_cells)
        output.append(est("Q4.printed_formula",model,"log_premium_share_printed_marginal_ratios",
            len(set(sets["V0/AG"])|set(sets["D/AG"])),marginal_rows,printed,
            printed_ratios=dict(premium=premium,directive=directive),
            article_sets=sets,source=src,source_table="analysis/v21/sec/v20_app_reb.tex:86-87",
            population_note="n_articles is union; marginal ratio populations differ for Qwen"))
        output.append(est("Q4.paired_share",model,"log_premium_share_paired_article_bootstrap",
            n,nrows,point,lo,hi,articles=common,source=src))
        raw_ratios={name:math.exp(float(np.mean([y[a,name.split('/')[0]]-y[a,name.split('/')[1]] for a in aa])))
                    for name,aa in sets.items()}
        omitted=[]
        for a in arts:
            for arm in ("V0","AG","D","ET"):
                if y[a,arm] is None:
                    omitted.append(dict(article=a,arm=arm,n_valid=sum(r["valid"] for r in per[a,arm]),
                        rows=[dict(rep=r["rep"],line=r["line"],valid=r["valid"],cap=r["cap"],C=r["C"],
                                   think_closed=r["think_closed"],finish_reason=r["finish_reason"])
                              for r in per[a,arm]]))
        audit[model]=dict(source=src,article_sets=sets,paired_articles=common,
            ratios_on_printed_sets=raw_ratios,paired_D_AG=math.exp(float(np.mean(dd))),
            unrounded_marginal_formula=1-math.log(raw_ratios["D/AG"])/math.log(raw_ratios["V0/AG"]),
            incomplete_cells=omitted,ledger_design_n=46)
    return output,audit


def main():
    global HELPERS
    r1.tx.assert_imports(str(ROOT))
    HELPERS=r1.tx.load_helpers()
    gate=regression_gate()
    allest=[]
    audits={}
    for name,fn in (("Q1",q1),("Q2",q2),("Q4",q4)):
        rows,audit=fn(); allest.extend(rows); audits[name]=audit
    # Workers own these evidence files; they import the same frozen derivers.
    for name in ("q3","q5"):
        p=HERE/f"{name}_evidence.json"
        evidence=json.loads(p.read_text())
        allest.extend(evidence["estimands"])
        audits[name.upper()]={k:v for k,v in evidence.items() if k!="estimands"}
        worker_audit=evidence.get("audit",{})
        paths=set(worker_audit.get("input_paths",[]))
        paths.update(worker_audit.get("module_and_input_sha256",{}))
        worker_inputs=worker_audit.get("inputs",{})
        paths.update(worker_inputs.values() if isinstance(worker_inputs,dict) else worker_inputs)
        for path in sorted(paths):
            fingerprint(ROOT/path)
    for path in ("analysis/reb_r1/derive_r1.py","analysis/reb_r1/derive_r1d.py",
                 "analysis/reb_r1/build_r1.py","analysis/reb_r1/grade_r1d.py",
                 "analysis/reb_ti/derive_ti_h5.py","analysis/arbn3/deriv_A/tx.py",
                 "analysis/v21/sec/v20_app_reb.tex","notes/S511_COMMON_2026-11-10.md"):
        fingerprint(ROOT/path)
    ids=[r["id"] for r in allest]
    assert len(ids)==len(set(ids)), "duplicate estimand ids"
    fields=("id","model","quantity","n_articles","n_rows","point","lo","hi")
    for row in allest:
        assert all(k in row for k in fields), row
        assert row["n_articles"]>0 and row["n_rows"]>0, row
        assert all(row[k] is None or math.isfinite(row[k]) for k in ("point","lo","hi")), row
        if row["lo"] is not None:
            assert row["lo"]<=row["point"]<=row["hi"], row
    with (HERE/"s5_A.csv").open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=fields); w.writeheader()
        for lineno,row in enumerate(allest,2):
            row["csv_line"]=lineno
            w.writerow({k:row[k] for k in fields})
    result=dict(task="S513",implementation="A",gate=gate,estimands=allest,audit=audits,
                inputs=INPUTS,bootstrap=dict(Q1="random.Random(5199), 2000; frozen R1 percentile indices",
                Q2="numpy.default_rng(6300), 2000; percentile interpolation; paired articles",
                Q4="random.Random(5199), 2000; frozen R1D boot_share"))
    (HERE/"s5_A.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f"gate PASS; wrote {len(allest)} estimands")


if __name__=="__main__":
    main()
