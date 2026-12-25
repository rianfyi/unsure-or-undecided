#!/usr/bin/env python3
"""Arithmetic/provenance checks of the completed A artifact."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
d=json.loads((HERE/"s5_A.json").read_text())
es=d["estimands"]
by={e["id"]:e for e in es}
checks={}
assert len(by)==len(es)
checks["unique_ids"]=len(es)
assert d["gate"]["pass"]
checks["all_12_regression_gate_cells_pass"]=True
with (HERE/"s5_A.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(es)
for e,c in zip(es,rows):
    assert e["id"]==c["id"]
    for k in ("point","lo","hi"):
        assert (c[k]=="") if e[k] is None else float(c[k])==e[k]
    assert int(c["n_articles"])==e["n_articles"]
    assert int(c["n_rows"])==e["n_rows"]
checks["json_csv_exact_numeric_agreement"]=True
for m in ("anchor","20b","120b"):
    for a in ("AG","V0","D","P","A0","A1","ET"):
        ee=[by[f"Q1.{a}.{g}.{m}"] for g in ("majority","minority","CONFLICT","other")]
        assert abs(sum(e["point"] for e in ee)-1)<1e-12
        assert len({(e["n_articles"],e["n_rows"]) for e in ee})==1
    for a in ("D","A0","A1","P"):
        groups=[by[f"Q1.{a}.k_is_{g}.{m}"] for g in ("majority","minority")]
        assert sum(e["n_articles"] for e in groups)==d["audit"]["Q1"][m]["arms"][a]["n_articles"]
        assert sum(e["n_rows"] for e in groups)==d["audit"]["Q1"][m]["arms"][a]["n_rows"]
checks["Q1_category_partition_and_subgroup_population_recombination"]=True
for e in es:
    if e["quantity"]!="descriptive_ratio_paired_geometric":
        continue
    p=e["per_article"]
    v=np.array([math.log(a["sum_A"]/a["n_A"])-math.log(a["sum_B"]/a["n_B"]) for a in p])
    half=float(stats.t.ppf(.975,len(v)-1)*stats.sem(v))
    assert max(abs(x-y) for x,y in zip((e["point"],e["lo"],e["hi"]),
        map(math.exp,(float(v.mean()),float(v.mean())-half,float(v.mean())+half))))<1e-12
    assert all(len(a["lines_A"])==a["n_A"] and len(a["lines_B"])==a["n_B"] for a in p)
    b=by[e["id"].replace("paired_t","pooled_boot")]
    pooled=(sum(a["sum_A"] for a in p)/sum(a["n_A"] for a in p))/(sum(a["sum_B"] for a in p)/sum(a["n_B"] for a in p))
    assert abs(pooled-b["point"])<1e-12
    assert e["articles"]==b["articles"]
    assert e["descriptive"] and b["descriptive"]
checks["Q2_ratios_reconstructed_from_audited_cell_sums_and_counts"]=True
counts=[e for e in es if e["quantity"]=="no_switch_count"]
shares=[e for e in es if e["quantity"]=="no_switch_share"]
original=json.loads((ROOT/"analysis/reb_tr/tr_A2.json").read_text())
keys={f"{e['study']}|{e['model']}|{e['arm']}" for e in counts}
assert keys==set(original["groups"])
for c in counts:
    s=next(e for e in shares if (e["study"],e["model"],e["arm"])==(c["study"],c["model"],c["arm"]))
    assert 0<=c["point"]<=c["n_rows"]
    assert c["n_rows"]==s["n_rows"] and c["n_articles"]==s["n_articles"]
    assert c["point"]/c["n_rows"]==s["point"]
checks["Q5_exact_original_group_coverage"]=len(keys)
checks["Q5_count_share_denominator_identity"]=True
for p,f in d["inputs"].items():
    digest=hashlib.sha256()
    with (ROOT/p).open("rb") as fh:
        for block in iter(lambda:fh.read(1024*1024),b""):
            digest.update(block)
    assert digest.hexdigest()==f["sha256"],p
checks["all_recorded_input_fingerprints_unchanged"]=True
checks["n_input_fingerprints"]=len(d["inputs"])
(HERE/"validation.json").write_text(json.dumps(dict(pass_all=True,checks=checks),indent=2)+"\n")
print(json.dumps(checks))
