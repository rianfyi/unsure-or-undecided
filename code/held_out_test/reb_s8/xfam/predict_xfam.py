#!/usr/bin/env python3
"""S553 Stage-1 indicators + frozen prediction (Part B, AC #1).

From verified pulled stage-1 rows (calib U + EC, 2 reps) per model:
  (i)  CHECK accuracy on settleable (E, want yes) and unsettleable
       (N, want no) items, missing CHECK counts as incorrect;
  (ii) unresolved cost ratio = geomean(per-item mean U completion
       tokens on N) / geomean(per-item mean U completion tokens on E).
The rule PAYS on a model iff check_acc_E >= 0.70 and check_acc_N >=
0.70 and cost_ratio >= 2.0, else it DOES NOT PAY. Thresholds sit
between Olmo-3-7B-Think (49%/58%; 1.06) and the three models where the
rule saved (check 98%/75% on gpt-oss-20b; ratio 3.50-18.09).

Usage: predict_xfam.py <out.json> <model>=<stage1dir>=<tasksU>=<tasksEC>
...  Writes <out.json> and <out.json>.sha256.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis" / "arbq" / "test"))
sys.path.insert(0, str(REPO / "analysis" / "arbq2"))
import clean_hf1
import clean_hf2
import x3_normalize

CHECK_RE = re.compile(r"CHECK\s*:\s*(yes|no)", re.IGNORECASE)


def clean(text, gpt):
    t = clean_hf1.clean_text(text or "")
    if gpt:
        t = clean_hf2.clean_hf2_text(t)
    return x3_normalize.x3_normalize(t)


def geomean(xs):
    return math.exp(sum(math.log(max(1, x)) for x in xs) / len(xs))


def one_model(stage1dir, taskU, taskEC):
    tasks = {}
    for p in (taskU, taskEC):
        for line in open(p):
            line = line.strip()
            if line:
                r = json.loads(line)
                tasks[r["key"]] = r
    hdr = json.load(open(Path(stage1dir) / "header.json"))
    gpt = (hdr.get("format") == "harmony")
    rows = [json.loads(l) for l in open(Path(stage1dir) / "rows.jsonl")
            if l.strip()]
    per_item, check = {}, {"E": [0, 0, 0], "N": [0, 0, 0]}
    for r in rows:
        t = tasks[r["key"]]
        s = t["meta"]["stratum"]
        if t["meta"]["arm"] == "U":
            per_item.setdefault((s, t["doc"]), []).append(
                r.get("completion_tokens", 0) or 0)
        elif t["meta"]["arm"] == "EC":
            m = CHECK_RE.search(clean(r.get("text"), gpt))
            want = "yes" if s == "E" else "no"
            check[s][1] += 1
            if m is None:
                check[s][2] += 1
            elif m.group(1).lower() == want:
                check[s][0] += 1
    stat = {}
    for s in ("E", "N"):
        means = [sum(v) / len(v)
                 for (ss, _), v in per_item.items() if ss == s]
        stat[s] = {"items": len(means),
                   "geo_mean_ct": round(geomean(means), 1) if means
                   else None,
                   "check_correct": check[s][0], "check_n": check[s][1],
                   "check_missing": check[s][2],
                   "check_acc": round(check[s][0] / check[s][1], 4)
                   if check[s][1] else None}
    ratio = (stat["N"]["geo_mean_ct"] / stat["E"]["geo_mean_ct"]
             if stat["N"]["geo_mean_ct"] and stat["E"]["geo_mean_ct"]
             else None)
    ok = (stat["E"]["check_acc"] is not None and
          stat["N"]["check_acc"] is not None and ratio is not None and
          stat["E"]["check_acc"] >= 0.70 and
          stat["N"]["check_acc"] >= 0.70 and ratio >= 2.0)
    return {"check_acc_settleable": stat["E"]["check_acc"],
            "check_acc_unsettleable": stat["N"]["check_acc"],
            "n_settleable_items": stat["E"]["items"],
            "n_unsettleable_items": stat["N"]["items"],
            "check_missing_E": stat["E"]["check_missing"],
            "check_missing_N": stat["N"]["check_missing"],
            "geo_mean_ct_E": stat["E"]["geo_mean_ct"],
            "geo_mean_ct_N": stat["N"]["geo_mean_ct"],
            "cost_ratio_N_over_E": round(ratio, 3) if ratio else None,
            "verdict": "PAYS" if ok else "DOES NOT PAY"}


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    import datetime
    res = {"rule": {"check_acc_threshold_each_stratum": 0.70,
                    "cost_ratio_threshold": 2.0,
                    "reference": "between Olmo-3-7B-Think (49%/58%; "
                    "1.06) and the three models where the rule saved "
                    "(check 98%/75% on gpt-oss-20b; ratio 3.50-18.09)",
                    "pays_iff": "check_acc_E>=0.70 and check_acc_N>=0.70 "
                    "and cost_ratio>=2.0"},
           "models": {}}
    for spec in specs:
        model, d, tu, te = spec.split("=", 3)
        res["models"][model] = one_model(d, tu, te)
    res["utc"] = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    res["frozen"] = True
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    with open(out + ".sha256", "w") as f:
        f.write("%s  %s\n" % (h, Path(out).name))
    print(json.dumps(res, indent=1))
    print("sha256:", h)


if __name__ == "__main__":
    main()
