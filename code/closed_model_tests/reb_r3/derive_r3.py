#!/usr/bin/env python3
"""W474 step 5: derive r3.json (CPU only, local)."""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "analysis/reb_r3"
ARMS = ("AG", "V0", "D", "P", "PA", "ET", "A0")
PAIRS = (("V0", "AG"), ("D", "AG"), ("A0", "AG"), ("P", "D"),
         ("PA", "A0"), ("ET", "V0"))


def t95(n):
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.975, n - 1))


def ratio(lnA, lnB):
    dd = [a - b for a, b in zip(lnA, lnB)]
    n = len(dd)
    m = sum(dd) / n
    s = math.sqrt(sum((x - m) ** 2 for x in dd) / (n - 1)) if n > 1 else 0.0
    q = t95(n) * s / math.sqrt(n) if n > 1 else 0.0
    return {"ratio": math.exp(m), "lo": math.exp(m - q),
            "hi": math.exp(m + q), "n": n}


def main():
    rows = {json.loads(l)["custom_id"]: json.loads(l)
            for l in open(D / "rows.jsonl")}
    toks = {json.loads(l)["custom_id"]: json.loads(l)
            for l in open(D / "toks.jsonl")}
    grades = [json.loads(l) for l in open(D / "grade.jsonl")]
    assert len(rows) == len(toks) == len(grades) == 2632
    arts = sorted(set(r["article"] for r in rows.values()))
    assert len(arts) == 47
    per_arm, out = {}, {"n_articles": 47, "reps": 8}
    for arm in ARMS:
        rs = [r for r in rows.values() if r["arm"] == arm]
        assert len(rs) == 376, (arm, len(rs))
        mo = sum(r["output_tokens"] for r in rs) / len(rs)
        mi = sum(r["input_tokens"] for r in rs) / len(rs)
        c1k = (mi / 1e6 * 0.10 + mo / 1e6 * 0.50) * 1000
        per_arm[arm] = {"n": len(rs), "mean_output": mo,
                        "mean_input": mi, "usd_per_1k_list": c1k,
                        "usd_per_1k_batch": c1k / 2,
                        "refusals": sum(r["stop_reason"] == "refusal"
                                        for r in rs),
                        "max_tokens": sum(r["stop_reason"] == "max_tokens"
                                          for r in rs)}
    out["per_arm"] = per_arm

    def lnmean(get, arm):
        return [math.log(sum(get(a, arm, rep) for rep in range(8)) / 8)
                for a in arts]

    def goo(a, arm, rep):
        return rows["r3_%d_%s_%d" % (a, arm, rep)]["output_tokens"]

    def grs(a, arm, rep):
        return toks["r3_%d_%s_%d" % (a, arm, rep)]["reasoning_tokens"]

    out["ratios_output"] = {
        "%s/%s" % p: ratio(lnmean(goo, p[0]), lnmean(goo, p[1]))
        for p in PAIRS}
    out["ratios_reasoning"] = {
        "%s/%s" % p: ratio(lnmean(grs, p[0]), lnmean(grs, p[1]))
        for p in PAIRS}
    et = [g for g in grades if g["arm"] == "ET"]
    by_art = {a: [g for g in et if g["article"] == a] for a in arts}
    share = sum(g["class"] == "CONFLICT" for g in et) / len(et)
    rng = random.Random(7100)
    stars = []
    for _ in range(2000):
        samp = [rng.choice(arts) for _ in arts]
        flat = [g for a in samp for g in by_art[a]]
        stars.append(sum(g["class"] == "CONFLICT" for g in flat) / len(flat))
    stars.sort()
    out["et_conflict"] = {"share": share, "lo": stars[50], "hi": stars[1949],
                          "n": len(et)}
    comp = {}
    for arm in ARMS:
        gs = [g for g in grades if g["arm"] == arm]
        if arm in ("D", "A0", "PA"):
            comp[arm] = {"F": sum(bool(g["compliant"]) for g in gs) /
                         len(gs), "n": len(gs)}
        else:
            comp[arm] = {"F": None, "n": len(gs)}
    out["compliance"] = comp
    ti = sum(r["input_tokens"] for r in rows.values())
    to = sum(r["output_tokens"] for r in rows.values())
    out["spend"] = {"input_tokens": ti, "output_tokens": to,
                    "usd_list": ti / 1e6 * 0.10 + to / 1e6 * 0.50,
                    "usd_batch": (ti / 1e6 * 0.10 + to / 1e6 * 0.50) / 2}
    json.dump(out, open(D / "r3.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:1500])


if __name__ == "__main__":
    main()
