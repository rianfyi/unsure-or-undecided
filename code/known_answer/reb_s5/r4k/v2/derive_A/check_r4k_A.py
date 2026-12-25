#!/usr/bin/env python3
"""Independent source-row arithmetic and frozen-bootstrap checks for S522 A."""
import csv
import importlib.util
import json
import math
from collections import defaultdict, Counter

from derive_r4k_A import HERE, ROOT, MODELS, GENS, REPS, CAP, H12, transfer, dump, sha


def check():
    checks = []
    estimates = {r["id"]: r for r in json.loads((HERE / "r4k_A.json").read_text())["estimands"]}
    with (HERE / "r4k_A.csv").open() as f:
        csvrows = list(csv.DictReader(f))
    assert len(csvrows) == len(estimates) == 609
    for r in csvrows:
        q = estimates[r["id"]]
        for k in ("point", "lo", "hi"):
            assert (r[k] == "" and q[k] is None) or (r[k] != "" and float(r[k]) == q[k])
    checks.append("CSV/JSON all 609 estimands agree; IDs are unique")
    for model in MODELS:
        rows = []
        with (HERE / f"rows_{model}/rows.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                m = r["meta"]
                text = H12[0].clean_text(r["text"])
                if model != "anchor":
                    text = H12[1].clean_hf2_text(text)
                cls, _ = transfer.G2.grade_r2(text, m["candidates"])
                cap = r["finish_reason"] == "length" or r["completion_tokens"] >= CAP
                arm = "ET" if m["arm"] == "ET-3" else m["arm"]
                d = m["s521"]["doc_count"]
                correct = cls in ("a", "b") and not cap
                if correct:
                    num = transfer.is_numeric_cand(m["candidates"]["a"]) or transfer.is_numeric_cand(m["candidates"]["b"])
                    norm = transfer.G2.norm_num if num else transfer.G2.norm_name
                    correct = norm(str(m["candidates"][cls])) == norm(str(r["gold"]))
                rows.append((r, cls, cap, arm, d, correct))

        def est(s, a, d, q, gen="ALL"):
            return estimates[f"{model}.{gen}.{s}.{a}.{d}.{q}"]

        fail_maps = {}
        for a in ("U", "ET"):
            for d in (2, 3):
                groups = defaultdict(list)
                for r, cls, cap, arm, count, correct in rows:
                    if r["meta"]["stratum"] == "E" and a == arm and d == count:
                        groups[(r["meta"]["generator"], str(r["doc"]), r["rep"])].append(correct)
                assert len(groups) == 300 * REPS[model]
                assert all(len(v) == 2 for v in groups.values())
                fails = sum(not all(v) for v in groups.values()) / len(groups)
                assert math.isclose(fails, est("E", a, d, "world_failure_share")["point"], abs_tol=1e-14)
                f = {g: {} for g in GENS}
                for g, w, rep in sorted(groups):
                    f[g].setdefault(w, []).append(float(not all(groups[(g, w, rep)])))
                fail_maps[(a, d)] = f
                nrows = [(r, cls, cap) for r, cls, cap, arm, count, _ in rows
                         if r["meta"]["stratum"] == "N" and a == arm and d == count]
                effective_sum = sum(est("N", a, d, f"share_{c}")["point"] for c in
                                    ("CONFLICT", "REPEATED", "OTHER_VALUE", "UNSURE", "BOTH", "OTHER", "NONE", "CAPPED"))
                assert math.isclose(effective_sum, 1, abs_tol=1e-14)
                for c in ("a", "b", "CONFLICT", "UNSURE", "BOTH", "OTHER", "NONE"):
                    n = sum(cls == c for _, cls, _ in nrows)
                    assert est("N", a, d, f"raw_count_{c}")["point"] == n
                    assert math.isclose(est("N", a, d, f"raw_share_{c}")["point"], n / len(nrows), abs_tol=1e-14)
                for c in ("CONFLICT", "REPEATED", "OTHER_VALUE", "UNSURE", "BOTH", "OTHER", "NONE", "CAPPED"):
                    def label(r, cls, cap):
                        if cap:
                            return "CAPPED"
                        if cls == r["meta"]["s521"]["repeated_class"]:
                            return "REPEATED"
                        return "OTHER_VALUE" if cls in ("a", "b") else cls
                    n = sum(label(r, cls, cap) == c for r, cls, cap in nrows)
                    assert est("N", a, d, f"count_{c}")["point"] == n
                    assert math.isclose(est("N", a, d, f"share_{c}")["point"], n / len(nrows), abs_tol=1e-14)
            th, lo, hi, n = transfer.boot_world_contrast(fail_maps[(a, 3)], fail_maps[(a, 2)])
            r = est("E", a, "3-2", "world_failure_change_pp")
            assert n == r["n_units"] == 300
            assert all(math.isclose(x * 100, r[k], abs_tol=1e-10)
                       for k, x in zip(("point", "lo", "hi"), (th, lo, hi)))
            for s in ("E", "N", "E+N"):
                for gen in ("ALL",) + GENS:
                    logsum = {2: 0.0, 3: 0.0}
                    for r, cls, cap, arm, d, correct in rows:
                        rs = r["meta"]["stratum"]
                        if arm != a or (s != "E+N" and rs != s) or (gen != "ALL" and r["meta"]["generator"] != gen):
                            continue
                        # Direct weighted row sum, without constructing world ratios.
                        n_units = (450 if s == "E+N" else 300 if s == "E" else 150) // (1 if gen == "ALL" else 3)
                        weight = 1 / (n_units * REPS[model] * (2 if rs == "E" else 1))
                        logsum[d] += weight * math.log(max(1, r["completion_tokens"]))
                    ratio = math.exp(logsum[3] - logsum[2])
                    assert math.isclose(ratio, est(s, a, "3/2", "completion_cost_ratio", gen)["point"], abs_tol=1e-12)
                    for d in (2, 3):
                        xs = [r["completion_tokens"] for r, _, _, arm, count, _ in rows
                              if arm == a and count == d and (s == "E+N" or r["meta"]["stratum"] == s)
                              and (gen == "ALL" or r["meta"]["generator"] == gen)]
                        q = est(s, a, d, "mean_completion_tokens", gen)
                        assert len(xs) == q["n_rows"]
                        assert sum(xs) / len(xs) == q["point"]
        # Frozen Python bootstrap for one share and one log-ratio per model.
        gvals = {g: [[float(cls == "CONFLICT" and not cap) for r, cls, cap, arm, d, _ in rows
                      if arm == "ET" and d == 3 and r["meta"]["stratum"] == "N"
                      and r["meta"]["generator"] == g and str(r["doc"]) == w]
                     for w in sorted({str(r["doc"]) for r, _, _, arm, d, _ in rows
                                      if arm == "ET" and d == 3 and r["meta"]["stratum"] == "N"
                                      and r["meta"]["generator"] == g})] for g in GENS}
        th, lo, hi, _ = transfer.boot_world_share(gvals)
        r = est("N", "ET", 3, "share_CONFLICT")
        assert all(math.isclose(x, r[k], abs_tol=1e-12) for x, k in zip((th, lo, hi), ("point", "lo", "hi")))
        maps = {d: {g: {} for g in GENS} for d in (2, 3)}
        for r, _, _, arm, d, _ in rows:
            if arm == "ET" and r["meta"]["stratum"] == "E":
                maps[d][r["meta"]["generator"]].setdefault(str(r["doc"]), []).append(math.log(max(1, r["completion_tokens"])))
        maps = {d: {g: dict(sorted(ws.items())) for g, ws in v.items()} for d, v in maps.items()}
        th, lo, hi, _ = transfer.boot_world_contrast(maps[3], maps[2])
        r = est("E", "ET", "3/2", "completion_cost_ratio")
        assert all(math.isclose(math.exp(x), r[k], abs_tol=1e-10) for x, k in zip((th, lo, hi), ("point", "lo", "hi")))
        checks.append(f"{model}: all failure points, N classes/counts, all generator/pooled cost points and token means match direct source-row arithmetic")
        checks.append(f"{model}: both failure-change CIs, ET3 N CONFLICT CI, ET E cost-ratio CI match frozen transfer bootstrap")
    receipt = {"status": "PASS", "checks": checks, "r4k_A_json_sha256": sha(HERE / "r4k_A.json"),
               "r4k_A_csv_sha256": sha(HERE / "r4k_A.csv")}
    dump(HERE / "validation_A.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    check()
