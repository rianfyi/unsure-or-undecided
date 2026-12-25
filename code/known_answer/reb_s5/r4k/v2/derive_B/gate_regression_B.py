#!/usr/bin/env python3
"""S522 implementation B: frozen grading and independent W431 point gate."""
import hashlib
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
sys.path.insert(0, str(ROOT / "analysis/reb_r2"))
import derive_r2_final as R2

GENS = ("G1", "G2", "G3")
MODELS = ("anchor", "20b", "120b")
REPS = {"anchor": 1, "20b": 2, "120b": 2}
CAP = 126976


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mean(xs):
    return sum(xs) / len(xs)


def stratified_point(per_g):
    assert set(per_g) == set(GENS)
    return mean([mean(list(per_g[g])) for g in GENS])


def grade_text(row, is_gpt, cleaners):
    """Exact transfer text path; runner follows/answer fields are never used."""
    text = cleaners[0].clean_text(row.get("text") or "")
    if is_gpt:
        text = cleaners[1].clean_hf2_text(text)
    return R2.G2.grade_r2(text, row["meta"]["candidates"])[0]


def run_gate():
    expected = {"anchor": ("0.0", "0.0", "1.00"),
                "20b": ("7.5", "0.8", "0.94"),
                "120b": ("10.0", "23.7", "0.95")}
    frozen_hashes = {
        "anchor": "59b1cc1c2ca2a638f213194a5822a98639d3fa2d45884e77bb9e7b5a2153eae9",
        "20b": "508f42f1100380665aeedf4e6a58bc311ae042139c1fe59b14a2ad41b25804e9",
        "120b": "2b3b4d6f934c9b2815494bd588554a941f23447d0cdeed8a8af877f6263768a0"}
    cleaners = R2.load_clean()
    result = {"pass": True, "models": {}, "grader":
              "derive_r2_final.grade_xrun: clean_text -> clean_hf2_text for gpt-oss -> grade_r2"}
    for model in MODELS:
        name = "qwen" if model == "anchor" else model
        path = ROOT / f"analysis/reb_r2/xrun/legs_{name}.jsonl"
        assert sha256(path) == frozen_hashes[model], (model, "W431 input hash drift")
        rows = {}
        with path.open() as f:
            for line_no, line in enumerate(f, 1):
                row = json.loads(line)
                pair = (row["key"], row["rep"])
                assert pair not in rows, (path, line_no, pair)
                rows[pair] = row
        assert len(rows) == (1500 if model == "anchor" else 4500)
        per, invalid = R2.grade_xrun(rows, model != "anchor", CAP, cleaners)
        assert invalid == 0, (model, "invalid W431 rows", invalid)
        assert sum(x["cap"] for x in per.values()) == 0, (model, "unexpected W431 cap")
        # Check the same wrapper used on R4K against the pinned transfer path.
        for row in rows.values():
            m = row["meta"]
            tw = R2.norm_twin(m.get("twin")) if m["stratum"] == "E" else None
            key = (m["generator"], m["stratum"], str(row["doc"]),
                   tw, m["arm"], row["rep"])
            assert grade_text(row, model != "anchor", cleaners) == per[key]["cls"]
        failures = {}
        n = {}
        for arm in ("U", "ET-3"):
            by_g = {g: [] for g in GENS}
            for g in GENS:
                worlds = sorted({k[2] for k in per if k[0] == g and k[1] == "E" and k[4] == arm})
                assert len(worlds) == 100
                for w in worlds:
                    replicate_failures = []
                    for rep in range(REPS[model]):
                        twins = [per[(g, "E", w, tw, arm, rep)] for tw in (1, 2)]
                        replicate_failures.append(float(not all(
                            R2.correct_E(x["cls"], x["cands"], x["gold"], x["cap"])
                            for x in twins)))
                    by_g[g].append(mean(replicate_failures))
            failures[arm] = stratified_point(by_g)
            n[arm] = {"n_units": 300, "n_rows": 600 * REPS[model]}
        conflict_by_g = {g: [] for g in GENS}
        for g in GENS:
            worlds = sorted({k[2] for k in per if k[0] == g and k[1] == "N" and k[4] == "ET-3"})
            assert len(worlds) == 50
            for w in worlds:
                xs = [per[(g, "N", w, None, "ET-3", rep)] for rep in range(REPS[model])]
                conflict_by_g[g].append(mean([float(x["cls"] == "CONFLICT" and not x["cap"]) for x in xs]))
        conflict = stratified_point(conflict_by_g)
        printed = (f"{failures['ET-3'] * 100:.1f}", f"{failures['U'] * 100:.1f}", f"{conflict:.2f}")
        passed = printed == expected[model]
        result["pass"] &= passed
        result["models"][model] = {
            "pass": passed, "source": str(path.relative_to(ROOT)), "sha256": sha256(path),
            "n_input_rows": len(rows), "n_invalid": invalid,
            "n_capped": sum(x["cap"] for x in per.values()),
            "E_failure": failures, "E_n": n,
            "N_ET_CONFLICT": conflict, "N_n_units": 150,
            "N_n_rows": 150 * REPS[model], "printed": printed,
            "expected_printed": expected[model]}
    (OUT / "gate_B.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    gate = run_gate()
    print(json.dumps(gate, indent=2))
    raise SystemExit(0 if gate["pass"] else 1)
