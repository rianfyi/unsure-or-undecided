"""Export verdict_grid.csv from w417 verdict leaves + reconcile meta."""
import json, hashlib, pathlib, csv
ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "analysis/mech/w417_summary.json"
OUT = pathlib.Path(__file__).resolve().parent / "data/verdict_grid.csv"
MAP = {"qwen": "Qwen3.8-27B INT4", "qwen_bf16": "Qwen3.8-27B bf16", "gptoss20b": "gpt-oss-20b",
       "nemo30b": "Nemotron-3-Nano-30B", "olmo32t": "Olmo-3-32B-Think", "k2h7b": "K2-Horizon-7B"}
GLYPH = {"HOLDS": "+", "CONFIRMED": "+", "PASS": "+", "SUPPORTED": "+",
         "FALSIFIED": "R", "REFUTED": "R", "FAIL": "F", "FAILED": "F",
         "INCONCLUSIVE": "?", "NOT_COMPUTABLE": "NT", "NOT_TESTABLE": "NT",
         "UNTESTED": "NT", "UNTESTED_UPTAKE": "NT", "GATE_UNRESOLVED": "NT"}
def glyph(v):
    if v is None:
        return "---"
    return GLYPH.get(str(v).upper(), str(v))
def main():
    raw = SRC.read_bytes(); sha16 = hashlib.sha256(raw).hexdigest()[:16]
    d = json.loads(raw.decode())
    tests = sorted({k.split("verdict.PRIMARY.")[-1] for m in MAP for k in
        d["reads"]["arbc"][m]["orig_A"]["leaves"] if k.startswith("verdict.PRIMARY.")})
    rows = []
    for t in tests:
        for mk, label in MAP.items():
            for corp, pre in [("arbc", "constructed"), ("arbn", "wikipedia")]:
                try:
                    if corp == "arbc":
                        v = d["reads"][corp][mk]["orig_A"]["leaves"][f"verdict.PRIMARY.{t}"]
                    else:
                        key = f"two.verdict.all.{t}"
                        v = d["reads"][corp][mk]["orig_A"]["leaves"].get(key)
                except (KeyError, IndexError):
                    v = None
                rows.append({"test": t, "model": label, "corpus": pre,
                             "verdict": str(v) if v is not None else "missing", "glyph": glyph(v)})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["test", "model", "corpus", "verdict", "glyph"])
        w.writeheader(); w.writerows(rows)
    cols = []
    for _lab in MAP.values():
        cols += [f"{_lab}|constructed", f"{_lab}|wikipedia"]
    wide = {t: {"test": t} for t in tests}
    for r in rows:
        wide[r["test"]][f"{r['model']}|{r['corpus']}"] = r["glyph"]
    with open(OUT.parent / "verdict_wide.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["test"] + cols)
        w.writeheader()
        for t in tests:
            w.writerow(wide[t])
    print(f"verdict_grid {len(rows)} sha16={sha16}")
if __name__ == "__main__":
    main()
