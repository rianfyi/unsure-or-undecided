"""Export ladder.csv from analysis/v17/arms.csv (no hard-coded estimates)."""
import csv, hashlib, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "analysis/v17/arms.csv"
OUT = pathlib.Path(__file__).resolve().parent / "data/ladder.csv"
def main():
    raw = SRC.read_bytes()
    sha16 = hashlib.sha256(raw).hexdigest()[:16]
    rows = list(csv.DictReader(SRC.read_text().splitlines()))
    import math
    order = {"unresolved": 0, "permission": 1, "licence": 2, "directive": 3,
             "directive_p1run": 4, "rule": 5, "clause": 6, "rule+clause": 7}
    moff = {"Qwen3.8-27B INT4": -0.30, "Qwen3.8-27B bf16": -0.18, "gpt-oss-20b": -0.06,
            "Nemotron-3-Nano-30B": 0.06, "Olmo-3-32B-Think": 0.18, "K2-Horizon-7B": 0.30}
    out = []
    for r in rows:
        try:
            m = float(r["multiplier"]); lo = math.exp(float(r["ci95_lo"])); hi = math.exp(float(r["ci95_hi"]))
        except Exception:
            continue
        yp = order.get(r["instruction"], 9)
        out.append({"model": r["model"], "corpus": r["corpus"], "instruction": r["instruction"],
            "multiplier": repr(m), "lo": repr(lo), "hi": repr(hi),
            "censored": r.get("lower_bound_flag", ""), "n": r.get("n_units", ""),
            "ypos": str(yp), "yplot": repr(yp + moff.get(r["model"], 0.0)),
            "ge": r"$\ge$" if str(r.get("lower_bound_flag","")).lower()=="true" else ""})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "corpus", "instruction", "multiplier", "lo", "hi", "censored", "n", "ypos", "yplot", "ge"])
        w.writeheader(); w.writerows(out)
    print(f"ladder {len(out)} sha16={sha16}")
if __name__ == "__main__":
    main()
