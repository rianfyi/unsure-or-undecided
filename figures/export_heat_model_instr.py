"""Export heat_model_instr.csv from analysis/v17/arms.csv."""
import csv, hashlib, pathlib, math
ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "analysis/v17/arms.csv"
OUT = pathlib.Path(__file__).resolve().parent / "data/heat_model_instr.csv"
MODELS = ["Qwen3.8-27B INT4", "Qwen3.8-27B bf16", "gpt-oss-20b",
          "Nemotron-3-Nano-30B", "Olmo-3-32B-Think", "K2-Horizon-7B"]
INSTRS = ["unresolved", "permission", "licence", "directive", "directive_p1run",
          "rule", "clause", "rule+clause"]
def main():
    raw = SRC.read_bytes(); sha16 = hashlib.sha256(raw).hexdigest()[:16]
    rows = list(csv.DictReader(SRC.read_text().splitlines()))
    out = []
    for r in rows:
        try:
            m = float(r["multiplier"])
        except Exception:
            continue
        ce = str(r.get("lower_bound_flag", "")).lower() == "true"
        out.append({"model": r["model"], "corpus": r["corpus"], "instruction": r["instruction"],
            "log10mult": repr(math.log10(m)), "censored": r.get("lower_bound_flag", ""),
            "row": str(MODELS.index(r["model"])), "col": str(INSTRS.index(r["instruction"])),
            "ge": r"$\ge$" if ce else ""})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "corpus", "instruction", "log10mult", "censored", "row", "col", "ge"])
        w.writeheader(); w.writerows(out)
    print(f"heat_model_instr {len(out)} sha16={sha16}")
if __name__ == "__main__":
    main()
