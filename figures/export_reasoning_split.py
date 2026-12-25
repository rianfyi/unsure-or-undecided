"""Export reasoning_split.csv from analysis/mech/w417_summary.json."""
import json, hashlib, pathlib, math
ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "analysis/mech/w417_summary.json"
OUT = pathlib.Path(__file__).resolve().parent / "data/reasoning_split.csv"
MAP = {"qwen": "Qwen3.8-27B INT4", "qwen_bf16": "Qwen3.8-27B bf16", "gptoss20b": "gpt-oss-20b",
       "nemo30b": "Nemotron-3-Nano-30B", "olmo32t": "Olmo-3-32B-Think", "k2h7b": "K2-Horizon-7B"}
MIDX = {"Qwen3.8-27B INT4": 0, "Qwen3.8-27B bf16": 1, "gpt-oss-20b": 2,
        "Nemotron-3-Nano-30B": 3, "Olmo-3-32B-Think": 4, "K2-Horizon-7B": 5}
SOFF = {"completion": -0.22, "reasoning": 0.0, "answer": 0.22}
SPOS = {"completion": 0, "reasoning": 1, "answer": 2}
def get(d, corp, model, seg, *leaves):
    lv = d["reads"][corp][model][seg]["leaves"]
    for leaf in leaves:
        if leaf in lv and lv[leaf] is not None:
            return lv[leaf]
    raise KeyError(leaves[0])
def main():
    raw = SRC.read_bytes(); sha16 = hashlib.sha256(raw).hexdigest()[:16]
    d = json.loads(raw.decode())
    import csv as _csv
    arms = list(_csv.DictReader((ROOT / "analysis/v17/arms.csv").read_text().splitlines()))
    cens = {(r["model"], r["corpus"]): r.get("lower_bound_flag", "") for r in arms if r.get("instruction") == "unresolved"}
    rows = []
    for mk, label in MAP.items():
        for seg, sname in [("orig_A", "completion"), ("rsn_A", "reasoning"), ("ans_A", "answer")]:
            try:
                m = float(get(d, "arbc", mk, seg, "theta.C0V0.multiplier", "theta.C0V0.mult"))
                lo = math.exp(float(get(d, "arbc", mk, seg, "theta.C0V0.ci95_lo")))
                hi = math.exp(float(get(d, "arbc", mk, seg, "theta.C0V0.ci95_hi")))
                rows.append({"model": label, "corpus": "constructed", "segment": sname,
                             "multiplier": repr(m), "lo": repr(lo), "hi": repr(hi),
                             "censored": cens.get((label, "constructed"), ""), "midx": str(MIDX[label]),
                             "yplot": repr(MIDX[label] + SOFF[sname]), "spos": str(SPOS[sname]),
                             "ge": r"$\ge$" if str(cens.get((label, "constructed"), "")).lower() == "true" else ""})
            except KeyError:
                pass
            try:
                m = float(get(d, "arbn", mk, seg, "two.theta.V0.relcost", "two.all.theta.V0.relcost"))
                lo = math.exp(float(get(d, "arbn", mk, seg, "two.theta.V0.ci95_lo", "two.all.theta.V0.ci95_lo")))
                hi = math.exp(float(get(d, "arbn", mk, seg, "two.theta.V0.ci95_hi", "two.all.theta.V0.ci95_hi")))
                rows.append({"model": label, "corpus": "wikipedia", "segment": sname,
                             "multiplier": repr(m), "lo": repr(lo), "hi": repr(hi),
                             "censored": cens.get((label, "wikipedia"), ""), "midx": str(MIDX[label]),
                             "yplot": repr(MIDX[label] + SOFF[sname]), "spos": str(SPOS[sname]),
                             "ge": r"$\ge$" if str(cens.get((label, "wikipedia"), "")).lower() == "true" else ""})
            except KeyError:
                pass
    import csv
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "corpus", "segment", "multiplier", "lo", "hi", "censored", "midx", "yplot", "spos", "ge"])
        w.writeheader(); w.writerows(rows)
    print(f"reasoning_split {len(rows)} sha16={sha16}")
if __name__ == "__main__":
    main()
