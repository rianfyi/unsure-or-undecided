"""Export stoprule.csv from analysis/arbq/test/desc_*.json."""
import json, hashlib, pathlib, csv
ROOT = pathlib.Path(__file__).resolve().parents[3]
SRCS = {"Qwen3.8-27B INT4": ROOT / "analysis/arbq/test/desc_qwen.json",
        "gpt-oss-20b": ROOT / "analysis/arbq/test/desc_gptoss20b_hf2.json",
        "Olmo-3-7B-Think": ROOT / "analysis/arbq/test/desc_olmo7t.json"}
OUT = pathlib.Path(__file__).resolve().parent / "data/stoprule.csv"
ARMS = ["U", "ET-1", "ET-2", "DA-1", "LC"]
def main():
    rows = []; shas = {}
    for label, p in SRCS.items():
        raw = p.read_bytes(); shas[label] = hashlib.sha256(raw).hexdigest()[:16]
        d = json.loads(raw.decode())
        for a in ARMS:
            try:
                c = d["N"][a]["cost_ratio_vs_U"]; w = d["E"][a]["world_failure"]
            except KeyError:
                continue
            acc = 1 - float(w["point"]); alo = 1 - float(w["hi95"]); ahi = 1 - float(w["lo95"])
            rows.append({"model": label, "arm": a, "cost": repr(float(c["point"])),
                "clo": repr(float(c["lo95"])), "chi": repr(float(c["hi95"])),
                "acc": repr(acc), "alo": repr(alo), "ahi": repr(ahi)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "arm", "cost", "clo", "chi", "acc", "alo", "ahi"])
        w.writeheader(); w.writerows(rows)
    print(f"stoprule {len(rows)} " + " ".join(f"{k}={v}" for k, v in shas.items()))
if __name__ == "__main__":
    main()
