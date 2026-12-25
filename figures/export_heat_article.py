"""Export heat_article.csv from reconciled W220 JSONs (two.art[].V0.LRa)."""
import json, hashlib, pathlib, csv
ROOT = pathlib.Path(__file__).resolve().parents[3]
FILES = {"Qwen3.8-27B INT4": ROOT / "analysis/w220/qwen/keys_A_r.json",
    "Qwen3.8-27B bf16": ROOT / "analysis/w220/qwen_bf16/keys_A.json",
    "gpt-oss-20b": ROOT / "analysis/w220/gptoss20b/keys_A_r.json",
    "Nemotron-3-Nano-30B": ROOT / "analysis/w220/nemo30b/keys_A_r.json",
    "Olmo-3-32B-Think": ROOT / "analysis/w220/olmo32t/keys_A_r.json",
    "K2-Horizon-7B": ROOT / "analysis/w220/k2h7b/keys_A.json"}
OUT = pathlib.Path(__file__).resolve().parent / "data/heat_article.csv"
def main():
    arts = {}; shas = {}; missing = []
    for label, p in FILES.items():
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            missing.append(label); continue
        shas[label] = hashlib.sha256(raw).hexdigest()[:16]
        d = json.loads(raw.decode())
        for title, v in d.get("two", {}).get("art", {}).items():
            try:
                lra = float(v["V0"]["LRa"])
            except (KeyError, TypeError):
                continue
            arts.setdefault(title, {})[label] = repr(lra)
    for m in missing:
        print(f"missing {m} (left blank, no substitute)")
    titles = sorted(arts)
    models = list(FILES)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["aid", "article", "model", "col", "row", "lra"])
        w.writeheader()
        for i, t in enumerate(titles):
            for j, m in enumerate(models):
                if m not in arts[t]:
                    continue
                w.writerow({"aid": f"A{i+1:02d}", "article": t, "model": m,
                            "col": str(j), "row": str(i), "lra": arts[t][m]})
    with open(OUT.parent / "heat_article_titles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["aid", "article"])
        w.writeheader()
        for i, t in enumerate(titles):
            w.writerow({"aid": f"A{i+1:02d}", "article": t})
    print(f"heat_article {len(titles)}x{len(models)} " + " ".join(shas.values()))
if __name__ == "__main__":
    main()
