"""Cluster survival curves: S(t)=share rt>=t on log grid; doc bootstrap."""
import json, glob, hashlib, csv, collections, math, random
SEED = 417
NBOOT = 2000
NG = 60
TMIN = 16
EXP = {"arbc/qwen": ["be9d53f6", "44987965", "1c895619", "bb761ff4"],
 "arbc/qwen_bf16": ["71b8d2a1", "5a9cd8ee", "4ce3a5d8", "8d95f14e"],
 "arbc/gptoss20b": ["8018e9fe", "88ca9d18", "a69c0b01", "9eaa8bb7"],
 "arbc/nemo30b": ["89d758ca", "f9f79213", "493dc52e", "56697f39"],
 "arbc/olmo32t": ["95c5a9a2", "63b558e6", "3edccd63", "b05a79c8"],
 "arbc/k2h7b": ["93b81ce5", "89e90b70", "de30b285", "bbb9e832"],
 "arbn/qwen": ["b4e615dd", "963adf98"], "arbn/qwen_bf16": ["9a7a936f", "09d1e706"],
 "arbn/gptoss20b": ["1fb25c5c", "03291eba"], "arbn/nemo30b": ["c483d0cf", "8e7309b2"],
 "arbn/k2h7b": ["43e4d085", "f4cbfce3"], "arbn/olmo32t": ["eeedc492", "ee18a9e0"]}
def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]
def load(pats):
    rows = []
    for p in pats:
        for f in sorted(glob.glob(p)):
            s = sha16(f)
            key = "/".join(f.split("/msa/st/")[-1].split("/")[:2])
            if key in EXP and not any(s.startswith(e) for e in EXP[key]):
                raise SystemExit(f"sha mismatch {f} {s}")
            for line in open(f):
                r = json.loads(line)
                rows.append(r)
    return rows
def grid(t0, t1, n=NG):
    a, b = math.log(t0), math.log(t1)
    return [round(math.exp(a + (b - a) * i / (n - 1))) for i in range(n)]
def surv(rows, ts):
    bydoc = collections.defaultdict(list)
    for doc, rt in rows:
        bydoc[doc].append(rt)
    docs = sorted(bydoc)
    n = len(rows)
    s = [sum(1 for _, rt in rows if rt >= t) / n for t in ts]
    rnd = random.Random(SEED)
    blo, bhi = [], []
    for j, t in enumerate(ts):
        vals = []
        for _ in range(NBOOT):
            samp = [rnd.choice(docs) for _ in docs]
            pool = [rt for d in samp for rt in bydoc[d]]
            vals.append(sum(1 for rt in pool if rt >= t) / len(pool))
        vals.sort()
        blo.append(vals[int(0.025 * NBOOT)]); bhi.append(vals[min(NBOOT - 1, int(0.975 * NBOOT))])
    return s, blo, bhi, len(docs), n
B = "/path/to/data"
MODELS = ["qwen", "qwen_bf16", "gptoss20b", "nemo30b", "olmo32t", "k2h7b"]
LBL = {"qwen": "Qwen3.8-27B INT4", "qwen_bf16": "Qwen3.8-27B bf16", "gptoss20b": "gpt-oss-20b",
       "nemo30b": "Nemotron-3-Nano-30B", "olmo32t": "Olmo-3-32B-Think", "k2h7b": "K2-Horizon-7B"}
def arbc(m, conds):
    pats = [f"{B}/arbc/{m}/shard*/rows.jsonl"]
    if any("P" in c for c in conds):
        pats = [f"{B}/arbc/{m}_p1/rows.jsonl"]
    rows = load(pats)
    out = [(r["doc"], r["reasoning_tokens"]) for r in rows if r.get("cond") in conds]
    return out
def arbn(m, conds):
    pats = [f"{B}/arbn/{m}/shard_*/rows.jsonl"]
    if any(c.endswith(".P") for c in conds):
        pats = [f"{B}/arbn/{m}_p1/shard_*/rows.jsonl"]
    rows = load(pats)
    out = [(r["doc"], r["reasoning_tokens"]) for r in rows if r.get("cond") in conds]
    return out
def allrows(m, corpus, p1=False):
    if corpus == "constructed":
        p = [f"{B}/arbc/{m}_p1/rows.jsonl"] if p1 else [f"{B}/arbc/{m}/shard*/rows.jsonl"]
    else:
        p = [f"{B}/arbn/{m}_p1/shard_two/rows.jsonl"] if p1 else [f"{B}/arbn/{m}/shard_two/rows.jsonl"]
    return load(p)
def pick(rows, pred):
    return [(r["doc"], r["reasoning_tokens"]) for r in rows if pred(r.get("cond", ""))]
def curves_for(model, teaser_only=False):
    out = []
    prim_c = allrows(model, "constructed"); p1_c = []
    try:
        p1_c = allrows(model, "constructed", True)
    except Exception as e:
        print(f"no p1c {model}: {e}")
    prim_w = allrows(model, "wikipedia"); p1_w = []
    try:
        p1_w = allrows(model, "wikipedia", True)
    except Exception as e:
        print(f"no p1w {model}: {e}")
    groups = []
    cu = pick(prim_c, lambda c: "_contra_C0_V0" in c)
    ca = pick(prim_c, lambda c: ("_agree_a_C0_V0" in c or "_agree_b_C0_V0" in c))
    cd = pick(prim_c, lambda c: "_contra_C0_D" in c)
    cp = pick(p1_c, lambda c: "_contra_C0_P" in c) if p1_c else []
    wu = pick(prim_w, lambda c: c == "contra.V0")
    wa = pick(prim_w, lambda c: c in ("agree_1.V0", "agree_2.V0"))
    wd = pick(prim_w, lambda c: c == "contra.D")
    wp = pick(p1_w, lambda c: c == "contra.P") if p1_w else []
    groups = [("constructed", "unresolved", cu), ("constructed", "agreeing", ca),
              ("constructed", "directive", cd), ("constructed", "permission", cp),
              ("wikipedia", "unresolved", wu), ("wikipedia", "agreeing", wa),
              ("wikipedia", "directive", wd), ("wikipedia", "permission", wp)]
    if not teaser_only:
        groups = [g for g in groups if g[1] != "agreeing"]
    return groups
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "teaser"
    ms = ["qwen"] if mode == "teaser" else MODELS
    teaser_only = mode == "teaser"
    tele = [] if mode == "teaser" else None
    gridrows = []
    for m in ms:
        full = curves_for(m, teaser_only)
        groups = [(c, u, r) for c, u, r in full if r]
        for corpus in ("constructed", "wikipedia"):
            gs = [g for g in groups if g[0] == corpus]
            if not gs:
                continue
            cap = max(rt for _, _, r in gs for _, rt in r)
            ts = grid(TMIN, cap)
            for _, curve, rows in gs:
                s, lo, hi, nd, nr = surv(rows, ts)
                capshare = s[-1]
                print(f"{m} {corpus} {curve} n={nr} docs={nd} cap={cap} capped={capshare:.4f}")
                for t, a, b, c in zip(ts, s, lo, hi):
                    gridrows.append({"model": LBL[m], "corpus": corpus, "curve": curve,
                        "t": str(t), "S": repr(a), "lo": repr(b), "hi": repr(c),
                        "cap": str(cap), "capped_share": repr(capshare),
                        "n_docs": str(nd), "n_rows": str(nr)})
        for corpus, curve, rows in full:
            if not rows:
                print(f"EMPTY {m} {corpus} {curve}")
    fn = f"/tmp/surv_{mode}.csv"
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "corpus", "curve", "t", "S", "lo", "hi",
                                          "cap", "capped_share", "n_docs", "n_rows"])
        w.writeheader(); w.writerows(gridrows)
    print(f"wrote {fn} {len(gridrows)}")
