"""W344 surface-only gate for G1 (saved here per W345a)."""
import json, re, numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score

NUM = re.compile(r"\d+")
NAM = re.compile(r"[A-Z][a-z]+")
IV = re.compile(r"from (\d+) through (\d+)")
SRC = "analysis/arbq/G1/dev_items.jsonl"

def text(it):
    return it["question"] + " " + " ".join(d["text"] for d in it["documents"])

def shape(t):
    nums = NUM.findall(t)
    m = IV.search(t)
    d1, d2 = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    return [len(t), len(t.split()), t.count("."),
            len(nums), len(set(nums)), len(set(NAM.findall(t))),
            sum(len(n) for n in nums), d1, d2, d2 - d1 + 1]

def run(strata=("E", "N"), nboot=2000, seed=0):
    items = [json.loads(l) for l in open(SRC)]
    items = [x for x in items if x["stratum"] in strata]
    X = [text(x) for x in items]
    y = np.array([1 if x["stratum"] == strata[1] else 0 for x in items])
    g = np.array([x["world_id"] for x in items])
    S = np.array([shape(t) for t in X], float)
    S = (S - S.mean(0)) / (S.std(0) + 1e-9)
    wv = CountVectorizer(ngram_range=(1, 2), max_features=4000)
    cv = CountVectorizer(analyzer="char", ngram_range=(3, 5), max_features=8000)
    W, C = wv.fit_transform(X), cv.fit_transform(X)
    F = hstack([W, C, csr_matrix(S)]).tocsr()
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(F, y, g):
        m = LogisticRegression(max_iter=2000).fit(F[tr], y[tr])
        oof[te] = m.decision_function(F[te])
    auc = roc_auc_score(y, oof)
    acc = accuracy_score(y, oof > np.median(oof))
    rng = np.random.RandomState(seed)
    uw = np.array(sorted(set(g)))
    b = []
    for _ in range(nboot):
        sw = set(rng.choice(uw, len(uw), True))
        ix = np.array([i for i, x in enumerate(g) if x in sw])
        if len(set(y[ix])) < 2:
            continue
        b.append(roc_auc_score(y[ix], oof[ix]))
    lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
    m = LogisticRegression(max_iter=2000).fit(F, y)
    co = m.coef_[0]
    names = wv.get_feature_names_out().tolist() + cv.get_feature_names_out().tolist() + \
        ["len", "words", "sents", "nums", "ndistnum", "ndistname", "diglen",
         "d1", "d2", "width"]
    top = sorted(zip(names, co), key=lambda t: -abs(t[1]))[:10]
    print("G1 %s-vs-%s: AUC %.3f [%.3f,%.3f] acc %.3f n=%d" % (strata[0], strata[1], auc, lo, hi, acc, len(y)))
    print("top:", [(n, round(float(c), 3)) for n, c in top])
    return auc, lo, hi, acc, top

if __name__ == "__main__":
    run(("E", "N"))
