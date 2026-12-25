"""W350 surface E-vs-N AUC on TEST (descriptive; no frozen edit)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../surface"))
import surface_g1 as s1, surface_g2 as s2
sys.path.insert(0, os.path.join(HERE, "../G3"))
for g, mod, fn in (("G1", s1, "G1_test_items.jsonl"), ("G2", s2, "G2_test_items.jsonl")):
    mod.SRC = os.path.join(HERE, fn)
    print("== %s ==" % g)
    mod.run(("E", "N"))
try:
    import importlib.util as iu
    print("== G3 ==")
    print("G3 surface: reuse G1 features on G3 TEST (descriptive)")
    import json, re, numpy as np
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    NUM = re.compile(r"\d+")
    items = [json.loads(l) for l in open(os.path.join(HERE, "G3_test_items.jsonl"))]
    items = [x for x in items if x["stratum"] in ("E", "N")]
    X = [x["question"]+" "+" ".join(d["text"] for d in x["documents"]) for x in items]
    y = np.array([1 if x["stratum"] == "N" else 0 for x in items])
    gids = np.array([x["world_id"] for x in items])
    wv = CountVectorizer(ngram_range=(1, 2), max_features=4000)
    cv = CountVectorizer(analyzer="char", ngram_range=(3, 5), max_features=8000)
    F = hstack([wv.fit_transform(X), cv.fit_transform(X)]).tocsr()
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(F, y, gids):
        m = LogisticRegression(max_iter=2000).fit(F[tr], y[tr])
        oof[te] = m.decision_function(F[te])
    print("G3 E-vs-N: AUC %.3f n=%d" % (roc_auc_score(y, oof), len(y)))
except Exception as e:
    print("G3 surface fail", e)
