"""End-to-end: synthetic RUNS -> derive -> leaf type/null audit."""
import json
import os
import subprocess
import sys
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(D)))
TMP = "/tmp/w430a_e2e"
def _num(x):
    return x is None or isinstance(x, (int, float))
def _bool(x):
    return isinstance(x, bool)
HF = ("rule", "p", "verdict", "omitted", "labels", "hold", "rev",
      "holm", "quoted", "rdiv")
FF = ("defined", "raw", "withheld", "fires", "unsolv", "bound", "ratio",
      "c", "rdiv")
def audit(M, L):
    assert isinstance(L, dict) and L, M
    for k, v in L.items():
        if k.startswith("H.") and k.count(".") == 1 and not k.startswith("H.H6"):
            for f in HF:
                assert f in v, (M, k, f)
            assert _bool(v["hold"]) and _bool(v["rev"])
        if k.startswith("F."):
            for f in FF:
                assert f in v, (M, k, f)
            assert _bool(v["fires"]) and _bool(v["raw"])
    for h in ("N1", "N2", "N3", "N4", "N6W", "N8W", "N9W"):
        assert "H.%s" % h in L, (M, h)
    assert "S0.%s.legN" % M in L
    if "Q.h.N5Q" in L:
        assert "Q.N.prim.C.d.CRQ1-DA1" in L
    if "S.S1" in L:
        for f in ("theta", "lb", "ub", "p", "hold", "hold_b", "b", "ub_cp"):
            assert f in L["S.S1"], (M, f)
    return len(L)
def main():
    import gen_syn
    reg = os.path.join(ROOT, "notes/ARBN3_REGISTRY_2026-09-25.json")
    gen_syn.main(reg, os.path.join(TMP, "syn"))
    r = subprocess.run(
        [sys.executable, "-B", os.path.join(D, "derive.py"), "--registry",
         reg, "--runs", os.path.join(TMP, "syn", "RUNS_syn.json"), "--out",
         os.path.join(TMP, "out")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    n = 0
    for M in ("qwen", "gptoss20b", "olmo7t", "gptoss120b"):
        p = os.path.join(TMP, "out", "keys_A_%s.json" % M)
        assert os.path.exists(p), M
        n += audit(M, json.load(open(p)))
    P = json.load(open(os.path.join(TMP, "out", "keys_A_panel.json")))
    assert set(("fam", "stmt", "count", "head", "S.panel")) <= set(P)
    assert P["stmt"]["m"] == 3
    print("E2E PASS leaves=%d" % n)
if __name__ == "__main__":
    main()
