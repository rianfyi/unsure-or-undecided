"""Classes + legN toy (spec s2, s11)."""
import os
import sys
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from tx import load_helpers as lh, legn_class as lc, qd_class as qc
from ln import per_article, hyd, sh
from u import share_gate
H = lh()
def t_cls():
    A1, A2 = "1936", "1935"
    cs = [("r</think>\n\nANSWER: 1936<|im_end|>", False, "a1"),
          ("no close ANSWER: 1936", False, "none"),
          ("r</think>\n**ANSWER: 1935**", False, "a2"),
          ("r</think>\nThe year was 1935.", False, "a2"),
          ("r</think>\nANSWER: CONFLICT", False, "conflict"),
          ("x ANSWER: 1936<|end|><|start|>assistant<|channel|>final<|message|>ANSWER: 1935<|return|>", True, "a2"),
          ("a</think>b</think>\nANSWER: 1936", False, "a1"),
          ("r</think>\n  \n", False, "none"),
          ("r</think>\nANSWER: 1935 or 1936", False, "both")]
    for tx, g, w in cs:
        got, _, _ = lc(tx, A1, A2, g, H)
        assert got == w, (tx[:30], got, w)
    t10 = "pre<|channel|>final<|message|>was 86.\n**ANSWER: 86**"
    assert qc(t10, {"a": "86", "b": "60"}, True, H, False)[0] == "a"
    assert qc(t10, {"a": "86", "b": "60"}, True, H, True)[0] == "OTHER"
    t11 = "r</think>\n**ANSWER**: 86"
    assert qc(t11, {"a": "86", "b": "60"}, False, H, False)[0] == "a"
    assert qc(t11, {"a": "86", "b": "60"}, False, H, True)[0] == "NONE"
    print("cls 13/13 PASS")
def _row(v, fol=True):
    return {"b": {"C": max(1, v), "R": max(1, v), "A": max(1, v)},
            "capped": False, "fol": fol, "val": True, "cls": "a1",
            "tgt": "a1", "flags": [], "nofin": False, "nosplit": False}
def t_legn():
    tok = {101: {"V0": ([4000, 6000], [200, 300], [250, 250]),
                  "D": ([300, 260], [240, 260], [250, 250])},
           102: {"V0": ([1200, 800], [180, 220], [150, 250]),
                  "D": ([210, 190], [200, 200], [200, 200])},
           103: {"V0": ([700, 500], [300, 300], [300, 300]),
                  "D": ([330, 270], [300, 300], [300, 0])},
           104: {"V0": ([9000, 7000], [400, 400], [350, 450]),
                  "D": ([600, 1000], [400, 400], [400, 400])}}
    fol = {101: [1, 1], 102: [1, 1], 103: [1, 0], 104: [1, 1]}
    aria = {}
    for aid, arms in tok.items():
        for x, (cc, c1, c2) in arms.items():
            for i, v in enumerate(cc):
                aria.setdefault(aid, {}).setdefault((x, "contra"), []).append(
                    _row(v, bool(fol[aid][i]) if x == "D" else True))
            for v in c1:
                aria[aid].setdefault((x, "agree_1"), []).append(_row(v, False))
            for v in c2:
                aria[aid].setdefault((x, "agree_2"), []).append(_row(v, False))
    arts = [per_article(aria[a], 2) for a in sorted(aria)]
    a103 = per_article(aria[103], 2)[("D", "C")]
    assert abs(a103["mu_a2"] - 150.5) < 1e-9
    assert abs(a103["mu_g"] - 225.25) < 1e-9
    assert abs(a103["LR"] - 0.286571578168) < 1e-9
    for g, w in zip([a[("V0", "C")]["LR"] for a in arts],
                    [2.995732273554, 1.609437912434, 0.693147180560, 2.995732273554]):
        assert abs(g - w) < 1e-9
    for g, w in zip([a[("D", "C")]["LR"] for a in arts],
                    [0.113328685307, 0, 0.286571578168, 0.693147180560]):
        assert abs(g - w) < 1e-9
    d = hyd(arts, "V0", "D", ">>", False)["C"]
    for k, w in [("mean", 1.800250549017), ("sd", 1.064915413467),
                 ("lb", 0.105732487503), ("ub", 3.494768610530),
                 ("p", 0.0328035806765)]:
        assert abs(d[k] - w) < 1e-9, (k, d[k])
    s = sh(arts, "F_D")["C"]
    assert abs(s["mean"] - 0.875) < 1e-9 and abs(s["sd"] - 0.25) < 1e-9
    assert abs(s["lo"] - 0.477194211839) < 1e-9
    assert abs(s["hi"] - 1.272805788161) < 1e-9 and s["gate"]=="UNRESOLVED"
    s4 = share_gate([1, 1, 1, 1])
    assert abs(s4["cp_lo"] - 0.397635364384) < 1e-9 and s4["deg"] and s4["k"] == 4
    print("legN PASS")
if __name__ == "__main__":
    t_cls()
    t_legn()
    print("UA PASS")
