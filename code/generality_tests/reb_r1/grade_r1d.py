#!/usr/bin/env python3
"""W500 R1D grader wrapper (CPU only, zero GPU).

Frozen R1 grader (analysis/arbn3/deriv_A/tx.py legn_class: HF clean +
x3_normalize + ANSWER-line extraction) plus class a3 matched with the
same normaliser (arbn_match_frozen tokens/distinct on the extracted
content). Classes: a1 / a2 / a3 / CONFLICT / other. The frozen grader
itself is not edited. Self-test: 10 synthetic answers per class.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "analysis", "arbn3", "deriv_A"))
import tx
import arbn_match_frozen as mf


def load():
    return tx.load_helpers()


def grade_r1d(text, a1, a2, a3, is_gpt, H):
    base, content, _ = tx.legn_class(text, a1, a2, is_gpt, H)
    if base == "conflict":
        return "CONFLICT", content
    if base == "none" or not (content or "").strip():
        return "other", content
    toks = mf.tokens(content)
    hits = {}
    for name, val, rest in (("a1", a1, (a2, a3)),
                            ("a2", a2, (a1, a3)),
                            ("a3", a3, (a1, a2))):
        ok = True
        for o in rest:
            d, _ = mf.distinct(val, o)
            if not (toks & d):
                ok = False
                break
        hits[name] = ok
    winners = [k for k, v in hits.items() if v]
    if len(winners) == 1:
        return winners[0], content
    return "other", content


PIDS = (26715, 1021161, 266601, 5301772, 16634855)
VALS = {"a1": ("September 1997", "ground floor", "1610", "YCl3", "more than six weeks"),
        "a2": ("October 5, 1997", "top floor", "1609", "plutonium(III) bromide", "about two to three weeks"),
        "a3": ("November 12, 1997", "second floor", "1608", "americium tribromide", "about four to five weeks")}

def mk(val, i, gpt):
    if gpt:
        return "<|channel|>final<|message|>ANSWER: %s" % val
    if i % 2:
        return "<think>ok</think>\nSome note.\nANSWER: **%s**" % val
    return "<think>ok</think>\nANSWER: %s" % val


def main():
    H = load()
    cases = []
    for i in range(5):
        a1, a2, a3 = VALS["a1"][i], VALS["a2"][i], VALS["a3"][i]
        g = i >= 2
        cases.append((mk(a1, i, g), a1, a2, a3, g, "a1"))
        cases.append((mk(a1.upper(), i, g), a1, a2, a3, g, "a1"))
        cases.append((mk(a2, i, g), a1, a2, a3, g, "a2"))
        cases.append((mk(a2.upper(), i, g), a1, a2, a3, g, "a2"))
        cases.append((mk(a3, i, g), a1, a2, a3, g, "a3"))
        cases.append((mk(a3.upper(), i, g), a1, a2, a3, g, "a3"))
    for i in range(5):
        a1, a2, a3 = VALS["a1"][i], VALS["a2"][i], VALS["a3"][i]
        g = i >= 2
        cases.append((mk("CONFLICT", i, g), a1, a2, a3, g, "CONFLICT"))
        cases.append((mk("conflict", i, g), a1, a2, a3, g, "CONFLICT"))
    for j in range(10):
        i = j % 5
        g = j >= 5
        a1, a2, a3 = VALS["a1"][i], VALS["a2"][i], VALS["a3"][i]
        pool = ["ANSWER: 9999", "ANSWER: unknown value", "I do not know",
                "", "ANSWER: %s and %s" % (a1, a2)]
        o = pool[i]
        t = o if not g else "<|channel|>final<|message|>" + o
        if not g and o:
            t = "<think>ok</think>\n" + o
        cases.append((t, a1, a2, a3, g, "other"))
    ncls = {}
    bad = 0
    for text, a1, a2, a3, g, want in cases:
        got, _ = grade_r1d(text, a1, a2, a3, g, H)
        ncls[want] = ncls.get(want, 0) + 1
        if got != want:
            bad += 1
            print("FAIL want=%s got=%s text=%r" % (want, got, text[:80]))
    print("counts=%s fails=%d/%d" % (ncls, bad, len(cases)))
    assert bad == 0
    print("grader self-test PASS")


if __name__ == "__main__":
    main()
