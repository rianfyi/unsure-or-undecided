"""W269 selection tests: order-invariance, hand computation, single, empty."""
import importlib.util
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "arbn2_select", os.path.join(HERE, "select.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
choose = _mod.choose

PAGE = 101
C1 = {"tag_index": 2, "vtag_offset": 15, "vother_offset": 7, "label": "A"}
C2 = {"tag_index": 0, "vtag_offset": 100, "vother_offset": 3, "label": "B"}
C3 = {"tag_index": 1, "vtag_offset": 5, "vother_offset": 9, "label": "C"}


def hand(pageid, cands):
    s = sorted(cands, key=lambda d: (
        d["tag_index"], d["vtag_offset"], d["vother_offset"]))
    return random.Random(2603 + pageid).choice(s)


def main():
    bad = 0
    r1 = choose(PAGE, [C1, C2, C3])
    r2 = choose(PAGE, [C3, C1, C2])
    ok_a = (r1 == r2) and (r1 in (C1, C2, C3))
    print(("PASS " if ok_a else "FAIL ") + "select-order-invariant-three")
    bad += 0 if ok_a else 1
    exp = hand(PAGE, [C1, C2, C3])
    print("HAND page=%d sorted_labels=%s choice_label=%s" % (
        PAGE,
        [d["label"] for d in sorted([C1, C2, C3], key=lambda d: (
            d["tag_index"], d["vtag_offset"], d["vother_offset"]))],
        exp["label"]))
    ok_b = (r1 == exp)
    print(("PASS " if ok_b else "FAIL ") + "select-hand-computation")
    bad += 0 if ok_b else 1
    solo = {"tag_index": 5, "vtag_offset": 1, "vother_offset": 1, "label": "S"}
    ok_c = (choose(PAGE, [solo]) == solo)
    print(("PASS " if ok_c else "FAIL ") + "select-single-candidate")
    bad += 0 if ok_c else 1
    ok_d = (choose(PAGE, []) is None)
    print(("PASS " if ok_d else "FAIL ") + "select-empty-none")
    bad += 0 if ok_d else 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
