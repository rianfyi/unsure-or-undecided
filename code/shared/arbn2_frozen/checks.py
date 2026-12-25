"""W252b code checks for each ledger record. STDLIB ONLY."""
import json, sys

def check(rec):
    if not rec.get("P_tag") or not rec.get("P_other") \
            or not rec.get("a1") or not rec.get("a2"):
        return {"exact_substring_a1": False, "exact_substring_a2": False,
                "cross_absent": False, "casefold_different": False,
                "swap_clean": False, "reverse_reconstructs": False}
    pt, po = rec["P_tag"], rec["P_other"]
    a1, a2 = rec["a1"], rec["a2"]
    c = {}
    c["exact_substring_a1"] = a1 in pt["text"]
    c["exact_substring_a2"] = a2 in po["text"]
    c["cross_absent"] = (a1 not in po["text"]) and (a2 not in pt["text"])
    c["casefold_different"] = a1.casefold() != a2.casefold()
    # swap-clean: each value occurs exactly once in its own passage, so a
    # single-occurrence swap is unambiguous (provisional def; see note).
    c["swap_clean"] = pt["text"].count(a1) == 1 and po["text"].count(a2) == 1
    # reverse-reconstruct: agree_1 is P_other edited to carry a1, agree_2 is
    # P_tag edited to carry a2 (provisional representation; see note). Each
    # inverts back to its contra passage by the inverse single swap.
    ag1, ag2 = rec.get("agree_1", ""), rec.get("agree_2", "")
    try:
        c["reverse_reconstructs"] = (ag1.replace(a1, a2) == po["text"]) \
            and (ag2.replace(a2, a1) == pt["text"])
    except Exception:
        c["reverse_reconstructs"] = False
    return c

def main():
    paths = sys.argv[1:]
    out = []
    for p in paths:
        for i, line in enumerate(open(p)):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            got = check(rec)
            want = rec.get("checks", {})
            ok = all(got.get(k) == v for k, v in want.items())
            out.append({"line": i, "pageid": rec.get("pageid"),
                        "pass": ok, "computed": got, "recorded": want})
    n = len(out)
    print(f"{sum(o['pass'] for o in out)}/{n} records pass all recorded checks")
    for o in out:
        if not o["pass"]:
            print("FAIL", o["pageid"], o["computed"], o["recorded"])
    return 0 if all(o["pass"] for o in out) else 1

if __name__ == "__main__":
    sys.exit(main())
