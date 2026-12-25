"""W252c tests_v4: 9 W252a tests on render_v4/ + R7/R3 unit tests."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tests as T
T.REN = os.path.join(HERE, "render_v4")

def no_iso_residue():
    d = json.load(open(os.path.join(T.REN, "63352927.json")))
    for b in d["stimulus"]:
        if re.search(r"\d{4}-\d{2}-\d{2}", b["text"]):
            return False
    return True

def delta_prefixed():
    d = json.load(open(os.path.join(T.REN, "6236992.json")))
    rows = [b for b in d["stimulus"] if b["kind"] == "infobox_row"
            and "35.981 million" in b["text"]]
    return any(b["text"].startswith("Delta Police Department \u2014 ")
               for b in rows)

CASES = [(n, f) for n, f in T.CASES] + [
    (" stewart-no-ISO-residue", no_iso_residue),
    ("delta-budget-title-prefix", delta_prefixed)]

def main():
    bad = 0
    for name, fn in CASES:
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        print(("PASS " if ok else "FAIL ") + name.strip())
        bad += 0 if ok else 1
    open(os.path.join(HERE, "PROGRESS.log"), "a").write(
        "tests_v4 %d/%d pass\n" % (len(CASES) - bad, len(CASES)))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
