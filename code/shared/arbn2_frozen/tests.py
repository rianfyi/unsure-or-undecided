"""W252a step 4: assertions for converter + prefilters. Prints PASS/FAIL."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REN = os.path.join(HERE, "render")

def load(pid):
    return json.load(open(os.path.join(REN, str(pid) + ".json")))

def naj_1936():
    d = load(24185147)
    bs = [b for b in d["stimulus"] if b["kind"] == "para" and
          "born in 1936" in b["text"]]
    if not bs:
        return False
    b = bs[0]
    want = b["text"].index("1936") + 4
    return any(a["block_id"] == b["id"] and a["kind"] == "inline" and
               a["offset"] == want for a in d["anchors"])

def naj_lead():
    d = load(24185147)
    return any(b["kind"] == "para" and not b["section"] and
               "(born 1935)" in b["text"] for b in d["stimulus"])

def delta_budget():
    d = load(6236992)
    for b in d["stimulus"]:
        if b["kind"] == "infobox_row" and "35.981 million" in b["text"]:
            head = b["text"].split(":")[0]
            if "budget" in head.lower():
                return True
    return False

def delta_para():
    d = load(6236992)
    return any(b["kind"] == "para" and "$54,564,000" in b["text"]
               for b in d["stimulus"])

def delta_anchors():
    d = load(6236992)
    return sum(1 for a in d["anchors"] if a["kind"] == "inline") == 2
def noah_list():
    d = load(2056101)
    needle = "Dark Voyage (1995\u20132017)"
    for b in d["stimulus"]:
        if b["kind"] == "list" and needle in b["text"]:
            want = b["text"].index(needle) + len(needle)
            for a in d["anchors"]:
                if a["block_id"] == b["id"] and a["offset"] >= want \
                        and not b["text"][want:a["offset"]].strip():
                    return True
    return False

def mephan_m2():
    p = json.load(open(os.path.join(HERE, "prefilter.json")))
    ts = p["11084013"]["tags"]
    return len(ts) == 1 and ts[0]["m2"] == "drop" and \
        ts[0]["m2_reason"] == "article="

def mustansir_m2():
    p = json.load(open(os.path.join(HERE, "prefilter.json")))
    ts = p["1809633"]["tags"]
    return len(ts) == 1 and ts[0]["m2"] == "drop" and \
        ts[0]["m2_reason"].startswith("positional:")

def no_markers():
    pats = [r"\[contradictory", r"\[citation needed", r"\[\d+\]"]
    for pid in os.listdir(REN):
        if not pid.endswith(".json"):
            continue
        d = json.load(open(os.path.join(REN, pid)))
        for b in d["stimulus"]:
            for pat in pats:
                if re.search(pat, b["text"], re.I):
                    return False
    return True

CASES = [("najm-1936-para+anchor", naj_1936),
         ("najm-lead-(born-1935)", naj_lead),
         ("delta-infobox-budget", delta_budget),
         ("delta-para-54M", delta_para),
         ("delta-two-inline-anchors", delta_anchors),
         ("noah-dark-voyage-list+anchor", noah_list),
         ("mephan-M2-article=", mephan_m2),
         ("mustansir-M2-positional", mustansir_m2),
         ("global-no-stimulus-markers", no_markers)]

def main():
    bad = 0
    for name, fn in CASES:
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        print(("PASS " if ok else "FAIL ") + name)
        bad += 0 if ok else 1
    open(os.path.join(HERE, "PROGRESS.log"), "a").write(
        "tests %d/%d pass\n" % (len(CASES) - bad, len(CASES)))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
