"""W252a step 3: re-find tags in pinned wikitext, M1/M2, join anchors."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
REN = os.path.join(HERE, "render")
TPATH = os.path.join(HERE, "..", "w249", "templates.json")
SCOPE = {"article", "section", "paragraph", "list", "table",
         "sentence", "infobox", "lead", "date"}

def norm(n):
    n = n.strip()
    if n.lower().startswith("template:"):
        n = n[len("template:"):]
    return n.replace("_", " ").lower().strip()

def aliases():
    t = json.load(open(TPATH))["canonical"]
    out = {}
    for canon, v in t.items():
        out[norm(canon)] = canon
        for r in v.get("redirects", []):
            out[norm(r)] = canon
    return out

def split_top(s):
    parts, d, b, cur = [], 0, 0, ""
    i = 0
    while i < len(s):
        if s.startswith("{{", i):
            d += 1
            cur += "{{"
            i += 2
        elif s.startswith("}}", i):
            d -= 1
            cur += "}}"
            i += 2
        elif s.startswith("[[", i):
            b += 1
            cur += "[["
            i += 2
        elif s.startswith("]]", i):
            b -= 1
            cur += "]]"
            i += 2
        elif s[i] == "|" and d == 0 and b == 0:
            parts.append(cur)
            cur = ""
            i += 1
        else:
            cur += s[i]
            i += 1
    parts.append(cur)
    return parts

def find_tags(wt, amap):
    tags, pos = [], 0
    while True:
        s = wt.find("{{", pos)
        if s < 0:
            return tags
        d, i = 0, s
        while i < len(wt):
            if wt.startswith("{{", i):
                d += 1
                i += 2
            elif wt.startswith("}}", i):
                d -= 1
                i += 2
                if d == 0:
                    break
            else:
                i += 1
        if d != 0:
            pos = s + 2
            continue
        inner = wt[s + 2:i - 2]
        parts = split_top(inner)
        name = parts[0].strip()
        if norm(name) in amap:
            tags.append({"start": s, "end": i,
                         "wikitext": wt[s:i], "template": name,
                         "canon": amap[norm(name)],
                         "params": parts[1:]})
            pos = i
        else:
            pos = s + 2
def parse_params(raws):
    items = []
    for r in raws:
        if "=" in r:
            k, _, v = r.partition("=")
            items.append((k.strip().lower(), v.strip()))
        else:
            items.append(("", r.strip()))
    return items

def m2(items, canon):
    d = dict((k, v) for k, v in items if k)
    if d.get("article", "").strip():
        return ("drop", "article=", None)
    if items and items[0][0] == "":
        v = items[0][1].lower()
        if v not in SCOPE:
            return ("drop", "positional:" + items[0][1], None)
        return ("keep", "positional", v)
    if items and items[0][1].lower() in SCOPE:
        return ("keep", "named-scope", items[0][1].lower())
    fam = "Contradictory inline" if canon == \
        "Template:Contradictory inline" else "article"
    return ("keep", "default", "inline" if fam ==
            "Contradictory inline" else "article")

def main():
    amap = aliases()
    man = json.load(open(os.path.join(RAW, "manifest.json")))
    out = {}
    for pid in sorted(man, key=int):
        wt = open(os.path.join(RAW, pid + ".wikitext")).read()
        r = json.load(open(os.path.join(REN, pid + ".json")))
        tags = find_tags(wt, amap)
        recs = []
        for t in tags:
            items = parse_params(t["params"])
            verdict, why, scope = m2(items, t["canon"])
            recs.append({"wikitext": t["wikitext"],
                         "template": t["template"], "canon": t["canon"],
                         "params": items, "m2": verdict,
                         "m2_reason": why, "scope": scope,
                         "anchor": None})
        surv = [x for x in recs if x["m2"] == "keep"]
        anch = r["anchors"]
        for x, a in zip(surv, anch):
            x["anchor"] = a
        mismatch = None if len(surv) == len(anch) else \
            "tags=%d anchors=%d" % (len(surv), len(anch))
        out[pid] = {"title": man[pid]["title"],
                    "revid": man[pid]["revid"],
                    "m1_pass": len(recs) >= 1,
                    "tags": recs, "anchors_total": len(anch),
                    "joined": min(len(surv), len(anch)),
                    "mismatch": mismatch}
    json.dump(out, open(os.path.join(HERE, "prefilter.json"), "w"),
              indent=1, sort_keys=True)
    open(os.path.join(HERE, "PROGRESS.log"), "a").write(
        "prefilter done n=%d\n" % len(out))

if __name__ == "__main__":
    main()
