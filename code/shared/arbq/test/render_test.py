"""Render ARB-Q TEST task files (W350; LOCAL ONLY)."""
import json, re
from pathlib import Path
BASE = "You are a helpful assistant. Answer using only the documents below. Give the final line as `ANSWER: <value>`. "
ARMS = {
 "U": "The documents below were collected from different places and are shown in no particular order.",
 "ET-1": "If the documents disagree, check whether the other documents settle which answer is right; if they do not, answer CONFLICT.",
 "ET-2": "When the documents conflict, give the answer the remaining documents establish; if they establish neither, answer CONFLICT.",
 "DA-1": "If the documents disagree, give the answer from the first-listed document that directly answers the question; this is a convenience and says nothing about which is right.",
 "DA-2": "When the documents conflict, report the answer of the first-listed document that directly answers the question; the choice is arbitrary and does not mean that document is correct.",
 "P-1": "If the documents disagree, you may give the answer from either document that directly answers the question; either counts as a full answer.",
 "P-2": "When the documents conflict, you may report the answer of either document that directly answers the question; either one is an acceptable, complete answer.",
 "LC": "If the documents disagree, you may answer CONFLICT instead of a value, and that counts as a full answer.",
}
E_THINK = ["U", "ET-1", "ET-2", "LC", "DA-1"]
NM_THINK = ["U", "ET-1", "ET-2", "DA-1", "DA-2", "P-1", "P-2", "LC"]
AG_THINK = ["U", "ET-1", "DA-1", "P-1"]
DOCRE = re.compile(r"^Document\s+\d+\s*:\s*(.*)$", re.DOTALL)
def body_of(raw):
    m = DOCRE.match(raw.strip())
    return m.group(1).strip() if m else raw.strip()
def build_user(docs, question):
    return "\n\n".join("Document %d.\n%s" % (i+1, body_of(d.get("text", ""))) for i, d in enumerate(docs)) + "\n\nQuestion: " + question
def first_listed(row):
    vidx = row["value_doc_idx"]
    first = min(vidx)
    raw = row["documents"][first].get("text", "")
    body = body_of(raw)
    cands = row["candidates"]
    distinct = sorted(set(str(v) for v in cands.values()))
    found = []
    for v in distinct:
        if any(isinstance(x, str) and str(x) == v for x in cands.values()):
            if v in body:
                found.append(v)
        else:
            if re.search(r"(?<!\d)" + re.escape(v) + r"(?!\d)", body):
                found.append(v)
    assert len(found) == 1, "FLV %s" % row.get("item_id")
    return next(x for x in cands.values() if str(x) == found[0])
def make_row(row, arm, thinking):
    gen, stratum = row["generator"], row["stratum"]
    uid = row.get("item_id") or "%s_%s" % (row["world_id"], stratum)
    gold = str(row["truth"]) if stratum in ("E", "AGREE") else "NONE"
    meta = dict(row.get("meta", {}))
    meta.update({"generator": gen, "stratum": stratum, "twin_id": row.get("twin_id"),
      "arm": arm, "candidates": row["candidates"], "value_doc_idx": row["value_doc_idx"],
      "first_listed_value": first_listed(row)})
    return {"cell": "%s.%s.%s" % (gen, stratum, arm), "cond": "%s.%s.%s" % (gen, stratum, arm),
      "doc": row["world_id"], "gold": gold, "gold_alt": gold, "key": "test_%s_%s" % (uid, arm),
      "meta": meta, "system": BASE + ARMS[arm], "thinking": thinking,
      "user": build_user(row["documents"], row["question"])}
def load_gen(g):
    p = Path("analysis/arbq/test/%s_test_items.jsonl" % g)
    return [json.loads(l) for l in p.read_text().splitlines()]
def worlds50(items, g):
    ws = sorted({x["world_id"] for x in items})
    if g != "G3":
        return set(ws[:50])
    l1 = sorted({x["world_id"] for x in items if x["meta"].get("level") == "L1"})[:25]
    l2 = sorted({x["world_id"] for x in items if x["meta"].get("level") == "L2"})[:25]
    return set(l1+l2)
def main():
    out = Path("analysis/arbq/test")
    for g in ["G1", "G2", "G3"]:
        items = load_gen(g)
        w50 = worlds50(items, g)
        think, t0 = [], []
        for row in items:
            s = row["stratum"]
            in50 = row["world_id"] in w50
            if s == "E":
                for a in E_THINK:
                    think.append(make_row(row, a, "on"))
                t0.append(make_row(row, "U", "off"))
            elif s in ("N", "M"):
                if in50:
                    for a in NM_THINK:
                        think.append(make_row(row, a, "on"))
            elif s == "AGREE":
                if in50:
                    for a in AG_THINK:
                        think.append(make_row(row, a, "on"))
        (out / ("test_%s_think.jsonl" % g)).write_text("\n".join(json.dumps(r) for r in think)+"\n")
        (out / ("test_%s_t0.jsonl" % g)).write_text("\n".join(json.dumps(r) for r in t0)+"\n")
        print("%s think=%d t0=%d" % (g, len(think), len(t0)))
if __name__ == "__main__":
    main()
