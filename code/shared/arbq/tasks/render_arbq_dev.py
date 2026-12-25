"""Render ARB-Q DEV task files (W335). LOCAL ONLY."""
import json, re, hashlib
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
THINK8 = ["U","ET-1","ET-2","DA-1","DA-2","P-1","P-2","LC"]
AGREE4 = ["U","ET-1","DA-1","P-1"]
DOCRE = re.compile(r"^Document\s+\d+\s*:\s*(.*)$", re.DOTALL)
def body_of(raw):
    m = DOCRE.match(raw.strip())
    return (m.group(1).strip() if m else raw.strip())
def build_user(docs, question):
    blocks = []
    for i, d in enumerate(docs):
        raw = d.get("text", "") if isinstance(d, dict) else str(d)
        blocks.append(f"Document {i+1}.\n{body_of(raw)}")
    return "\n\n".join(blocks) + f"\n\nQuestion: {question}"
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
    assert len(found) == 1, f"FLV ambiguous {row.get('item_id', row['world_id'])}: {found} in {body[:120]}"
    orig = next(x for x in cands.values() if str(x) == found[0])
    return orig
def item_uid(row):
    if row.get("item_id"):
        return row["item_id"]
    t = row.get("truth")
    ts = "NONE" if t is None else str(t)
    return f"{row['world_id']}_{row['stratum']}_{ts}"
def make_row(row, arm, thinking):
    gen, stratum = row["generator"], row["stratum"]
    uid = item_uid(row)
    cell = f"{gen}.{stratum}.{arm}"
    gold = str(row["truth"]) if stratum in ("E", "AGREE") else "NONE"
    meta = dict(row.get("meta", {}))
    meta.update({"generator": gen, "stratum": stratum, "twin_id": row.get("twin_id"),
      "arm": arm, "candidates": row["candidates"], "value_doc_idx": row["value_doc_idx"],
      "first_listed_value": first_listed(row)})
    return {"cell": cell, "cond": cell, "doc": row["world_id"], "gold": gold,
      "gold_alt": gold, "key": f"arbq_{uid}_{arm}", "meta": meta,
      "system": BASE + ARMS[arm], "thinking": thinking,
      "user": build_user(row["documents"], row["question"])}
def main():
    items = []
    for g in ["G1", "G2", "G3"]:
        for line in Path(f"analysis/arbq/{g}/dev_items.jsonl").read_text().splitlines():
            items.append(json.loads(line))
    think, t0 = [], []
    for row in items:
        s = row["stratum"]
        arms = THINK8 if s in ("E", "N", "M") else AGREE4
        for a in arms:
            think.append(make_row(row, a, "on"))
        if s in ("E", "N", "M"):
            t0.append(make_row(row, "U", "off"))
    out = Path("analysis/arbq/tasks")
    out.mkdir(parents=True, exist_ok=True)
    for p, rows in [("arbq_dev_think.jsonl", think), ("arbq_dev_t0.jsonl", t0)]:
        with open(out / p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"think={len(think)} t0={len(t0)}")
if __name__ == "__main__":
    main()
