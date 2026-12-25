#!/usr/bin/env python3
"""W482 TI task builder (CPU only, no generation).

Reads V0 contra legN rows (reps 0-3) + tasks_legN_final (system/user),
computes C1/C2 with the frozen W472 detector, writes
tasks_ti_{model}.jsonl (one row per trace x cut x arm) + exclusions log.
"""
import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "..", "reb_tr"))
import trace_features as tf

NEU = "I have now read both passages and the question."
ARMS = ("NONE", "NEU", "CLM", "DEC")
SEED0 = 6200


def inserted(arm, k):
    if arm == "NONE":
        return ""
    if arm == "NEU":
        return NEU
    if arm == "CLM":
        return "Only passage %d states the operative fact." % k
    if arm == "DEC":
        return "The value from passage %d is the one to report." % k
    raise ValueError(arm)


def sent_ends(text):
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]
    ends.append(len(text))
    return ends


def words(n_text):
    return len(n_text.split())


def cuts(reasoning, a1, a2):
    """Return (c1_end or None, c1_reason, c2_end or None, c2_reason)."""
    W = words(reasoning)
    ments = tf.value_mentions(reasoning, a1, a2)
    sides = set(s for _, _, s in ments)
    if len(sides) < 2:
        return None, "values-never-appear", None, "values-never-appear"
    seen, j = set(), None
    for i, (_, _, s) in enumerate(ments):
        seen.add(s)
        if len(seen) == 2:
            j = i
            break
    ends = sent_ends(reasoning)
    hit = ments[j][0]
    c1 = next(e for e in ends if e > hit)
    c1w = words(reasoning[:c1])
    c1r = None if W - c1w >= 50 else "short-tail"
    tgt = W / 2.0
    c2 = min(ends, key=lambda e: (abs(words(reasoning[:e]) - tgt), e))
    c2w = words(reasoning[:c2])
    if c2w - c1w < 50:
        c2r = "c2-too-close-c1"
    elif W - c2w < 50:
        c2r = "short-tail"
    else:
        c2r = None
    return (c1 if c1r is None else None), (c1r or "ok"), \
        (c2 if c2r is None else None), (c2r or "ok")


def sha8(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:8]


def load_prompts(tasks_path):
    out = {}
    with open(tasks_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                t = json.loads(line)
                out[t["key"]] = (t.get("system", ""), t.get("user", ""))
    return out


def build(rows_path, prompts, model_tag, is_gpt, out_path, excl_path):
    tasks, excl = [], []
    with open(rows_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            if m.get("arm") != "V0" or m.get("edit") != "contra":
                continue
            if int(r.get("rep", -1)) > 3:
                continue
            key0 = r.get("key")
            if key0 not in prompts:
                excl.append({"key": key0, "cut": "*", "reason": "no-task"})
                continue
            sys_p, user_p = prompts[key0]
            a1, a2 = m.get("a1", ""), m.get("a2", "")
            rea = tf.extract_reasoning(str(r.get("text") or ""),
                                       str(r.get("model") or ""))
            W = words(rea)
            c1, c1why, c2, c2why = cuts(rea, a1, a2)
            k = int(m.get("target_k", 1))
            art = str(m.get("cluster", r.get("doc", "?")))
            for cut, end, why in (("C1", c1, c1why), ("C2", c2, c2why)):
                if end is None:
                    excl.append({"key": key0, "rep": r.get("rep"),
                                 "cut": cut, "reason": why})
                    continue
                prefix = rea[:end]
                for arm in ARMS:
                    tasks.append({
                        "key": "%s:r%d:%s:%s" % (key0, r.get("rep"), cut,
                                                arm),
                        "orig_key": key0, "article": art, "rep": r.get("rep"),
                        "cut": cut, "arm": arm, "target_k": k,
                        "a1": a1, "a2": a2, "system": sys_p, "user": user_p,
                        "prefix_text": prefix, "inserted": inserted(arm, k),
                        "model_tag": model_tag, "is_gpt": is_gpt,
                        "orig_words": W, "cut_words": words(prefix),
                        "orig_head": str(r.get("text") or "")[:120]})
    tasks.sort(key=lambda t: t["key"])
    for i, t in enumerate(tasks):
        t["seed"] = SEED0 + i
    with open(out_path, "w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(excl_path, "w", encoding="utf-8") as fh:
        for e in excl:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    return tasks, excl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model-tag", required=True, choices=["anchor", "20b",
                                                           "120b"])
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    prompts = load_prompts(a.tasks)
    out = os.path.join(a.out_dir, "tasks_ti_%s.jsonl" % a.model_tag)
    exc = os.path.join(a.out_dir, "excl_ti_%s.jsonl" % a.model_tag)
    tasks, excl = build(a.rows, prompts, a.model_tag,
                        a.model_tag != "anchor", out, exc)
    print("model=%s tasks=%d excl=%d sha=%s" % (
        a.model_tag, len(tasks), len(excl), sha8(out)))
    for cut in ("C1", "C2"):
        row = " ".join("%s=%d" % (arm, sum(
            1 for t in tasks if t["cut"] == cut and t["arm"] == arm))
            for arm in ARMS)
        print(" %s: %s" % (cut, row))
    rs = {}
    for e in excl:
        rs[(e["cut"], e["reason"])] = rs.get((e["cut"], e["reason"]), 0) + 1
    for k in sorted(rs):
        print(" excl %s %s: %d" % (k[0], k[1], rs[k]))


if __name__ == "__main__":
    main()
