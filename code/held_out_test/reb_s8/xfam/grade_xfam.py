#!/usr/bin/env python3
"""S553 smoke grading: HF1 (+HF2 for gpt) + x3, then the runner parse.

Reads a pulled unit dir (rows.jsonl + header.json) and the smoke task
file. Prints a per-arm table: n, capped, think_closed, follows
distribution, CHECK present/correct (EC arm), EOS/template artefacts.
Exits nonzero on a config signature: zero usable rows in any arm, or a
uniform failure across all rows. Capability failures (wrong value,
unnecessary abstention, noncanonical) pass.
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analysis" / "arbq" / "test"))
sys.path.insert(0, str(REPO / "analysis" / "arbq" / "dev_readout"))
sys.path.insert(0, str(REPO / "analysis" / "arbq2"))
sys.path.insert(0, str(REPO / "analysis" / "reb_s8" / "xfam"))
sys.path.insert(0, str(REPO / "analysis" / "reb_r2"))
import clean_hf1
import clean_hf2
import x3_normalize
import grade_r2

CHECK_RE = re.compile(r"CHECK\s*:\s*(yes|no)", re.IGNORECASE)
USABLE = ("a", "b", "CONFLICT")


def clean(text, gpt):
    t0 = clean_hf1.clean_text(text or "")
    if gpt:
        t0 = clean_hf2.clean_hf2_text(t0)
    t1 = x3_normalize.x3_normalize(t0)
    return t1, (t1 != t0)


def transfer_class(cleaned, task):
    c = task["meta"]["candidates"]
    cls, _ = grade_r2.grade_r2(cleaned, c)
    return cls


def check_of(cleaned):
    m = CHECK_RE.search(cleaned or "")
    return m.group(1).lower() if m else None


def main(out_dir, tasks_path):
    tasks = {}
    for line in open(tasks_path):
        line = line.strip()
        if line:
            r = json.loads(line)
            tasks[r["key"]] = r
    hdr = json.load(open(Path(out_dir) / "header.json"))
    fmt = hdr["format"]
    gpt = (fmt == "harmony")
    thinking = hdr["thinking"]
    ends = hdr.get("think_ends") or ["</think>"]
    n_cap = int(hdr.get("max_tokens", 126976))
    rows = [json.loads(l) for l in open(Path(out_dir) / "rows.jsonl")
            if l.strip()]
    assert rows, "no rows"
    by_arm, x3n, usable = {}, 0, 0
    for r in rows:
        t = tasks[r["key"]]
        arm = t["meta"]["arm"]
        cap = (r.get("finish_reason") == "length"
               or int(r.get("completion_tokens", 0)) >= n_cap)
        cl, ch = clean(r.get("text"), gpt)
        x3n += bool(ch)
        cls = transfer_class(cl, t)
        ck = check_of(cl) if arm == "EC" else None
        want = ("yes" if t["meta"]["stratum"] == "E" else "no"
                if arm == "EC" else None)
        ok = (cls in USABLE and not cap and r.get("think_closed"))
        if arm == "EC":
            ok = ok and ck is not None
        usable += bool(ok)
        c = by_arm.setdefault(arm, {"n": 0, "cap": 0, "closed": 0,
                                    "ok": 0, "classes": {}, "check": {},
                                    "artefacts": []})
        c["n"] += 1
        c["cap"] += bool(cap)
        c["closed"] += bool(r.get("think_closed"))
        c["ok"] += bool(ok)
        c["classes"][cls] = c["classes"].get(cls, 0) + 1
        if arm == "EC":
            lab = ("missing" if ck is None
                   else ("correct" if ck == want else "wrong"))
            c["check"][lab] = c["check"].get(lab, 0) + 1
        if not r.get("think_closed"):
            c["artefacts"].append((r["key"], r["rep"], "think-open"))
        if not (r.get("text") or "").strip():
            c["artefacts"].append((r["key"], r["rep"], "empty-text"))
    print("model=%s rows=%d usable=%d x3_changed=%d" %
          (hdr.get("model"), len(rows), usable, x3n))
    bad = []
    for arm in sorted(by_arm):
        c = by_arm[arm]
        print("%s n=%d cap=%d closed=%d ok=%d classes=%s check=%s" % (
            arm, c["n"], c["cap"], c["closed"], c["ok"], c["classes"],
            c["check"]))
        for a in c["artefacts"][:6]:
            print("  artefact %s rep=%s %s" % a)
        if c["ok"] == 0:
            bad.append(arm)
    if bad:
        print("CONFIG-FAIL arms with zero usable rows: %s" % bad)
        return 2
    if usable == 0:
        print("CONFIG-FAIL uniform failure across all rows")
        return 2
    print("SMOKE-PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
