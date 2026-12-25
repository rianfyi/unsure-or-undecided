#!/usr/bin/env python3
"""W474 step 3: answer tokens via count_tokens; reasoning = out - answer."""
import json
import os
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[2]
MODEL = "claude-haiku-5-5"


def ct(client, text):
    return client.messages.count_tokens(
        model=MODEL, messages=[{"role": "user", "content": text}]).input_tokens


def main():
    rows = [json.loads(l) for l in
            open(ROOT / "analysis/reb_r3/rows.jsonl")]
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    base = ct(client, "x")
    print("baseline=%d" % base)
    out = ROOT / "analysis/reb_r3/toks.jsonl"
    with open(out, "w") as f:
        for i, r in enumerate(rows):
            a = ct(client, r["text"] or "x") - base
            rr = r["output_tokens"] - a
            f.write(json.dumps({"custom_id": r["custom_id"], "arm": r["arm"],
                                "article": r["article"], "rep": r["rep"],
                                "answer_tokens": a,
                                "reasoning_tokens": rr}) + "\n")
            if (i + 1) % 200 == 0:
                print("%d/%d" % (i + 1, len(rows)), flush=True)
    print("wrote %s %d" % (out, len(rows)))


if __name__ == "__main__":
    main()
