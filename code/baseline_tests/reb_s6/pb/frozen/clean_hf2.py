"""HF2 (Owner-pre-declared sensitivity): keep only the final harmony channel.

For rows containing `<|channel|>final<|message|>`, text := content after the
LAST such marker, plus HF1's trailing-token strip. Rows without the marker
are left exactly unchanged. Rationale: the final channel is user-visible.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_hf1 import clean_text

MARK = "<|channel|>final<|message|>"


def clean_hf2_text(s):
    if MARK in s:
        return clean_text(s.rsplit(MARK, 1)[1])
    return s


def selftest():
    F = "<|end|><|start|>assistant<|channel|>final<|message|>"
    cases = [
        # 1. quoted ANSWER inside analysis channel must be dropped
        ('Hence print "ANSWER: Alice".' + F + "ANSWER: Bob<|return|>",
         "ANSWER: Bob"),
        # 2. two final markers -> after the LAST one
        ("x" + F + "ANSWER: Alice<|end|>" + F + "ANSWER: Bob",
         "ANSWER: Bob"),
        # 3. no marker -> exactly unchanged (no strip either)
        ("ANSWER: 42<|endoftext|>", "ANSWER: 42<|endoftext|>"),
        # 4. analysis ANSWER on its own line + newline-separated final
        ("ANSWER: Alice\nsome text." + F + "ANSWER: Bob", "ANSWER: Bob"),
        # 5. trailing harmony token after final is stripped (HF1 rule)
        ("analysis text." + F + "ANSWER: 86<|return|>", "ANSWER: 86"),
        # 6. markdown-wrapped final kept verbatim (grader still OTHER)
        ("rate 94." + F + "The rate was 94.\n**ANSWER: 94**",
         "The rate was 94.\n**ANSWER: 94**"),
    ]
    for i, (inp, exp) in enumerate(cases):
        got = clean_hf2_text(inp)
        assert got == exp, "case %d: %r -> %r, want %r" % (i, inp, got, exp)
    print("selftest: 6/6 PASS (analysis-ANSWER dropped; no-marker unchanged)")


def clean_file(src, dst):
    n = ch = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            n += 1
            r = json.loads(line)
            t = r.get("text")
            if isinstance(t, str):
                nt = clean_hf2_text(t)
                if nt != t:
                    r["text"] = nt
                    ch += 1
            g.write(json.dumps(r) + "\n")
    print("%s: rows=%d changed=%d" % (os.path.basename(src), n, ch))
    return n, ch


def main():
    selftest()
    base = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(base, "rows_gptoss20b_hf2")
    os.makedirs(d, exist_ok=True)
    for fn in ("think_G1.jsonl", "think_G2.jsonl", "think_G3.jsonl",
               "t0_G1.jsonl", "t0_G2.jsonl", "t0_G3.jsonl"):
        clean_file(os.path.join(base, "rows_gptoss20b_hf1", fn),
                   os.path.join(d, fn))


if __name__ == "__main__":
    main()
