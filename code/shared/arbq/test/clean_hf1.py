"""HF1: strip trailing EOS-token run from row `text` fields only (binding notes/P1_ARBQ_HARNESS_FIX_H1_2026-09-25.md)."""
import json
import os
import re

TOKENS = ["<|endoftext|>", "<|ifm|im_end|>", "<|im_end|>", "<|eot_id|>",
          "<|return|>", "<|end|>", "</s>"]
_ALT = "|".join(re.escape(t) for t in sorted(TOKENS, key=len, reverse=True))
_RX = re.compile(r"(?:%s)\s*$" % _ALT)


def clean_text(s):
    while True:
        ns = _RX.sub("", s, count=1)
        if ns == s:
            return s
        s = ns


def selftest():
    cases = [
        ("ANSWER: 86<|endoftext|>", "ANSWER: 86"),
        ("ANSWER: Kester Jarrow<|im_end|>", "ANSWER: Kester Jarrow"),
        ("A <|endoftext|> B", "A <|endoftext|> B"),
        ("ANSWER: 1<|endoftext|><|im_end|></s>", "ANSWER: 1"),
        ("ANSWER: 86<|endoftext|>\n", "ANSWER: 86"),
    ]
    for i, (inp, exp) in enumerate(cases):
        got = clean_text(inp)
        assert got == exp, "case %d: %r -> %r, want %r" % (i, inp, got, exp)
    print("selftest: 5/5 PASS (middle-token case unchanged)")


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
                nt = clean_text(t)
                if nt != t:
                    r["text"] = nt
                    ch += 1
            g.write(json.dumps(r) + "\n")
    print("%s: rows=%d changed=%d" % (os.path.basename(src), n, ch))
    return n, ch


def main():
    selftest()
    base = os.path.dirname(os.path.abspath(__file__))
    for name in ("rows_qwen", "rows_olmo7t"):
        d = os.path.join(base, name + "_hf1")
        os.makedirs(d, exist_ok=True)
        for fn in sorted(os.listdir(os.path.join(base, name))):
            if fn.endswith(".jsonl"):
                clean_file(os.path.join(base, name, fn), os.path.join(d, fn))


if __name__ == "__main__":
    main()
