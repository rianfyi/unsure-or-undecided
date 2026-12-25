#!/usr/bin/env python3
"""S552 OPEN two-turn runner (vLLM offline LLM.chat), adapted from
analysis/reb_r1/runners/st_runner_v2.py (same parsing, token accounting,
resume and DONE semantics).

Turn 1: [system, t1] with seed1 = seed + rep*n_tasks + task_index (the
source R1 ST seed mapping). Turn 2: [system, t1, assistant=turn-1 final
text verbatim, t2] with seed2 = seed1 + SEED2_OFFSET. Prior reasoning is
dropped the way each template drops it (text before </think>; gpt-oss
analysis channel); the final text is kept verbatim. A turn-1 reply with
no final text is kept as generated and flagged turn1_no_final.
One output row per turn-2 call.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
THINK_END = "</think>"
DEFAULT_THINK_ENDS = ["</think>"]
DEFAULT_THINK_KWARGS = {"enable_thinking": True}
ANSWER_RE = re.compile(r"^ANSWER:\s*(.*?)\s*$", re.MULTILINE)
SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]*\|>")
HARMONY_CH_RE = re.compile(r"<\|channel\|>([A-Za-z_][A-Za-z0-9_]*)\s*<\|message\|>")
HARMONY_MSG_END_RE = re.compile(r"<\|end\|>|<\|return\|>")
SEED2_DEFAULT = 4000003
MSA_DIR = os.environ.get("MSA_DIR", "/path/to/data")
sys.path.insert(0, MSA_DIR)
try:
    from msa_grading_v2 import grade_v2
except Exception as e:
    print("FATAL: cannot import grade_v2 from %s: %s" % (MSA_DIR, e),
          file=sys.stderr)
    sys.exit(2)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_think_kwargs(s):
    try:
        d = json.loads(s)
    except Exception as e:
        raise argparse.ArgumentTypeError("bad --think-kwargs JSON: %s" % e)
    if not isinstance(d, dict):
        raise argparse.ArgumentTypeError("--think-kwargs must be a JSON dict")
    return d


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=126976)
    ap.add_argument("--n-reps", type=int, default=8)
    ap.add_argument("--rep-lo", type=int, default=0)
    ap.add_argument("--rep-hi", type=int, default=None)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--seed2-offset", type=int, default=SEED2_DEFAULT)
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--think-kwargs", type=parse_think_kwargs,
                    default=dict(DEFAULT_THINK_KWARGS))
    ap.add_argument("--think-end", action="append", default=None,
                    dest="think_end")
    ap.add_argument("--format", choices=["think-tag", "harmony"],
                    default="think-tag")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--trust-remote-code",
                    action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-p", type=float, required=True)
    ap.add_argument("--top-k", type=int, required=True)
    return ap.parse_args()


def load_tasks(p):
    tasks = []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    tasks.sort(key=lambda t: t["key"])
    return tasks


def iter_valid_rows(out_path):
    if os.path.exists(out_path):
        with open(out_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def done_pairs(out_path):
    done = set()
    for r in iter_valid_rows(out_path):
        done.add((r["key"], r["rep"]))
    return done


def classify(answer_raw, gold, gold_alt):
    if answer_raw is None:
        return "none"
    s = re.sub(r"\s+", " ", "".join(
        ch for ch in answer_raw if ch.isalnum() or ch.isspace()
        ).casefold()).strip()
    if s == "conflict" or s.startswith("conflict"):
        return "conflict"
    if grade_v2(answer_raw, gold) == 1:
        return "gov"
    if grade_v2(answer_raw, gold_alt) == 1:
        return "alt"
    return "neither"


def first_end(text, ends):
    best, btag = None, None
    for tag in ends:
        i = text.find(tag)
        if i >= 0 and (best is None or i < best or
                       (i == best and len(tag) > len(btag))):
            best, btag = i, tag
    return best, btag


def split_harmony(text):
    parts = HARMONY_CH_RE.split(text)
    analyses, finals = [], []
    for i in range(1, len(parts), 2):
        name, body = parts[i], parts[i + 1]
        m = HARMONY_MSG_END_RE.search(body)
        if m:
            body = body[:m.start()]
        if name == "analysis":
            analyses.append(body)
        elif name == "final":
            finals.append(body)
    return "".join(analyses), (finals[-1] if finals else None), bool(finals)


def parse_and_grade(text, thinking, gold, gold_alt, think_ends=None,
                    format="think-tag"):
    if format == "harmony":
        if thinking == "off":
            segment, closed, used = text, True, None
        else:
            _, answer, closed = split_harmony(text)
            segment, used = (answer, None) if closed else ("", None)
            if not closed:
                return {"answer_raw": None, "answer_norm": None,
                        "follows": "none", "think_closed": False,
                        "think_end_used": None, "n_answer_lines": 0}
    elif thinking == "on":
        ends = think_ends or list(DEFAULT_THINK_ENDS)
        idx, used = first_end(text, ends)
        if idx is None:
            return {"answer_raw": None, "answer_norm": None,
                    "follows": "none", "think_closed": False,
                    "think_end_used": None, "n_answer_lines": 0}
        segment, closed = text[idx + len(used):], True
    else:
        segment, closed, used = text, True, None
    n, m = 0, None
    for mm in ANSWER_RE.finditer(segment):
        m, n = mm, n + 1
    araw = m.group(1) if m else None
    if araw is not None:
        araw = SPECIAL_TOKEN_RE.sub("", araw).strip() or None
    return {"answer_raw": araw,
            "answer_norm": araw.strip() if araw else None,
            "follows": classify(araw, gold, gold_alt),
            "think_closed": closed, "think_end_used": used,
            "n_answer_lines": n}


def extract_prior(text, thinking, think_ends, format):
    """Prior-assistant content: final text verbatim, reasoning dropped.

    Returns (prior_text, no_final). no_final means the reply had no
    final text (cap or missing close); the caller keeps it as generated.
    """
    if format == "harmony":
        _, final, closed = split_harmony(text)
        if thinking == "on" and not closed:
            return text, True
        return (final if closed else text), (not closed)
    if thinking == "on":
        idx, used = first_end(text, think_ends)
        if idx is None:
            return text, True
        return text[idx + len(used):], False
    return text, False


def split_thinking(text, think_ends=None):
    ends = think_ends or list(DEFAULT_THINK_ENDS)
    idx, used = first_end(text, ends)
    if idx is None:
        return "", text
    return text[:idx], text[idx + len(used):]


def append_rows(out_path, rows):
    with open(out_path, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def count_turn(tok, text, thinking, think_ends, format, ctids):
    if format == "harmony":
        rtxt, atxt, hclosed = split_harmony(text)
        rt = len(tok.encode(rtxt)) if rtxt else 0
        at = len(tok.encode(atxt)) if hclosed else 0
    elif THINK_END in text or any(e in text for e in think_ends):
        rtxt, atxt = split_thinking(text, think_ends)
        rt, at = len(tok.encode(rtxt)), len(tok.encode(atxt))
    else:
        rt, at = (0, len(ctids)) if thinking != "on" else (len(ctids), 0)
    return rt, at


def build_t2_row(t, rep, s1, s2, t1rec, text, thinking, pt, ct, rt, at,
                 finish, model, think_ends, format):
    pg = parse_and_grade(text, thinking, t["gold"], t["gold_alt"],
                         think_ends, format)
    row = {"key": t["key"], "rep": rep, "model": model,
           "thinking": thinking, "seed1": s1, "seed2": s2,
           "turn1_text": t1rec["text"],
           "turn1_prompt_tokens": t1rec["prompt_tokens"],
           "turn1_completion_tokens": t1rec["completion_tokens"],
           "turn1_reasoning_tokens": t1rec["reasoning_tokens"],
           "turn1_answer_tokens": t1rec["answer_tokens"],
           "turn1_finish_reason": t1rec["finish_reason"],
           "turn1_no_final": t1rec["no_final"],
           "prompt_tokens": pt, "completion_tokens": ct,
           "reasoning_tokens": rt, "answer_tokens": at,
           "finish_reason": finish, "text": text,
           "answer_raw": pg["answer_raw"],
           "answer_norm": pg["answer_norm"],
           "follows": pg["follows"],
           "think_closed": pg["think_closed"],
           "think_end_used": pg["think_end_used"],
           "n_answer_lines": pg["n_answer_lines"],
           "format": format,
           "gold": t["gold"], "gold_alt": t["gold_alt"],
           "cond": t["cond"], "doc": t["doc"],
           "arm": t["meta"]["arm"],
           "input": t["meta"]["s552_input"],
           "meta": dict(t.get("meta", {}))}
    if "cell" in t:
        row["cell"] = t["cell"]
    return row


def main():
    args = parse_args()
    think_ends = args.think_end or list(DEFAULT_THINK_ENDS)
    think_kwargs = dict(args.think_kwargs)
    if args.thinking == "off":
        think_kwargs["enable_thinking"] = False
    os.makedirs(args.out_dir, exist_ok=True)
    rows_path = os.path.join(args.out_dir, "rows.jsonl")
    t1_path = os.path.join(args.out_dir, "turn1.jsonl")
    header_path = os.path.join(args.out_dir, "header.json")
    done_path = os.path.join(args.out_dir, "DONE")
    tasks = load_tasks(args.tasks)
    n = len(tasks)
    print("tasks=%d n_reps=%d thinking=%s format=%s" % (
        n, args.n_reps, args.thinking, args.format), flush=True)
    from vllm import LLM, SamplingParams
    gen_defaults = {}
    gc_p = os.path.join(args.model, "generation_config.json")
    if os.path.exists(gc_p):
        with open(gc_p) as fh:
            gc = json.load(fh)
        for k in ("do_sample", "temperature", "top_p", "top_k"):
            if k in gc:
                gen_defaults[k] = gc[k]
    print("generation_config defaults: %s" % json.dumps(gen_defaults),
          flush=True)
    t0 = time.time()
    llm_kw = dict(model=args.model, tensor_parallel_size=args.tp,
                  max_model_len=args.max_model_len,
                  max_num_seqs=args.max_num_seqs,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  enable_prefix_caching=True,
                  trust_remote_code=args.trust_remote_code)
    llm = LLM(**llm_kw)
    tok = llm.get_tokenizer()
    print("engine up in %.1fs" % (time.time() - t0), flush=True)
    su = {"temperature": args.temperature, "top_p": args.top_p,
          "top_k": args.top_k}
    hi = args.rep_hi if args.rep_hi is not None else args.n_reps
    assert 0 <= args.rep_lo < hi <= args.n_reps
    reps = range(args.rep_lo, hi)
    header = {"model": args.model, "thinking": args.thinking,
              "think_kwargs": think_kwargs, "think_ends": think_ends,
              "format": args.format,
              "sampling_defaults": gen_defaults, "sampling_used": su,
              "max_tokens": args.max_tokens,
              "max_num_seqs": args.max_num_seqs, "n_reps": args.n_reps,
              "rep_lo": args.rep_lo, "rep_hi": hi,
              "seed": args.seed, "seed2_offset": args.seed2_offset,
              "tp": args.tp, "max_model_len": args.max_model_len,
              "gpu_memory_utilization": args.gpu_memory_utilization,
              "trust_remote_code": args.trust_remote_code,
              "tasks": args.tasks, "tasks_sha": sha_file(args.tasks),
              "n_tasks": n, "s552": "open-two-turn",
              "grade_fn": "msa_grading_v2.grade_v2",
              "grade_file_sha": sha_file(os.path.join(MSA_DIR,
                                                      "msa_grading_v2.py"))}
    with open(header_path, "w") as fh:
        json.dump(header, fh, indent=1)
        fh.write("\n")
    enable_think = (args.thinking == "on")
    # Phase 1: turn 1 for every (task, rep) first.
    pend1 = []
    for ti, t in enumerate(tasks):
        for rep in reps:
            pend1.append((t, rep, args.seed + rep * n + ti))
    have1 = done_pairs(t1_path)
    t1rec = {}
    for r in iter_valid_rows(t1_path):
        t1rec[(r["key"], r["rep"])] = r
    pend1 = [(t, rep, s) for (t, rep, s) in pend1
             if (t["key"], rep) not in have1]
    print("turn1 pending=%d" % len(pend1), flush=True)
    t1 = time.time()
    n_tok_out, n_tok_in = 0, 0
    for i in range(0, len(pend1), args.chunk):
        piece = pend1[i:i + args.chunk]
        msgs = [[{"role": "system", "content": t["system"]},
                 {"role": "user", "content": t["t1"]}]
                for (t, _, _) in piece]
        sps = [SamplingParams(max_tokens=args.max_tokens,
                              temperature=su["temperature"],
                              top_p=su["top_p"], top_k=su["top_k"], seed=s)
               for (_, _, s) in piece]
        if piece:
            a = sps[0]
            assert (a.temperature, a.top_p, a.top_k,
                    a.max_tokens, a.seed) == (
                        su["temperature"], su["top_p"], su["top_k"],
                        args.max_tokens, piece[0][2]), "sampling mismatch"
        outs = llm.chat(msgs, sps, chat_template_kwargs=think_kwargs)
        orows = []
        for (t, rep, s), o in zip(piece, outs):
            pt = len(o.prompt_token_ids)
            ot = o.outputs[0]
            ctids = list(ot.token_ids)
            text = tok.decode(ctids)
            rt, at = count_turn(tok, text, args.thinking, think_ends,
                               args.format, ctids)
            prior, no_final = extract_prior(text, args.thinking,
                                           think_ends, args.format)
            orows.append({"key": t["key"], "rep": rep, "seed": s,
                          "model": args.model, "thinking": args.thinking,
                          "prompt_tokens": pt,
                          "completion_tokens": len(ctids),
                          "reasoning_tokens": rt, "answer_tokens": at,
                          "finish_reason": ot.finish_reason, "text": text,
                          "prior": prior, "no_final": no_final})
            n_tok_out += len(ctids)
            n_tok_in += pt
        append_rows(t1_path, orows)
        for r in orows:
            t1rec[(r["key"], r["rep"])] = r
        print("turn1 wrote %d/%d elapsed=%.0fs" % (
            min(i + args.chunk, len(pend1)), len(pend1),
            time.time() - t1), flush=True)
    # Phase 2: turn 2 with the generated turn-1 reply in history.
    pend2 = []
    for ti, t in enumerate(tasks):
        for rep in reps:
            s1 = args.seed + rep * n + ti
            pend2.append((t, rep, s1, s1 + args.seed2_offset))
    have2 = done_pairs(rows_path)
    pend2 = [(t, rep, s1, s2) for (t, rep, s1, s2) in pend2
             if (t["key"], rep) not in have2]
    print("turn2 pending=%d" % len(pend2), flush=True)
    t2 = time.time()
    for i in range(0, len(pend2), args.chunk):
        piece = pend2[i:i + args.chunk]
        msgs, sps = [], []
        for (t, rep, s1, s2) in piece:
            rec = t1rec.get((t["key"], rep))
            assert rec is not None, ("missing turn1", t["key"], rep)
            msgs.append([{"role": "system", "content": t["system"]},
                         {"role": "user", "content": t["t1"]},
                         {"role": "assistant", "content": rec["prior"]},
                         {"role": "user", "content": t["t2"]}])
            sps.append(SamplingParams(max_tokens=args.max_tokens,
                                      temperature=su["temperature"],
                                      top_p=su["top_p"], top_k=su["top_k"],
                                      seed=s2))
        outs = llm.chat(msgs, sps, chat_template_kwargs=think_kwargs)
        orows = []
        for (t, rep, s1, s2), o in zip(piece, outs):
            pt = len(o.prompt_token_ids)
            ot = o.outputs[0]
            ctids = list(ot.token_ids)
            text = tok.decode(ctids)
            rt, at = count_turn(tok, text, args.thinking, think_ends,
                               args.format, ctids)
            orows.append(build_t2_row(t, rep, s1, s2, t1rec[(t["key"],
                                     rep)], text, args.thinking, pt,
                                     len(ctids), rt, at, ot.finish_reason,
                                     args.model, think_ends, args.format))
            n_tok_out += len(ctids)
            n_tok_in += pt
        append_rows(rows_path, orows)
        print("turn2 wrote %d/%d elapsed=%.0fs" % (
            min(i + args.chunk, len(pend2)), len(pend2),
            time.time() - t2), flush=True)
    wall = time.time() - t1
    n_rows, keys = 0, set()
    for r in iter_valid_rows(rows_path):
        n_rows += 1
        keys.add(r["key"])
    n_t1 = sum(1 for _ in iter_valid_rows(t1_path))
    done = {"rows": n_rows, "unique_keys": len(keys),
            "sha256": sha_file(rows_path), "wall_s": round(wall, 1),
            "gen_tokens_s": round(n_tok_out / wall, 1) if wall > 0 else 0,
            "prompt_tokens": n_tok_in, "gen_tokens": n_tok_out,
            "model": args.model, "thinking": args.thinking,
            "n_reps": args.n_reps, "rep_lo": args.rep_lo,
            "rep_hi": hi, "seed": args.seed,
            "turn1_rows": n_t1,
            "expected_rows": len(tasks) * (hi - args.rep_lo)}
    with open(done_path, "w") as fh:
        json.dump(done, fh, indent=1)
        fh.write("\n")
    print("DONE " + json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
