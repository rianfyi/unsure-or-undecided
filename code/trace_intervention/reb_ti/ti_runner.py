#!/usr/bin/env python3
"""W482 ti_runner.py: trace-intervention continuations (GPU, vLLM 0.28.0).

Raw-prompt completion: render chat template (system + user), append the
assistant reasoning opening (from the template), the task prefix, a space,
the inserted sentence; the model continues. Qwen runs through </think>;
gpt-oss runs the harmony analysis message through the final channel.

Sampling == Study 3 confirm (temp/top_p/top_k asserted in every request
and logged). Rows carry the sampling params as sent.
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time

THINK_END = "</think>"
QWEN_OPEN = "<think>"
ANALYSIS_MARK = "<|channel|>analysis<|message|>"
FINAL_MARK = "<|channel|>final<|message|>"
ANSWER_RE = re.compile(r"^\*{0,2}ANSWER:\s*(.*?)\s*\*{0,2}$", re.MULTILINE)
CAP_DEFAULT = 126976

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "reb_tr")))
try:
    import trace_features as tf
except Exception as e:
    print("FATAL: cannot import trace_features: %s" % e, file=sys.stderr)
    sys.exit(2)
MSA_DIR = os.environ.get("MSA_DIR", os.path.dirname(
    os.path.abspath(__file__)))
sys.path.insert(0, MSA_DIR)
try:
    from msa_grading_v2 import grade_v2
except Exception as e:
    print("WARN: msa_grading_v2 missing (%s); aux follows=0" % e)

    def grade_v2(a, g):
        return 0


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=CAP_DEFAULT)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-p", type=float, required=True)
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--think-kwargs", type=json.loads, default=None)
    ap.add_argument("--format", choices=["think-tag", "harmony"],
                    default="think-tag")
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--trust-remote-code",
                    action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-reps", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stats-json", default=None)
    return ap.parse_args()


def sampling_kwargs(max_tokens, temperature, top_p, top_k, seed):
    d = {"max_tokens": max_tokens, "temperature": temperature,
         "top_p": top_p, "top_k": top_k, "seed": seed}
    assert d["temperature"] is not None and d["top_p"] is not None
    assert d["top_k"] is not None
    return d


def split_cont(text, is_gpt):
    if is_gpt:
        i = text.find(FINAL_MARK)
        if i >= 0:
            return text[:i], text[i + len(FINAL_MARK):], True
        return text, "", False
    j = text.find(THINK_END)
    if j >= 0:
        return text[:j], text[j + len(THINK_END):], True
    return text, "", False


def parse_answer(answer_part):
    n, m = 0, None
    for mm in ANSWER_RE.finditer(answer_part or ""):
        m, n = mm, n + 1
    raw = m.group(1).strip() if m else None
    return (raw or None), n


def render_full(tok, t, think_kwargs):
    msgs = [{"role": "system", "content": t["system"]},
            {"role": "user", "content": t["user"]}]
    base = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True,
                                   **think_kwargs)
    joiner = " " + t["inserted"] if t["inserted"] else ""
    mark = ANALYSIS_MARK if t.get("is_gpt") else ""
    return base, base + mark + t["prefix_text"] + joiner


def post_switches(t, genreason):
    joiner = " " + t["inserted"] if t["inserted"] else ""
    full = t["prefix_text"] + joiner + " " + (genreason or "")
    cut = len(t["prefix_text"])
    ments = tf.value_mentions(full, t.get("a1", ""), t.get("a2", ""))
    seq = [(s, side) for s, _, side in ments]
    return sum(1 for i in range(1, len(seq))
               if seq[i][1] != seq[i - 1][1] and seq[i][0] >= cut)


def build_row(t, rep, tok, text, ctids, finish, prompt_ids, sp, model,
              revision):
    is_gpt = bool(t.get("is_gpt"))
    genreason, ans_part, closed = split_cont(text, is_gpt)
    rt = len(tok.encode(genreason)) if genreason else 0
    rw = len((genreason or "").split())
    at = len(tok.encode(ans_part)) if closed else 0
    araw, n_al = parse_answer(ans_part if closed else "")
    k = int(t.get("target_k", 1))
    vk = t.get("a1", "") if k == 1 else t.get("a2", "")
    vo = t.get("a2", "") if k == 1 else t.get("a1", "")
    try:
        import arbn_match_frozen as mf
        acls = mf.classify(araw or "", vk, vo)
    except Exception:
        acls = "gov" if (araw and grade_v2(araw, vk)) else "none"
    return {"key": t["key"], "rep": rep, "arm": t["arm"], "cut": t["cut"],
            "article": t.get("article"), "target_k": k,
            "prefix_tokens": len(prompt_ids),
            "remaining_completion_tokens": len(ctids),
            "remaining_reasoning_tokens": rt,
            "remaining_reasoning_words": rw,
            "text": text, "finish_reason": finish,
            "sampling": dict(sp), "model": model, "revision": revision,
            "think_closed": closed, "answer_raw": araw,
            "answer_norm": araw.strip() if araw else None,
            "n_answer_lines": n_al, "answer_class_k": acls,
            "post_switches": post_switches(t, genreason),
            "orig_words": t.get("orig_words"), "cut_words": t.get("cut_words"),
            "follows_aux": ("gov" if (araw and grade_v2(araw, vk))
                            else "none")}


def sha8(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:8]


def v1_block(tok, tasks, think_kwargs, is_gpt):
    print("V1 prefill fidelity (%d rows)" % min(3, len(tasks)))
    for t in tasks[:3]:
        base, full = render_full(tok, t, think_kwargs)
        mark = ANALYSIS_MARK if is_gpt else ""
        if is_gpt:
            ok = base.endswith("<|start|>assistant") or base.endswith(
                "<|start|>assistant\n")
            assert ok, "base missing assistant start: %r" % (base[-80:])
        else:
            assert base.endswith(QWEN_OPEN) or base.endswith(
                QWEN_OPEN + "\n"), "base missing opening: %r" % (base[-80:])
        assert full[len(base) + len(mark):] == t["prefix_text"] + (
            " " + t["inserted"] if t["inserted"] else ""), "prefix mismatch"
        head = t.get("orig_head", "")
        if is_gpt:
            assert head.lstrip().startswith(ANALYSIS_MARK), \
                "orig text lacks analysis mark: %r" % head[:80]
        else:
            assert not head.lstrip().startswith(QWEN_OPEN), \
                "anchor orig text has think tag: %r" % head[:80]
        print(" key=%s cut=%s arm=%s" % (t["key"], t["cut"], t["arm"]))
        print(" base_tail=%r" % base[-200:])
        print(" prefix_head=%r" % t["prefix_text"][:200])
        print(" prefix_tail=%r" % t["prefix_text"][-200:])
        print(" orig_head=%r" % head[:120])
    print("V1 PASS")


async def _generate_one(engine, sem, prompt_ids, sp, request_id):
    final = None
    async for out in engine.generate(
            {"prompt_token_ids": prompt_ids}, sp, request_id):
        final = out
    return final


def main():
    a = parse_args()
    think_kwargs = dict(a.think_kwargs) if a.think_kwargs else (
        {"reasoning_effort": "high"} if a.format == "harmony"
        else {"enable_thinking": True})
    tasks = []
    with open(a.tasks, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    tasks.sort(key=lambda t: t["key"])
    if a.limit and a.limit > 0:
        tasks = tasks[:a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    rows_path = os.path.join(a.out_dir, "rows.jsonl")
    done, seen = set(), 0
    if os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["key"], r["rep"]))
                except Exception:
                    pass
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    ekw = dict(model=a.model, tensor_parallel_size=a.tp,
               max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
               gpu_memory_utilization=a.gpu_memory_utilization,
               enable_prefix_caching=True,
               trust_remote_code=a.trust_remote_code)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**ekw))
    tok = engine.get_tokenizer()
    is_gpt = (a.format == "harmony")
    v1_block(tok, tasks, think_kwargs, is_gpt)
    revision = os.path.basename(a.model.rstrip("/"))
    t1 = time.time()
    pend = []
    for (ti, t) in enumerate(tasks):
        for rep in range(a.n_reps):
            if (t["key"], rep) in done:
                continue
            base, full = render_full(tok, t, think_kwargs)
            try:
                ids = tok.encode(full, add_special_tokens=False)
            except TypeError:
                ids = list(tok(full, add_special_tokens=False)["input_ids"])
            mt = a.max_tokens - len(ids)
            assert mt >= 2048, "prefix too long for %s" % t["key"]
            sp = sampling_kwargs(mt, a.temperature, a.top_p, a.top_k,
                                 t["seed"] + rep)
            print("sampling_sent key=%s %s" % (t["key"], json.dumps(sp)),
                  flush=True)
            pend.append((t, rep, full, list(ids),
                         SamplingParams(**sp), sp))
    print("pending=%d (skipped done=%d)" % (
        len(pend), len(tasks) * a.n_reps - len(pend)), flush=True)
    hdr = {"model": a.model, "revision": revision, "format": a.format,
           "think_kwargs": think_kwargs, "runner": "ti_runner",
           "sampling_used": {"temperature": a.temperature, "top_p": a.top_p,
                             "top_k": a.top_k},
           "max_tokens_cap": a.max_tokens, "n_reps": a.n_reps,
           "tasks": a.tasks, "tasks_sha": sha8(a.tasks),
           "n_tasks": len(tasks)}
    with open(os.path.join(a.out_dir, "header.json"), "w") as fh:
        json.dump(hdr, fh, indent=1)
        fh.write("\n")

    async def _gather():
        sem = asyncio.Semaphore(a.max_num_seqs)
        n_out, n_in, n_done = 0, 0, 0
        fh = open(rows_path, "a")
        try:
            async def _one(idx):
                (t, rep, full, ids, sp_o, sp) = pend[idx]
                async with sem:
                    final = await _generate_one(
                        engine, sem, ids, sp_o, "%s:r%d" % (t["key"], rep))
                return idx, final
            coro = [asyncio.create_task(_one(i)) for i in range(len(pend))]
            for c in asyncio.as_completed(coro):
                i, final = await c
                (t, rep, full, ids, sp_o, sp) = pend[i]
                ot = final.outputs[0]
                text = tok.decode(list(ot.token_ids))
                row = build_row(t, rep, tok, text, list(ot.token_ids),
                                ot.finish_reason, ids, sp, a.model, revision)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                n_done += 1
                n_out += len(ot.token_ids)
                if n_done % 25 == 0:
                    os.fsync(fh.fileno())
                    print("wrote %d/%d elapsed=%.0fs" % (
                        n_done, len(pend), time.time() - t1), flush=True)
            return n_out, len(pend)
        finally:
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
    n_out, _ = asyncio.run(_gather())
    try:
        engine.shutdown()
    except Exception:
        pass
    wall = time.time() - t1
    n_rows, parseable = 0, 0
    for line in open(rows_path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        n_rows += 1
        parseable += 1 if r.get("answer_raw") else 0
    done_d = {"rows": n_rows, "parseable": parseable,
              "parse_rate": round(parseable / n_rows, 4) if n_rows else 0.0,
              "sha256": sha8(rows_path), "wall_s": round(wall, 1),
              "gen_tokens": n_out,
              "gen_tokens_s": round(n_out / wall, 1) if wall > 0 else 0,
              "model": a.model, "n_reps": a.n_reps,
              "expected_rows": len(tasks) * a.n_reps}
    with open(os.path.join(a.out_dir, "DONE"), "w") as fh:
        json.dump(done_d, fh, indent=1)
        fh.write("\n")
    print("DONE " + json.dumps(done_d), flush=True)
    if a.stats_json:
        with open(a.stats_json, "w") as fh:
            json.dump({"gen_tokens": n_out, "wall_s": round(wall, 1),
                       "tokens_per_s": done_d["gen_tokens_s"],
                       "rows_per_h": round(n_rows / wall * 3600, 1)
                       if wall > 0 else 0, "rows": n_rows}, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main()
