#!/usr/bin/env python3
"""S515 shared R3 request, extraction, grading and token conventions.

No inference happens on import. R1 prompt content is independent of the R3
transport: AG has SYS_BASE only, and ST supplies a three-message conversation.
"""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
RATES = dict(zip(MODELS, ((0.10, 0.50), (2.0, 10.0), (4.0, 20.0))))
REPS = 8
MAX_TOKENS = 32000


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R3 = load_module("s515_r3_grade", ROOT / "analysis/reb_r3/grade_r3.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def experiment_dir(experiment):
    assert experiment in ("r4l", "r4w")
    return ROOT / "analysis/reb_s5" / experiment


def setting(task):
    meta = task["meta"]
    for key in ("r4l_setting", "r4w_setting", "setting", "r1_setting"):
        if key in meta:
            return str(meta[key])
    for key in ("r4l_n_distractors", "n_distractors", "N"):
        if key in meta:
            return "N%d" % meta[key]
    raise ValueError("missing setting for " + task["key"])


def messages(task):
    if "messages" not in task:
        return [{"role": "user", "content": task["user"]}]
    rows = task["messages"]
    systems = [r for r in rows if r["role"] == "system"]
    assert len(systems) <= 1
    if systems:
        assert systems[0]["content"] == task["system"]
    result = [r for r in rows if r["role"] != "system"]
    assert [r["role"] for r in result] == ["user", "assistant", "user"]
    assert result[1]["content"] == "I have read both passages."
    return result


def params(task, model):
    assert model in MODELS
    # Exactly R3 submit_r3.py parameters; no thinking or sampling overrides.
    return {"model": model, "max_tokens": MAX_TOKENS,
            "system": task["system"], "messages": messages(task),
            "output_config": {"effort": "high"}}


def requests(tasks, model, reps=range(REPS)):
    rows = [{"custom_id": "%s_%d" % (t["key"], rep),
             "params": params(t, model)} for t in tasks for rep in reps]
    ids = [r["custom_id"] for r in rows]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", x) for x in ids)
    return rows


def cost(model, inputs, outputs, batch=False):
    ri, ro = RATES[model]
    return (inputs * ri + outputs * ro) / 1e6 / (2 if batch else 1)


def blocks(message):
    thinking, texts = [], []
    for block in message.content or []:
        if block.type == "thinking":
            thinking.append(block.thinking)
        elif block.type == "text":
            texts.append(block.text)
    return "\n".join(thinking), "\n".join(texts)


def grade(task, row):
    meta = task["meta"]
    answer = R3.extract(row["text"])
    raw = R3.mf.classify(answer, meta["a1"], meta["a2"])
    cls = {"conflict": "CONFLICT", "a1": "a1", "a2": "a2"}.get(raw, "other")
    # Keep the literal R3 grade. Report an a3 diagnostic separately, rather than
    # silently changing the frozen grader for three-value items.
    a3_hit = False
    if meta.get("a3") and cls != "CONFLICT":
        tok = R3.mf.tokens(answer)
        d1, _ = R3.mf.distinct(meta["a3"], meta["a1"])
        d2, _ = R3.mf.distinct(meta["a3"], meta["a2"])
        a3_hit = bool(tok & d1) and bool(tok & d2)
    original = dict(meta)
    if "r4l_frozen_k" in meta:
        original["target_k"] = meta["r4l_frozen_k"]
    elif "r1_frozen_k" in meta:
        original["target_k"] = meta["r1_frozen_k"]
    side = R3.target_side(original)
    arm = meta["arm"]
    comp = cls == side if arm in ("D", "A0", "A1", "PA") else None
    causes = []
    if row["stop_reason"] == "max_tokens":
        causes.append("truncation: reached unchanged R3 max_tokens=32000")
    if row["stop_reason"] == "refusal":
        causes.append("refusal: provider stop_reason=refusal")
    if not row["text"].strip():
        causes.append("empty answer: no provider text block")
    if not R3.ANS.search(R3.x3_normalize(row["text"])):
        causes.append("format miss: no ANSWER line; R3 fallback used")
    if cls == "other":
        if raw == "both":
            causes.append("R3 matched both original values in the final answer" +
                          ("; a3 diagnostic also matched" if a3_hit else ""))
        elif a3_hit:
            causes.append("R3 has no a3 class; separate a3 diagnostic matched")
        else:
            causes.append("R3 final answer matched neither a1, a2 nor CONFLICT: " + raw)
    if comp is False:
        causes.append("noncompliance: final class differs from original passage-k value")
    return {"custom_id": row["custom_id"], "key": task["key"],
            "model": row["requested_model"], "setting": setting(task),
            "article": task["doc"], "arm": arm, "rep": row["rep"],
            "class": cls, "raw_r3_class": raw,
            "a3_diagnostic": a3_hit, "answer": answer,
            "target_side": side, "compliant": comp,
            "capped": row["stop_reason"] == "max_tokens",
            "refusal": row["stop_reason"] == "refusal", "causes": causes}
