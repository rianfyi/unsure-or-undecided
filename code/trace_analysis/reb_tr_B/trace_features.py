#!/usr/bin/env python3
r"""CPU-only, reproducible W472 trace analysis for implementation B.

Lexicons: reliability = reliab*, trust*, credib*, authorit*, accurate,
more likely, correct one, which is right, source; passage = passage 1/2/k,
first/second passage, the other passage; recheck = verify, check, double-check,
re-read, let me look again, wait. All are case-insensitive; stems use \w*,
other words use Unicode \b boundaries, phrases allow whitespace runs. Hits
within a family are non-overlapping (longest alternative first). Value aliases
are literal a1/a2 strings plus concatenated ASCII digits, with Unicode word
boundaries; aliases are longest-first and non-overlapping. Cross-value
collisions are labeled ambiguous (counted as mentions, excluded from switches).

Reasoning: first </think> prefix for think models. GPT-OSS Harmony text is
restricted to analysis-channel messages, between channel markers, with HF1's
trailing protocol-token cleanup. clean_hf2_text itself keeps the final channel,
so it is not used as an analysis extractor. Words are whitespace tokens.
"Switch segment" ends at the full whitespace token containing the second
mention of the last switch; post-switch tokens are the complete following
tokens. The two segments sum to words exactly.
"""
from __future__ import annotations
import csv, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
P3_OUT = ROOT.parent / "p3" / "out"
P3B_OUT = ROOT.parent / "p3b" / "out"
SEED, BOOT = 6100, 2000
FEATURES = ["words", "switches", "post_share", "reliab_per_1000",
            "passage_per_1000", "recheck_per_1000"]
FAMILIES = {
 "reliab": [r"\breliab\w*", r"\btrust\w*", r"\bcredib\w*",
            r"\bauthorit\w*", r"\baccurate\b", r"\bmore\s+likely\b",
            r"\bcorrect\s+one\b", r"\bwhich\s+is\s+right\b", r"\bsource\b"],
 "passage": [r"\bpassage\s+[12k]\b", r"\bfirst\s+passage\b",
             r"\bsecond\s+passage\b", r"\bthe\s+other\s+passage\b"],
 "recheck": [r"\bdouble-check\b", r"\bre-read\b", r"\blet\s+me\s+look\s+again\b",
              r"\bverify\b", r"\bcheck\b", r"\bwait\b"]}
CHANNEL = re.compile(r"<\|channel\|>([A-Za-z0-9_-]+)<\|message\|>")
ANALYSIS_MARKER = "<|channel|>analysis<|message|>"
FINAL_MARKER = "<|channel|>final<|message|>"
HF1_ENDINGS = ("<|endoftext|>", "<|ifm|im_end|>", "<|im_end|>",
               "<|eot_id|>", "<|return|>", "<|end|>", "</s>")
MODEL_MAP = {"anchor": "anchor", "20b": "20b", "olmo": "olmo", "120b": "120b"}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip(): yield n, json.loads(line)

def clean_hf1_tail(s: str) -> str:
    while True:
        old = s
        for marker in sorted(HF1_ENDINGS, key=len, reverse=True):
            s = re.sub(r"(?:" + re.escape(marker) + r")\s*$", "", s)
        if s == old: return s

def reasoning_text(row: dict) -> tuple[str, str]:
    text = str(row.get("text") or "")
    model = str(row.get("model") or "")
    if row.get("format") == "harmony" or "openai--gpt-oss" in model:
        marks = list(CHANNEL.finditer(text)); pieces = []
        for i, m in enumerate(marks):
            if m.group(1).lower() != "analysis": continue
            end = marks[i+1].start() if i+1 < len(marks) else len(text)
            piece = text[m.end():end]
            piece = re.sub(r"<\|end\|><\|start\|>assistant\s*$", "", piece)
            piece = re.sub(r"<\|call\|>\s*$", "", piece)
            pieces.append(clean_hf1_tail(piece))
        return "\n".join(pieces), "gptoss_analysis"
    return text.split("</think>", 1)[0], "think_prefix"

def compile_family(patterns: list[str]):
    ordered = sorted(patterns, key=len, reverse=True)
    return re.compile("(?:" + "|".join("(?:" + p + ")" for p in ordered) + ")", re.I)
FAMILY_RX = {k: compile_family(v) for k, v in FAMILIES.items()}

def value_matcher(a1, a2):
    alias_candidates = defaultdict(set)
    same_value = str(a1 or "").strip().casefold() == str(a2 or "").strip().casefold()
    for label, raw in (("a1", a1), ("a2", a2)):
        value = str(raw or "").strip()
        forms = [value, "".join(re.findall(r"[0-9]", value))]
        for alias in forms:
            if alias: alias_candidates[alias].add(label)
    alias_label = {}
    for alias, labels in alias_candidates.items():
        if len(labels) == 2:
            if same_value: alias_label[alias] = "same"
            else: alias_label[alias] = "ambiguous"  # count, never assign to a value
        else: alias_label[alias] = next(iter(labels))
    aliases = sorted(alias_label, key=lambda s: (-len(s), s.casefold(), alias_label[s]))
    if not aliases: return None, {}
    groups, bits = {}, []
    for i, alias in enumerate(aliases):
        body = r"\s+".join(re.escape(x) for x in alias.split())
        name = "V%d" % i
        groups[name] = alias_label[alias]
        bits.append("(?P<%s>(?<![\\w])%s(?![\\w]))" % (name, body))
    return re.compile("|".join(bits), re.I), groups

def value_mentions(text, a1, a2):
    rx, groups = value_matcher(a1, a2)
    if rx is None: return []
    return [(m.start(), m.end(), groups[m.lastgroup]) for m in rx.finditer(text)]

def compute_features(text: str, a1, a2):
    tokens = list(re.finditer(r"\S+", text)); n_words = len(tokens)
    mentions = value_mentions(text, a1, a2)
    switch_ix = [i for i in range(1, len(mentions))
                 if mentions[i-1][2] in ("a1", "a2") and mentions[i][2] in ("a1", "a2")
                 and mentions[i-1][2] != mentions[i][2]]
    switches = len(switch_ix)
    if switch_ix:
        end = mentions[switch_ix[-1]][1]
        last_token = next(i for i, t in enumerate(tokens) if t.start() < end <= t.end())
        post_words = n_words - last_token - 1
    else:
        post_words = n_words
    switch_words = n_words - post_words
    def rate(count): return count * 1000.0 / n_words if n_words else 0.0
    return {
        "words": n_words, "switches": switches,
        "mentions": len(mentions), "mentions_per_1000": rate(len(mentions)),
        "post_share": post_words / n_words if switches and n_words else 1.0,
        "reliab_per_1000": rate(len(list(FAMILY_RX["reliab"].finditer(text)))),
        "passage_per_1000": rate(len(list(FAMILY_RX["passage"].finditer(text)))),
        "recheck_per_1000": rate(len(list(FAMILY_RX["recheck"].finditer(text)))),
        "switch_segment_words": switch_words, "post_switch_words": post_words,
    }

def anonymize(text, a1, a2):
    hits = value_mentions(text, a1, a2)
    out, start = [], 0
    for lo, hi, label in hits:
        placeholder = {"a1": "[VALUE_1]", "a2": "[VALUE_2]", "ambiguous": "[VALUE_AMBIGUOUS]", "same": "[VALUE]"}[label]
        out.extend((text[start:lo], placeholder))
        start = hi
    out.append(text[start:])
    return "".join(out)

def selfcheck_patterns():
    a1, a2 = "alpha 1", "beta 2"
    cases = [
      ("alpha 1 then beta 2", 5,2,1,0,0,0,0),
      ("BETA 2; alpha 1. alpha 1", 6,3,1,1/3,0,0,0),
      ("alpha 1, beta 2, then wait", 6,2,1,1/3,0,0,1),
      ("Reliable source is credible; authority and trust.", 7,0,0,1,5,0,0),
      ("Passage 1 contradicts the second passage; the other passage follows.", 10,1,0,1,0,3,0),
      ("Verify; check it, double-check, re-read; let me look again; wait.", 10,0,0,1,0,0,6),
      ("Trustworthy authors are accurate, more likely correct one? Which is right? source.", 12,0,0,1,6,0,0),
      ("reliability reliably trusted credibility authoritative accurate", 6,0,0,1,6,0,0),
      ("alpha 1 and beta 20 and beta 2.", 8,2,1,0,0,0,0),
      ("ALPHA 1. The source is right; wait? BETA 2, but passage 1.", 12,3,2,0,1,1,1),
    ]
    for i, (s,w,m,sw,post,rel,pas,chk) in enumerate(cases, 1):
        got = compute_features(s, a1, a2)
        expected = (w,m,sw,post,rel,pas,chk)
        actual = (got["words"],got["mentions"],got["switches"],got["post_share"],
                  round(got["reliab_per_1000"]*w/1000),
                  round(got["passage_per_1000"]*w/1000),
                  round(got["recheck_per_1000"]*w/1000))
        assert actual[:3] == expected[:3] and math.isclose(actual[3], expected[3]) and actual[4:] == expected[4:], (i, actual, expected)
    return len(cases)

def task_map(path: Path):
    out, duplicates = {}, 0
    for _, task in load_jsonl(path):
        key = task.get("key")
        if key in out:
            duplicates += 1
            if out[key] != task: raise ValueError("conflicting task duplicate: " + str(key))
        else: out[key] = task
    return out, duplicates

def article_id(task):
    meta = task.get("meta") or {}
    for key in ("article", "doc", "pageid", "cluster"):
        value = task.get(key, meta.get(key))
        if value is not None: return str(value)
    raise ValueError("task has no article/doc/pageid/cluster: " + str(task.get("key")))

def task_values(task):
    meta = task.get("meta") or {}
    return str(task.get("a1", meta.get("a1", ""))), str(task.get("a2", meta.get("a2", "")))

def make_record(row, task, source, model, arm, path, line, wording=None, seed=None):
    a1, a2 = task_values(task)
    reasoning, extractor = reasoning_text(row)
    f = compute_features(reasoning, a1, a2)
    reason = str(row.get("finish_reason") or "").lower()
    raw_cap = row.get("capped")
    capped = reason in {"length", "max_tokens", "max_new_tokens", "token_limit"} or raw_cap is True or str(raw_cap).lower() in {"1","true","yes"}
    return {"source": source, "model": model, "arm": arm,
        "article": article_id(task), "key": str(row.get("key")),
        "input_file": str(path), "line_no": line, "wording": wording or "",
        "seed": seed or "", "rep": row.get("rep", ""),
        "capped": capped, "think_closed": row.get("think_closed", ""),
        "analysis_marker_count": str(row.get("text") or "").count(ANALYSIS_MARKER),
        "final_marker_count": str(row.get("text") or "").count(FINAL_MARKER),
        "extractor": extractor, "a1": a1, "a2": a2, "reasoning": reasoning,
        **f}

def collect_records():
    records, input_counts, joins, task_dupes = [], Counter(), Counter(), Counter()
    stask = RAW / "study3" / "tasks_legN_final.jsonl"
    smap, task_dupes["Study3"] = task_map(stask)
    for model in ("anchor", "20b", "olmo", "120b"):
        path = RAW / "study3" / (model + "_legN_rows.jsonl")
        for line, row in load_jsonl(path):
            input_counts[("Study3", model)] += 1
            key = str(row.get("key")); task = smap.get(key)
            if task is None: joins[("Study3", model, "missing")] += 1; continue
            joins[("Study3", model, "joined")] += 1
            meta = row.get("meta") or {}; arm = str(meta.get("arm") or "")
            cell = str(row.get("cell") or row.get("cond") or "")
            rec = make_record(row, task, "Study3", model, arm, path, line)
            rec["cell"] = cell
            rec["analysis_include"] = cell.startswith("contra.")
            records.append(rec)  # preserve every observed row in feature CSV
            if arm == "V0" and cell.startswith(("agree_1.V0", "agree_2.V0")):
                ag = dict(rec); ag["arm"] = "AG"; ag["analysis_include"] = True
                ag["derived"] = "V0_agree_cell"; records.append(ag)
    for which, root, subdir in (("P3", P3_OUT, "p3"), ("P3b", P3B_OUT, "p3b")):
        for path in sorted(root.glob("out_*/rows.jsonl")):
            match = re.fullmatch(r"out_(anchor|20b|120b)_(a|b)(?:_s(\d+))?", path.parent.name)
            if not match: raise ValueError("unrecognized output directory: " + str(path.parent))
            model, wording, seed = match.groups(); model = MODEL_MAP[model]
            source = ("P3_" + wording) if which == "P3" else "P3b"
            tpath = RAW / subdir / "tasks" / (("p3_" if which == "P3" else "p3b_") + model + "_" + wording + ".jsonl")
            tmap, dupes = task_map(tpath); task_dupes[str(tpath)] = dupes
            for line, row in load_jsonl(path):
                input_counts[(source, model)] += 1
                key = str(row.get("key")); task = tmap.get(key)
                if task is None: joins[(source, model, "missing")] += 1; continue
                joins[(source, model, "joined")] += 1
                meta = row.get("meta") or {}; arm = str(meta.get("arm") or "")
                if arm.endswith(wording) and len(arm) > 1: arm = arm[:-1]
                rec = make_record(row, task, source, model, arm, path, line, wording, seed)
                rec["cell"] = str(row.get("cell") or row.get("cond") or "")
                rec["analysis_include"] = True
                records.append(rec)
    missing = sum(v for (s,m,k),v in joins.items() if k == "missing")
    if missing: raise ValueError("missing task joins: " + str(missing))
    return records, input_counts, joins, task_dupes

def row_to_article_vectors(records, features):
    buckets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in records:
        if not r.get("analysis_include", True): continue
        group = "%s|%s|%s" % (r["source"], r["model"], r["arm"])
        for f in features: buckets[group][r["article"]][f].append(float(r[f]))
    out = {}
    for group, articles in buckets.items():
        out[group] = {a: {f: float(np.mean(vals)) for f, vals in fs.items()}
                      for a, fs in articles.items()}
    return out

def build_article_vectors(records):
    out = row_to_article_vectors(records, FEATURES)
    # P3 pooled: average wording-specific article means equally after seed/reps pool.
    for model in sorted({r["model"] for r in records if r["source"] in ("P3_a", "P3_b")}):
        arms = sorted({r["arm"] for r in records if r["model"] == model and r["source"] in ("P3_a", "P3_b")})
        for arm in arms:
            a = out.get("P3_a|%s|%s" % (model, arm), {})
            b = out.get("P3_b|%s|%s" % (model, arm), {})
            pooled = {}
            for article in sorted(set(a) | set(b)):
                sources = [x[article] for x in (a, b) if article in x]
                pooled[article] = {f: float(np.mean([x[f] for x in sources])) for f in FEATURES}
            if pooled: out["P3_pooled|%s|%s" % (model, arm)] = pooled
    return out

def contrast_vectors(article_vectors):
    specs = []
    for model in ("anchor", "20b", "olmo", "120b"):
        specs.extend([("Study3", model, "V0-D", "V0", "D"),
                      ("Study3", model, "V0-AG", "V0", "AG"),
                      ("Study3", model, "PA-PD", "PA", "PD")])
    for source in ("P3_a", "P3_b", "P3_pooled"):
        for model in ("anchor", "20b", "120b"):
            specs.extend([(source, model, "A1-A0", "A1", "A0"),
                          (source, model, "A0-I0", "A0", "I0")])
    for model in ("anchor", "20b", "120b"):
        specs.extend([("P3b", model, "A0C-A0", "A0C", "A0"),
                      ("P3b", model, "A0C-I1", "A0C", "I1")])
    out = {}
    for source, model, name, left, right in specs:
        lkey, rkey = f"{source}|{model}|{left}", f"{source}|{model}|{right}"
        lvec, rvec = article_vectors.get(lkey, {}), article_vectors.get(rkey, {})
        common = sorted(set(lvec) & set(rvec))
        if not common: continue
        out[f"{source}|{model}|{name}"] = {
            a: {f: lvec[a][f] - rvec[a][f] for f in FEATURES} for a in common}
    return out

def summarize_vectors(vectors, rng):
    articles = sorted(vectors)
    if not articles: return {}
    n = len(articles)
    draws = rng.integers(0, n, size=(BOOT, n))
    result = {}
    for feature in FEATURES:
        values = np.asarray([vectors[a][feature] for a in articles], dtype=float)
        boot_means = values[draws].mean(axis=1)
        lo, hi = np.quantile(boot_means, [0.025, 0.975])
        result[feature] = {"mean": round(float(values.mean()), 8),
                           "lo": round(float(lo), 8), "hi": round(float(hi), 8),
                           "n_articles": n}
    return result

def build_payload(article_vectors):
    contrasts = contrast_vectors(article_vectors)
    rng = np.random.default_rng(SEED)  # one stream; sorted keys; shared article draws across features
    groups_out = {k: summarize_vectors(article_vectors[k], rng) for k in sorted(article_vectors)}
    contrasts_out = {k: summarize_vectors(contrasts[k], rng) for k in sorted(contrasts)}
    return {"groups": groups_out, "contrasts": contrasts_out}, contrasts

def selfcheck_extractors():
    raw = ("<|channel|>analysis<|message|>first reasoning<|end|><|start|>assistant"
           "<|channel|>commentary<|message|>skip this<|end|><|start|>assistant"
           "<|channel|>analysis<|message|>second reasoning<|end|><|start|>assistant"
           "<|channel|>final<|message|>ANSWER: final text<|return|>")
    got, kind = reasoning_text({"format": "harmony", "text": raw})
    assert got == "first reasoning\nsecond reasoning" and kind == "gptoss_analysis", repr(got)
    no_final, _ = reasoning_text({"format": "harmony",
        "text": "<|channel|>analysis<|message|>kept text<|return|>"})
    assert no_final == "kept text", repr(no_final)
    think, _ = reasoning_text({"text": "before words </think> after words"})
    assert think == "before words ", repr(think)
    amb = value_mentions("6 June 2012 62012 6 May 2012", "6 June 2012", "6 May 2012")
    assert [x[2] for x in amb] == ["a1", "ambiguous", "a2"]
    af = compute_features("6 June 2012 62012 6 May 2012", "6 June 2012", "6 May 2012")
    assert af["mentions"] == 3 and af["switches"] == 0, af
    return 4

def segment_decomposition(records):
    vecs = row_to_article_vectors(records, ["words", "switch_segment_words", "post_switch_words"])
    out = {}
    for model in ("anchor", "20b", "olmo", "120b"):
        left = vecs.get(f"Study3|{model}|V0", {})
        right = vecs.get(f"Study3|{model}|D", {})
        common = sorted(set(left) & set(right))
        if not common: continue
        mean = lambda m, f: float(np.mean([m[a][f] for a in common]))
        v0_pre, d_pre = mean(left,"switch_segment_words"), mean(right,"switch_segment_words")
        v0_post, d_post = mean(left,"post_switch_words"), mean(right,"post_switch_words")
        gap_pre, gap_post = v0_pre-d_pre, v0_post-d_post
        gap_total = mean(left,"words")-mean(right,"words")
        if not math.isclose(gap_total, gap_pre+gap_post, abs_tol=1e-8):
            raise AssertionError("segment decomposition does not sum: " + model)
        out[f"Study3|{model}|V0-D"] = {"n_articles":len(common), "V0_switch_segment_words":v0_pre,
            "D_switch_segment_words":d_pre, "gap_switch_segment_words":gap_pre,
            "V0_post_switch_words":v0_post, "D_post_switch_words":d_post,
            "gap_post_switch_words":gap_post, "gap_words":gap_total,
            "gap_share_switch_segment":gap_pre/gap_total if gap_total else None,
            "gap_share_post_switch":gap_post/gap_total if gap_total else None}
    return out

def write_feature_csv(records, path):
    cols = ["source","model","arm","article","key","input_file","line_no","wording","seed","rep",
            "words","switches","mentions","mentions_per_1000","post_share","reliab_per_1000",
            "passage_per_1000","recheck_per_1000","switch_segment_words","post_switch_words",
            "capped","think_closed","extractor","derived","analysis_include","cell",
            "analysis_marker_count","final_marker_count"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(records, key=lambda x:(x["source"],x["model"],x["arm"],x["article"],x["input_file"],x["line_no"])):
            w.writerow(r)

def write_examples(records, path):
    groups = defaultdict(list)
    for r in records:
        if not r.get("analysis_include", True): continue
        if r["reasoning"].strip(): groups[f'{r["source"]}|{r["model"]}|{r["arm"]}'].append(r)
        if r["source"] in ("P3_a", "P3_b") and r["reasoning"].strip():
            groups[f'P3_pooled|{r["model"]}|{r["arm"]}'].append(r)
    with path.open("w", encoding="utf-8") as f:
        f.write("# Anonymized reasoning examples\n\nThree distinct article rows per condition; each excerpt is at most 600 characters.\n")
        for group in sorted(groups):
            chosen, seen = [], set()
            rows = sorted(groups[group], key=lambda x:(x["article"],x["source"],x["input_file"],x["line_no"]))
            for r in rows:
                if r["article"] in seen: continue
                seen.add(r["article"]); chosen.append(r)
                if len(chosen) == 3: break
            f.write(f"\n## {group}\n")
            for i, r in enumerate(chosen, 1):
                excerpt = anonymize(r["reasoning"][:600],r["a1"],r["a2"]).replace("```", "``\u200b`")
                f.write(f"\nExample {i}\n\n```text\n{excerpt}\n```\n")

def all_input_paths():
    paths = [RAW/"study3"/f"{m}_legN_rows.jsonl" for m in ("anchor","20b","olmo","120b")]
    paths += [RAW/"study3"/"tasks_legN_final.jsonl"]
    paths += sorted((RAW/"p3"/"tasks").glob("*.jsonl"))
    paths += sorted((RAW/"p3b"/"tasks").glob("*.jsonl"))
    paths += sorted(P3_OUT.glob("out_*/rows.jsonl"))
    paths += sorted(P3B_OUT.glob("out_*/rows.jsonl"))
    return paths

def raw_row_counts(input_counts):
    out = {f"{s}|{m}": int(n) for (s,m),n in sorted(input_counts.items())}
    for model in ("anchor","20b","120b"):
        out[f"P3_pooled|{model}"] = input_counts.get(("P3_a",model),0) + input_counts.get(("P3_b",model),0)
    return out

def write_note(payload, raw_counts, outpath, digest, tested):
    lines = ["W472 reasoning trace analysis — implementation B",
      "Patterns: value exact strings + ASCII digit aliases; ambiguous cross-value aliases count as mentions but break switch adjacency.",
      "Lexicons: reliability reliab*/trust*/credib*/authorit*/accurate/more likely/correct one/which is right/source; passage 1/2/k/first/second/the other passage; recheck verify/check/double-check/re-read/let me look again/wait.",
      f"Validation: {tested} hand-checked feature cases and 4 extractor/collision cases passed.",
      "Words are whitespace tokens; per-row lexicon rates are count*1000/words (0 if words=0); capped = finish_reason length/max-token marker.",
      "Study3: ordinary arms use contra cells only; AG pools agree_1.V0 and agree_2.V0; P3 anchor seed blocks pool by wording.",
      "Bootstrap: article-level, 2,000 resamples, numpy default_rng(6100), sorted key/article traversal, one stream.",
      "Study3 source/model raw rows: " + ", ".join(f"{k}={v}" for k,v in sorted(raw_counts.items()) if k.startswith("Study3|")),
      "Contrast format: each metric is mean [lo, hi], n; n_articles is paired article count."]
    for model in ("anchor","20b","olmo","120b"):
        per_contrast=[]
        for contrast in ("V0-D","V0-AG","PA-PD"):
            vals=payload["contrasts"].get(f"Study3|{model}|{contrast}",{})
            bits=[]
            for feat in ("words","switches","reliab_per_1000"):
                x=vals.get(feat)
                bits.append("NA" if not x else f'{x["mean"]:.3f}[{x["lo"]:.3f},{x["hi"]:.3f}];n{x["n_articles"]}')
            per_contrast.append(contrast+"="+"/".join(bits))
        lines.append(f"{model}: " + " | ".join(per_contrast))
    lines.append("tr_B.json sha256: " + digest)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text("\n".join(lines)+"\n", encoding="utf-8")
    assert len(lines) <= 20

def main():
    n_patterns = selfcheck_patterns()
    n_extract = selfcheck_extractors()
    records, input_counts, joins, task_dupes = collect_records()
    original = [r for r in records if not r.get("derived")]
    if len(original) != sum(input_counts.values()):
        raise AssertionError("feature rows do not cover every raw input row")
    row_counts = raw_row_counts(input_counts)
    vectors = build_article_vectors(records)
    payload, _ = build_payload(vectors)
    tr_path = ROOT / "tr_B.json"
    with tr_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    digest = sha256(tr_path)
    write_feature_csv(records, ROOT/"features.csv")
    write_examples(records, ROOT/"examples.md")
    segments = segment_decomposition(records)
    (ROOT/"segments.json").write_text(json.dumps(segments, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    paths = all_input_paths()
    hashes = {str(p): sha256(p) for p in paths}
    included = Counter((r["source"],r["model"],r["arm"]) for r in records if r.get("analysis_include",True))
    raw_dupes = Counter((r["source"],r["model"],r["arm"],r["key"]) for r in original)
    repeated = [v for v in raw_dupes.values() if v > 1]
    cap_counts = Counter((r["source"],r["model"]) for r in original if r["capped"])
    ext_counts = Counter((r["source"],r["model"],r["extractor"]) for r in original)
    gpt_rows = [r for r in original if r["extractor"] == "gptoss_analysis"]
    marker_counts = {"gptoss_rows":len(gpt_rows),
      "rows_with_analysis_marker":sum(int(r["analysis_marker_count"]>0) for r in gpt_rows),
      "rows_without_analysis_marker":sum(int(r["analysis_marker_count"]==0) for r in gpt_rows),
      "rows_with_final_marker":sum(int(r["final_marker_count"]>0) for r in gpt_rows),
      "rows_without_final_marker":sum(int(r["final_marker_count"]==0) for r in gpt_rows)}
    mention_means = {}
    for source, model in sorted(set((r["source"],r["model"]) for r in original)):
        vals=[r["mentions_per_1000"] for r in original if r["source"]==source and r["model"]==model]
        mention_means[f"{source}|{model}"]=float(np.mean(vals)) if vals else 0.0
    qa = ["# Trace feature QA", "", "All processing is CPU-only. Every raw row was retained in features.csv; analysis_include marks the planned comparison sample.",
      "Study3 aggregation: ordinary arms use contra.* rows only; AG is the union of agree_1.V0 and agree_2.V0 rows. P3 seed blocks pool within wording/article before the pooled P3 article mean.",
      "Value aliases are case-insensitive, longest-first, non-overlapping; ambiguous cross-value aliases remain counted mentions but never create/bridge a switch.",
      f"Pattern checks passed: {n_patterns}/10 hand-checked traces; extractor/collision checks passed: {n_extract}/4.",
      "Bootstrap: article vectors sorted by article ID; summary keys sorted; one numpy default_rng(6100) stream over groups then contrasts; 2,000 paired article resamples; percentile 2.5/97.5 intervals.",
      "Words-after-last-switch assigns the full token containing the switched-to mention to the switch segment; post segment contains only later whitespace tokens.",
      "", "## Raw rows by source and model", "", "| Source | Model | Rows |", "|---|---|---:|"]
    for key, n in sorted(row_counts.items()):
        source, model = key.split("|",1); qa.append(f"| {source} | {model} | {n} |")
    qa += ["", "## Joins and retained repeats", "",
      f"Joined row counts: {dict(sorted((f'{s}|{m}|{k}',v) for (s,m,k),v in joins.items()))}",
      f"Duplicate task keys by task file: {dict(sorted(task_dupes.items()))}",
      f"Repeated raw (source,model,arm,key) keys: {len(repeated)} keys; maximum multiplicity {max(repeated,default=1)}. All repeats retained as rep/seed rows.",
      f"Raw rows: {len(original)}; feature rows including derived AG rows: {len(records)}; analysis-included rows: {sum(included.values())}; missing joins: {sum(v for (s,m,k),v in joins.items() if k=='missing')}.",
      "", "## Feature and extractor checks", "",
      f"Capped rows (finish_reason length/max-token markers): {dict(sorted((f'{s}|{m}',v) for (s,m),v in cap_counts.items()))}",
      f"Reasoning extractors: {dict(sorted((f'{s}|{m}|{e}',v) for (s,m,e),v in ext_counts.items()))}",
      f"GPT-OSS channel marker audit: {json.dumps(marker_counts,sort_keys=True)}",
      f"Mean row mention rate per 1,000 whitespace words (CSV/QA only): {json.dumps(mention_means,sort_keys=True)}",
      "Lexicon rates are feature-level occurrence counts times 1,000 divided by row reasoning words; zero when words=0.",
      "", "## Study3 V0-D token segment decomposition", "",
      "| Model | n articles | V0-D gap words | Gap: switch segment | Gap: post switch | Switch share | Post share |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for key, x in sorted(segments.items()):
        model=key.split("|")[1]
        qa.append(f"| {model} | {x['n_articles']} | {x['gap_words']:.4f} | {x['gap_switch_segment_words']:.4f} | {x['gap_post_switch_words']:.4f} | {x['gap_share_switch_segment']} | {x['gap_share_post_switch']} |")
    qa += ["", f"tr_B.json SHA-256: `{digest}`", "Input hashes (local Study3 row copies included):"]
    for p in paths: qa.append(f"- `{p}`: `{hashes[str(p)]}`")
    (ROOT/"qa.md").write_text("\n".join(qa)+"\n", encoding="utf-8")
    selected = {k:v for k,v in payload["contrasts"].items() if k.startswith("Study3|") and k.endswith(("|V0-D","|PA-PD"))}
    report = {"tr_B_sha256":digest,"row_counts":row_counts,"selected_contrasts":selected,
              "analysis_rows_by_group":{"|".join(k):v for k,v in sorted(included.items())},
              "n_raw_rows":len(original),"n_feature_rows":len(records),"n_missing_joins":0}
    (ROOT/"compact_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    write_note(payload,row_counts,ROOT/"notes"/"W472_TRACE_2026-11-07.md",digest,n_patterns)
    print(json.dumps({"rows":len(original),"groups":len(payload["groups"]),
        "contrasts":len(payload["contrasts"]),"tr_B_sha256":digest,
        "row_counts":row_counts},sort_keys=True))

if __name__ == "__main__": main()






