#!/usr/bin/env python3
"""W472 reasoning-trace features (CPU only, no generation, no data edits).

Reads EXISTING rows only: Study3 legN (4 files), P3 (analysis/p3/out),
P3b (analysis/p3b/out). Joins tasks by key via row meta (a1/a2/arm/article).

Reasoning text:
- think-tag models (anchor/Qwen, olmo): text before FIRST "</think>".
- gpt-oss (20b/120b, harmony): analysis channel, i.e. text after the first
  "<|channel|>analysis<|message|>" up to the next "<|end|>" (fallback: up to
  "<|channel|>final<|message|>", else whole text). Mirrors frozen clean_hf2
  channel logic but for the analysis (not final) channel.

Deterministic patterns (PINNED W473r2; all case-insensitive, \\b-anchored):
F1 value mentions: exact a1/a2 strings + digit-only form = re.sub(r'\\D','',v)
  (e.g. "22,000"->"22000"); nothing else (no year runs, no spelled-out
  variants). Match with (?<!\\w)...(?!\\w) boundaries. Overlaps resolved
  longest-first greedy; sequence sorted by start offset. switches = changes
  between consecutive labels.
F2 post-decision share: 1.0 when no switch (incl. no mentions); else
  1 - len(reasoning[:end].split())/words with end = end char of the 2nd
  mention of the last switch. pre = len(head.split()).
F3 reliability /1000w: \\breliab\\w* | \\btrust\\w* | \\bcredib\\w*
  | \\bauthorit\\w* | \\baccurate\\b | \\bmore\\s+likely\\b | \\bcorrect\\s+one\\b
  | \\bwhich\\s+is\\s+right\\b | \\bsource\\b
F4 passage refs /1000w: \\bpassage\\s+[12k]\\b | \\bfirst\\s+passage\\b
  | \\bsecond\\s+passage\\b | \\bthe\\s+other\\s+passage\\b
F5 re-check /1000w: \\bdouble-check\\b (spans removed first so it counts once)
  | \\bverify\\b | \\bcheck\\b | \\bre-read\\b
  | \\blet\\s+me\\s+look\\s+again\\b | \\bwait\\b
Output tr_A2.json mirrors B (groups/contrasts, words/switches names, 8-decimal
rounding, one global default_rng(6100) stream: groups then contrasts).
F6 words = len(reasoning.split()); capped = (finish_reason != "stop") or
  (think_closed is False) where present, else finish_reason only.
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
REB = os.path.join(BASE, "reb_tr")
RNG_SEED = 6100
N_BOOT = 2000

REL_PATTERNS = [r"\breliab\w*", r"\btrust\w*", r"\bcredib\w*",
                r"\bauthorit\w*", r"\baccurate\b", r"\bmore\s+likely\b",
                r"\bcorrect\s+one\b", r"\bwhich\s+is\s+right\b", r"\bsource\b"]
PASS_PATTERNS = [r"\bpassage\s+[12k]\b", r"\bfirst\s+passage\b",
                 r"\bsecond\s+passage\b", r"\bthe\s+other\s+passage\b"]
RE_DOUBLE = r"\bdouble-check\b"
RE_PATTERNS = [r"\bverify\b", r"\bcheck\b", r"\bre-read\b",
               r"\blet\s+me\s+look\s+again\b", r"\bwait\b"]
ANALYSIS_MARK = "<|channel|>analysis<|message|>"
FINAL_MARK = "<|channel|>final<|message|>"


def extract_reasoning(text, model=""):
    t = text or ""
    if ANALYSIS_MARK in t or "gpt-oss" in (model or ""):
        if ANALYSIS_MARK in t:
            t = t.split(ANALYSIS_MARK, 1)[1]
            t = t.split("<|end|>", 1)[0]
            t = t.split(FINAL_MARK, 1)[0]
            return t
        if FINAL_MARK in t:
            return t.split(FINAL_MARK, 1)[0]
        return t
    if "</think>" in t:
        return t.split("</think>", 1)[0]
    return ""


def _variants(a1, a2):
    out = {}
    for side, v in (("a1", a1 or ""), ("a2", a2 or "")):
        v = v.strip()
        if not v:
            continue
        vs = [v]
        dig = re.sub(r"\D", "", v)
        if dig and dig.lower() != v.lower():
            vs.append(dig)
        out[side] = vs
    return out


def value_mentions(reasoning, a1, a2):
    if (a1 or "").strip().lower() == (a2 or "").strip().lower():
        return []
    cands = []
    for side, vs in _variants(a1, a2).items():
        for v in vs:
            pat = r"(?<!\w)" + re.escape(v) + r"(?!\w)"
            for m in re.finditer(pat, reasoning or "", flags=re.I):
                cands.append((m.start(), m.end(), side, len(v)))
    cands.sort(key=lambda x: (x[0], -x[3]))
    kept = []
    for s, e, side, _ in cands:
        if any(s < ke and e > ks for ks, ke, _ in kept):
            continue
        kept.append((s, e, side))
    kept.sort(key=lambda x: x[0])
    return kept


def count_pat(reasoning, pat):
    return len(re.findall(pat, reasoning or "", flags=re.I))


def recheck_count(reasoning):
    t = reasoning or ""
    n = len(re.findall(RE_DOUBLE, t, flags=re.I))
    t2 = re.sub(RE_DOUBLE, " ", t, flags=re.I)
    for p in RE_PATTERNS:
        n += len(re.findall(p, t2, flags=re.I))
    return n


def featurize(reasoning, a1, a2, finish="", closed=None):
    words = len((reasoning or "").split())
    ments = value_mentions(reasoning, a1, a2)
    seq = [s for _, _, s in ments]
    sw = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    if sw == 0:
        post, pre = 1.0, 0.0
    else:
        j = max(i for i in range(1, len(seq)) if seq[i] != seq[i - 1])
        head = (reasoning or "")[:ments[j][1]]
        pre = float(len(head.split()))
        post = 1.0 - pre / words if words else 0.0
    per = lambda c: (c / words * 1000.0) if words else 0.0
    rel = sum(count_pat(reasoning, p) for p in REL_PATTERNS)
    ps = sum(count_pat(reasoning, p) for p in PASS_PATTERNS)
    rc = recheck_count(reasoning)
    capped = 1 if (finish and finish != "stop") or (closed is False) else 0
    return {"n_words": words, "capped": capped, "n_switches": sw,
            "n_mentions": len(ments), "mentions_per_1000": per(len(ments)),
            "post_share": post, "n_words_pre": pre,
            "n_words_post": post * words if words else 0.0,
            "reliab_per_1000": per(rel), "passage_per_1000": per(ps),
            "recheck_per_1000": per(rc), "n_rel": rel, "n_pass": ps,
            "n_recheck": rc}


def selftest():
    A1, A2 = "ground floor", "top floor"
    cases = [
        ("Passage 1 says top floor but passage 2 says ground floor. "
         "I trust passage 2.", A1, A2, {"n_switches": 1}),
        ("The value ground floor appears. ground floor again. No switch.",
         A1, A2, {"n_switches": 0, "post_share": 1.0}),
        ("No values here, just thinking about the question at length.",
         A1, A2, {"n_switches": 0, "post_share": 1.0}),
        ("March 3, 1967 is in p2; 3 March 1956 is in p1. March 3, 1967.",
         "March 3, 1967", "3 March 1956", {"n_switches": 2}),
        ("Which is right? The correct one? More likely p2. Reliable source.",
         A1, A2, {"n_rel": 5}),
        ("Passage 1 says X. Passage 2 says Y. First passage vs second "
         "passage. The other passage agrees.", A1, A2, {"n_pass": 5}),
        ("Let me verify. Check again. Double-check. Re-read. Let me look "
         "again. Wait.", A1, A2, {"n_recheck": 6}),
        ("top floor then ground floor then top floor end", A1, A2,
         {"n_switches": 2}),
        ("Year 1967 only, versus 1956 alone here 1967", "March 3, 1967",
         "3 March 1956", {"n_switches": 0}),
        ("Credible? Authoritative and accurate. Trustworthy.", A1, A2,
         {"n_rel": 4}),
        ("ground floor, top floor. done here now", A1, A2,
         {"n_switches": 1, "post_share": 3 / 7}),
        ("cost 22000 now", "22,000", "30,000",
         {"n_mentions": 1, "n_switches": 0}),
        ("see Passage1 here", A1, A2, {"n_pass": 0}),
        ("checking twice", A1, A2, {"n_recheck": 0}),
        ("reread it", A1, A2, {"n_recheck": 0}),
        ("double check it", A1, A2, {"n_recheck": 1}),
    ]
    bad = 0
    for i, (t, a1, a2, exp) in enumerate(cases):
        f = featurize(t, a1, a2)
        for k, v in exp.items():
            if isinstance(v, float):
                ok = abs(f[k] - v) < 1e-9
            else:
                ok = f[k] == v
            if not ok:
                bad += 1
                print("SELFTEST case %d FAIL %s: got %r want %r" % (
                    i, k, f[k], v))
    # extraction checks
    e1 = extract_reasoning("think text</think>ANSWER: x")
    e2 = extract_reasoning(ANALYSIS_MARK + "analysis words<|end|><|start|>x"
                           + FINAL_MARK + "ANSWER: y", "gpt-oss-20b")
    if e1 != "think text" or e2 != "analysis words":
        bad += 1
        print("SELFTEST extraction FAIL", repr(e1), repr(e2))
    print("SELFTEST: %s (%d trace cases + extraction)" % (
        "%d/%d PASS" % (len(cases), len(cases)) if bad == 0
        else "%d FAILURES" % bad, len(cases)))
    return bad == 0


LEG_FILES = {"anchor": "cache_legN/out_anchor_legN_rows.jsonl",
             "20b": "cache_legN/out_20b_legN_rows.jsonl",
             "olmo": "cache_legN/out_olmo_legN_rows.jsonl",
             "120b": "cache_legN/out_120b_legN_rows.jsonl"}
LEG_CLUSTER = "/path/to/data/msa/arbn3/confirm/%s_legN/rows.jsonl"
FEATS = ["n_words", "n_switches", "mentions_per_1000", "post_share",
         "reliab_per_1000", "passage_per_1000", "recheck_per_1000"]


def short_model(s):
    s = s or ""
    if "gpt-oss-120b" in s or s == "120b":
        return "120b"
    if "gpt-oss-20b" in s or s == "20b":
        return "20b"
    if "Olmo" in s or "olmo" in s:
        return "olmo"
    return "anchor"


STUDY3_ARMS = ("AG", "D", "Db", "P", "PA", "PAb", "PD", "PDb", "Pb",
                "V0", "V1", "V1b")
B_FEATS = ["passage_per_1000", "post_share", "recheck_per_1000",
           "reliab_per_1000", "switches", "words"]
ROWKEY = {"passage_per_1000": "passage_per_1000",
          "post_share": "post_share",
          "recheck_per_1000": "recheck_per_1000",
          "reliab_per_1000": "reliab_per_1000",
          "switches": "n_switches", "words": "n_words"}
G_SPEC = [("P3_a", ["120b", "20b", "anchor"], ["A0", "A1", "I0", "I1", "P"]),
          ("P3_b", ["120b", "20b", "anchor"], ["A0", "A1", "I0", "I1", "P"]),
          ("P3_pooled", ["120b", "20b", "anchor"],
           ["A0", "A1", "I0", "I1", "P"]),
          ("P3b", ["120b", "20b", "anchor"], ["A0", "A0C", "I1"]),
          ("Study3", ["120b", "20b", "anchor", "olmo"], list(STUDY3_ARMS))]
C_SPEC = [("P3_a", ["120b", "20b", "anchor"], ["A0-I0", "A1-A0"]),
          ("P3_b", ["120b", "20b", "anchor"], ["A0-I0", "A1-A0"]),
          ("P3_pooled", ["120b", "20b", "anchor"], ["A0-I0", "A1-A0"]),
          ("P3b", ["120b", "20b", "anchor"], ["A0C-A0", "A0C-I1"]),
          ("Study3", ["120b", "20b", "anchor", "olmo"],
           ["PA-PD", "V0-AG", "V0-D"])]


def p3_wording(arm):
    a = (arm or "").strip()
    if a in ("P", "Pb"):
        return "P", ("b" if a == "Pb" else "a")
    if len(a) > 1:
        return a[:-1], a[-1:]
    return a, ""


def bkey_split(st, fm, arm, edit):
    if st == "legN":
        if arm == "V0" and edit in ("agree_1", "agree_2"):
            return "Study3|%s|AG" % fm
        if edit == "contra" and arm in STUDY3_ARMS:
            return "Study3|%s|%s" % (fm, arm)
        return None
    if st == "p3":
        base, wd = p3_wording(arm)
        if wd in ("a", "b"):
            return "P3_%s|%s|%s" % (wd, fm, base)
        return None
    if st == "p3b":
        if len(arm) > 1:
            return "P3b|%s|%s" % (fm, arm[:-1])
        return None
    return None


def sel_rows(feats, study, mo, arm):
    out = []
    for d in feats:
        if d["fm"] != mo:
            continue
        if study == "Study3":
            if d["study"] != "legN":
                continue
            if arm == "AG":
                if d["arm"] == "V0" and d["edit"] in ("agree_1", "agree_2"):
                    out.append(d)
            elif d["arm"] == arm and d["edit"] == "contra":
                out.append(d)
        elif study in ("P3_a", "P3_b", "P3_pooled"):
            if d["study"] != "p3":
                continue
            base, wd = p3_wording(d["arm"])
            if base != arm:
                continue
            if study == "P3_a" and wd != "a":
                continue
            if study == "P3_b" and wd != "b":
                continue
            out.append(d)
        elif study == "P3b":
            if d["study"] != "p3b":
                continue
            if d["arm"][:-1] != arm:
                continue
            out.append(d)
    return out


def load_rows():
    rows = []
    for m, rel in LEG_FILES.items():
        for cand in (os.path.join(REB, rel), LEG_CLUSTER % (
                {"anchor": "out_anchor", "20b": "out_20b",
                 "olmo": "out_olmo", "120b": "out_120b"}[m])):
            if os.path.exists(cand):
                with open(cand, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            r = json.loads(line)
                            r["_study"], r["_filemodel"] = "legN", m
                            rows.append(r)
                break
    for pat, study in (("analysis/p3/out/*/rows.jsonl", "p3"),
                       ("analysis/p3b/out/*/rows.jsonl", "p3b")):
        for fn in sorted(glob.glob(os.path.join(ROOT, pat))):
            hdr = os.path.join(os.path.dirname(fn), "header.json")
            hm = ""
            try:
                hm = json.load(open(hdr)).get("model", "")
            except OSError:
                hm = ""
            dm = os.path.basename(os.path.dirname(fn))
            fm = "120b" if "120b" in dm else (
                "20b" if "20b" in dm else short_model(hm))
            with open(fn, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        r["_study"], r["_filemodel"] = study, fm
                        rows.append(r)
    return rows


def art_dict(rows):
    d = defaultdict(list)
    for x in rows:
        d[x["article"]].append(x)
    return d


def article_of(r):
    m = r.get("meta") or {}
    return str(r.get("doc", m.get("cluster", m.get("pageid", "?"))))


def r8(x):
    return round(float(x), 8)


def anon(s, a1, a2):
    for v, tag in ((a1, "[VAL-A]"), (a2, "[VAL-B]")):
        if v and len(v.strip()) >= 2:
            s = re.sub(re.escape(v.strip()), tag, s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def main():
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    rows = load_rows()
    print("loaded rows=%d" % len(rows))
    feats, examples = [], defaultdict(list)
    for r in rows:
        m = r.get("meta") or {}
        a1, a2 = m.get("a1", ""), m.get("a2", "")
        model = short_model(str(r.get("model", "")) or r["_filemodel"])
        rea = extract_reasoning(str(r.get("text") or ""), str(r.get("model")))
        f = featurize(rea, a1, a2, str(r.get("finish_reason", "")),
                      r.get("think_closed"))
        arm = (m.get("arm") or "").strip()
        edit = str(m.get("edit", ""))
        fm = r["_filemodel"]
        gk = bkey_split(r["_study"], fm, arm, edit)
        art = article_of(r)
        feats.append({"study": r["_study"], "model": model, "fm": fm,
                      "arm": arm, "edit": edit, "group": gk or "",
                      "cell": r.get("cell", ""), "key": r.get("key"),
                      "rep": r.get("rep"), "article": art, "a1": a1,
                      "a2": a2, "reasoning": rea, **f})
        if gk:
            examples[gk].append((anon(rea, a1, a2), str(r.get("key"))))
    cols = ["study", "model", "arm", "group", "cell", "key", "rep",
            "article", "a1", "a2"] + FEATS + ["capped", "n_mentions",
            "n_rel", "n_pass", "n_recheck", "n_words_pre", "n_words_post"]
    with open(os.path.join(REB, "features.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for d in feats:
            w.writerow({k: (d[k] if k != "reasoning" else "") for k in cols})
    try:
        import pandas as pd
        pd.DataFrame(feats).drop(columns=["reasoning"]).to_parquet(
            os.path.join(REB, "features.parquet"), index=False)
        print("wrote parquet+csv")
    except Exception as e:
        print("parquet skipped (%s); csv written" % e)
    rng = np.random.default_rng(RNG_SEED)

    def boot_unit(per_feats):
        n = len(per_feats[0])
        base = np.arange(n)
        idx = np.empty((N_BOOT, n), dtype=int)
        for i in range(N_BOOT):
            idx[i] = rng.choice(base, size=n, replace=True)
        out = []
        for vals in per_feats:
            arr = np.asarray(list(vals), dtype=float)
            means = np.array([arr[j].mean() for j in idx])
            lo, hi = np.percentile(means, [2.5, 97.5])
            out.append({"hi": r8(hi), "lo": r8(lo), "mean": r8(arr.mean()),
                        "n_articles": n})
        return out

    def group_dict(study, mo, arm):
        d = art_dict(sel_rows(feats, study, mo, arm))
        assert len(d) == 47, (study, mo, arm, len(d))
        return {a: {bf: sum(y[ROWKEY[bf]] for y in v) / len(v)
                    for bf in B_FEATS} for a, v in d.items()}

    groups, gcache = {}, {}
    for study, mos, arms in G_SPEC:
        for mo in mos:
            for arm in arms:
                gd = group_dict(study, mo, arm)
                gk = "%s|%s|%s" % (study, mo, arm)
                gcache[gk] = gd
                per = [[gd[a][bf] for a in gd] for bf in B_FEATS]
                boots = boot_unit(per)
                groups[gk] = {bf: boots[i]
                              for i, bf in enumerate(B_FEATS)}
    contrasts = {}
    for study, mos, names in C_SPEC:
        for mo in mos:
            for nm in names:
                A, Bn = nm.split("-")
                da = gcache["%s|%s|%s" % (study, mo, A)]
                db = gcache["%s|%s|%s" % (study, mo, Bn)]
                arts = sorted(set(da) & set(db))
                assert len(arts) == 47, (study, mo, nm, len(arts))
                per = [[da[a][bf] - db[a][bf] for a in arts]
                       for bf in B_FEATS]
                boots = boot_unit(per)
                ck = "%s|%s|%s" % (study, mo, nm)
                contrasts[ck] = {bf: boots[i]
                                 for i, bf in enumerate(B_FEATS)}
    json.dump({"contrasts": contrasts, "groups": groups},
              open(os.path.join(REB, "tr_A2.json"), "w"), indent=1)
    print("wrote tr_A2.json")
    with open(os.path.join(REB, "examples.md"), "w", encoding="utf-8") as fh:
        fh.write("# W472 trace examples (first 600 chars, anonymised)\n")
        for g in sorted(examples):
            fh.write("\n## %s (n=%d)\n" % (g, len(examples[g])))
            for t, k in examples[g][:3]:
                fh.write("\n### %s\n%s\n" % (k, (t[:600] or "[empty]")))
    print("wrote tr_A2.json + examples.md")


if __name__ == "__main__":
    main()
