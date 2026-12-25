#!/usr/bin/env python3
"""Build the frozen Wikipedia cohort for R4W, with no model calls.

The 23-item source is the original W205 task file, not its later
confirmation subset.  S3D excludes only items for which replacing a2
would make a third answer implausible under the R1D amendment's rule.
"""

import csv
import difflib
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "analysis/arbn2_frozen"),
                str(ROOT / "analysis/arbn3"),
                str(ROOT / "analysis/reb_r1")]
import arbn_match_frozen as matcher
import build_tasks as frozen
from build_r1 import R1_ARMS, ST_ASSIST, ST_PRE, parse_user, sent_for, system_for
from build_r1d import s3d_text, system_s3d

SOURCE = ROOT / "analysis/arbn3/wikicontra_main_two.jsonl"
SOURCE_SHA = "d91eccc9c835ef40843b48e19931da838c7cd5a06423094c756b416e9b965594"
RAW = ROOT / "analysis/arbn3/wikicontra_raw.csv"
FINAL_CONFIRM = ROOT / "analysis/arbn3/tasks_confirm_final/tasks_c23_final.jsonl"
R1_ST = ROOT / "analysis/reb_r1/tasks/r1_anchor_ST.jsonl"
R1D = ROOT / "analysis/reb_r1/tasks/r1_anchor_S3D.jsonl"
OUT = HERE / "tasks.jsonl"
REPS = 8
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")

# Reviewed against the frozen normalizer and every locally retained excerpt.
# These are values for a *new third passage*, not corrections of the source.
A3 = {
    "Q051": ("Martin Seadlund", "Different plausible father's first name; First Last form."),
    "Q054": ("1917", "Mirror 1918 + (1918 - 1919); four-digit publication year."),
    "Q064": ("16 April 1967", "Day and month differ; Day Month Year birth-date form."),
    "Q070": ("3 meters (9 ft 10 in)", "Plausible 3 m range with consistent imperial conversion and a2's dual-unit form."),
    "Q074": ("radio presenter", "Plausible media occupation; lower-case job-title form."),
    "Q078": ("Four", "Plausible monk count; spelled-out, capitalized answer form."),
    "Q080": ("90,000", "Positive count below the 150,000 total; comma-grouped form."),
    "Q088": ("1990", "Mirror 1989 + (1989 - 1988); four-digit founding year."),
    "Q102": ("1209", "Mirror 1211 + (1211 - 1213); plausible birth year before 1255 death."),
    "Q110": ("1854", "VALID against internal arithmetic: no unedited numerical constraint rules out 1854. External-history caveat: the named Battle of Monterrey actually occurred in 1846, so the synthetic third passage is historically anachronistic; Sol retained it in this draft for Owner review."),
    "Q126": ("Isfahan", "Another plausible Iranian abode/province; single-place-name form."),
    "Q127": ("Diane di Prima", "Another plausible Beat-era person; full-name form."),
    "Q155": ("105", "Mirror 87 + (87 - 69); plausible outbreak count."),
    "Q187": ("1929", "Adjacent plausible jail year; replacing 1928 keeps the passage internally coherent."),
    "Q194": ("20%", "Plausible approximate share; percentage form matches a2."),
    "Q196": ("Keenan Stadium", "Existing Jamshedpur stadium; venue-name form."),
    "Q199": ("1963", "Mirror 1967 + (1967 - 1971); plausible book year."),
    "Q206": ("violet purple", "Plausible flower colour; lower-case two-word colour form."),
    "Q236": ("44", "Mirror 47 + (47 - 50); plausible prisoner count."),
    "Q248": ("647,277", "Mirror 650,000 + (650,000 - 652,723); comma-grouped count."),
    "Q252": ("90 km", "Plausible approximate distance; number plus km as in a2."),
}
EXCLUDED = {
    "Q139": "Question explicitly offers only Knockavilla–Donaskeigh Kickhams or Cashel King Cormacs; a third club cannot answer it.",
    "Q153": "Question explicitly offers only Tipperary or Galway; a third team cannot answer it.",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def spans_and_p3(src, ref, a1, a2, a3, doc):
    """Use the exact Study-3 span replacement; Q078 has frozen title case."""
    if doc == "Q078":
        assert (a1, a2) == ("Three", "Two")
        assert src.count("two") == 1 and src.replace("two", "three") == ref
        return src.replace("two", "four"), 1, "lower-case source span"
    assert src.count(a2) >= 1, doc
    assert src.replace(a2, a1) == ref, doc
    p3 = src.replace(a2, a3)
    assert a2 not in p3 and p3.count(a3) == src.count(a2), doc
    return p3, src.count(a2), "exact frozen a2 span"


def make_task(doc, setting, arm, c, g, p3):
    is_ag = arm == "AG"
    src = g if is_ag else c
    m = dict(src["meta"])
    k = c["meta"]["target_k"]
    m.update({"arm": arm, "edit": "agree_1" if is_ag else "contra",
              "r4w_setting": setting, "r4w_frozen_k": k})
    if setting == "S3D":
        m["a3"] = A3[doc][0]
        m["s3d_source"] = 1 if c["meta"]["value_p1"].casefold() == c["meta"]["a2"].casefold() else 2
    cell = "agree_1.AG" if is_ag else "contra." + arm
    c1, c2, q = parse_user(c["user"])
    g1, g2, qg = parse_user(g["user"])
    assert q == qg, doc
    p1, p2 = (g1, g2) if is_ag else (c1, c2)
    system = system_s3d(arm, k) if setting == "S3D" else system_for(arm, k, "ST")
    if setting == "S3D":
        third = g2 if is_ag else p3
        user = "Passage 1.\n%s\n\nPassage 2.\n%s\n\nPassage 3.\n%s\n\nQuestion:%s" % (p1, p2, third, q)
        extra = {}
    else:
        user = "Passage 1.\n%s\n\nPassage 2.\n%s\n%s" % (p1, p2, ST_PRE)
        extra = {"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ST_ASSIST},
            {"role": "user", "content": "Question:" + q},
        ]}
    return {"key": "r4w_%s_%s_%s" % (setting, doc, arm),
            "cell": cell, "cond": cell, "doc": doc, "system": system,
            "user": user, "thinking": "on", "gold": src["gold"],
            "gold_alt": src["gold_alt"], "meta": m, **extra}


def comparison(rows):
    """Three actual paired-task diffs per setting, with a matching frozen k."""
    refs = {"ST": load_jsonl(R1_ST), "S3D": load_jsonl(R1D)}
    lines = ["# R4W to R1/R1D task diffs", "",
             "Rows pair the same arm and target_k. System equality is checked byte for byte.",
             "Item fields are expected to differ because the article sets are disjoint.", ""]
    for setting in ("S3D", "ST"):
        for arm, doc in zip(("AG", "D", "ET"), sorted(A3)[:3]):
            new = next(r for r in rows if r["doc"] == doc and r["meta"]["arm"] == arm and r["meta"]["r4w_setting"] == setting)
            old = next(r for r in refs[setting] if r["meta"]["arm"] == arm and r["meta"]["target_k"] == new["meta"]["target_k"])
            assert new["system"].encode() == old["system"].encode()
            assert set(new) == set(old)
            assert (new["cell"], new["cond"], new["thinking"]) == (old["cell"], old["cond"], old["thinking"])
            if setting == "ST":
                assert [m["role"] for m in new["messages"]] == [m["role"] for m in old["messages"]]
                assert new["messages"][2] == old["messages"][2]
            label = "%s %s: %s vs %s" % (setting, arm, new["key"], old["key"])
            lines += ["## " + label, "", "```diff"]
            # Include the actual prompts and turn structure.  Only metadata
            # is compacted, since prompt fidelity is what this diff audits.
            def prompt_row(r):
                d = {"key": r["key"], "doc": r["doc"], "cell": r["cell"],
                     "system": r["system"], "gold": r["gold"],
                     "gold_alt": r["gold_alt"], "user": r["user"],
                     "target_k": r["meta"]["target_k"],
                     "a1": r["meta"]["a1"], "a2": r["meta"]["a2"]}
                if "messages" in r:
                    d["messages"] = r["messages"]
                return json.dumps(d, indent=2, ensure_ascii=False, sort_keys=True).splitlines()
            lines += list(difflib.unified_diff(prompt_row(old), prompt_row(new), fromfile="R1 reference", tofile="R4W", lineterm=""))
            lines += ["```", "", "Expected differences: key, doc, answer values, question and passage text, and item metadata. The system, cell, roles and fixed assistant reply agree exactly.", ""]
    (HERE / "comparison_samples.md").write_text("\n".join(lines) + "\n")


def main():
    assert sha(SOURCE) == SOURCE_SHA, "frozen source changed"
    source = load_jsonl(SOURCE)
    by = {(r["doc"], r["cell"]): r for r in source}
    docs = sorted({r["doc"] for r in source})
    assert len(source) == 23 * 3 * 4 and len(docs) == 23
    assert set(docs) == set(A3) | set(EXCLUDED) and not (set(A3) & set(EXCLUDED))
    confirmed = load_jsonl(FINAL_CONFIRM)
    assert {r["doc"] for r in confirmed} == set(docs)
    raw = {"Q%03d" % int(r["question_ID"]): r for r in csv.DictReader(RAW.open())}
    table = ["article\tWikipediaArticleTitle\ta1\ta2\ta3\tvalidity\tspan_source\tspans"]
    rows = []
    for doc in docs:
        c = by[(doc, "contra.V0")]
        g = by[(doc, "agree_1.V0")]
        m = c["meta"]
        a1, a2 = m["a1"], m["a2"]
        assert m["target_k"] in (1, 2)
        assert g["meta"]["target_k"] == m["target_k"]
        assert g["meta"]["a1"] == a1 and g["meta"]["a2"] == a2
        assert g["meta"]["value_p1"].casefold() == g["meta"]["value_p2"].casefold() == a1.casefold()
        c1, c2, q = parse_user(c["user"])
        g1, g2, qg = parse_user(g["user"])
        assert q == qg and c["user"].startswith("Passage 1.\n")
        rr = raw[doc]
        title = rr["WikipediaArticleTitle"]
        if doc in EXCLUDED:
            table.append("\t".join((doc, title, a1, a2, "EXCLUDED", EXCLUDED[doc], "", "")))
            for arm in R1_ARMS:
                rows.append(make_task(doc, "ST", arm, c, g, None))
            continue
        a3, why = A3[doc]
        assert matcher.classify(a3, a1, a2) == "neither", doc
        # Check all three edited cells, the original unedited excerpts, the
        # retained merged article excerpt, title and question. No full article
        # text is stored locally; this limit is disclosed in provenance.
        excerpt = [r["user"] for r in source if r["doc"] == doc]
        excerpt += [rr[x] for x in ("context1", "context2", "merged_context", "question", "WikipediaArticleTitle")]
        assert all(a3.casefold() not in x.casefold() for x in excerpt), doc
        srcn = 1 if m["value_p1"].casefold() == a2.casefold() else 2
        assert (m["value_p1"].casefold() == a2.casefold()) ^ (m["value_p2"].casefold() == a2.casefold()), doc
        src, ref = ((c1, g1) if srcn == 1 else (c2, g2))
        p3, nsp, method = spans_and_p3(src, ref, a1, a2, a3, doc)
        assert p3 != src and p3 not in (c1, c2, g1, g2)
        assert a3.casefold() in p3.casefold()
        assert a2.casefold() not in p3.casefold(), doc
        validity = why + (" Exact P3: " + p3 if doc == "Q110" else "")
        table.append("\t".join((doc, title, a1, a2, a3, validity, "p%d: %s" % (srcn, method), str(nsp))))
        for arm in R1_ARMS:
            rows.append(make_task(doc, "S3D", arm, c, g, p3))
            rows.append(make_task(doc, "ST", arm, c, g, None))
    rows.sort(key=lambda r: r["key"])
    assert len(rows) == (21 + 23) * 7 == 308
    assert len({r["key"] for r in rows}) == len(rows)
    assert len({(r["key"], rep) for r in rows for rep in range(REPS)}) == 308 * REPS
    for r in rows:
        arm = r["meta"]["arm"]
        setting = r["meta"]["r4w_setting"]
        k = r["meta"]["target_k"]
        expected = system_s3d(arm, k) if setting == "S3D" else system_for(arm, k, "ST")
        assert r["system"].encode() == expected.encode()
        if setting == "S3D":
            assert not re.search(r"\b(two|both|either)\b", r["system"], re.I), r["key"]
            assert "the two passages" not in r["system"].casefold()
            assert r["user"].count("Passage 3.\n") == 1
        else:
            assert r["messages"][2]["content"] == ST_ASSIST
            assert r["messages"][3]["content"].startswith("Question:")
    OUT.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    (HERE / "a3_review.tsv").write_text("\n".join(table) + "\n")
    comparison(rows)
    # Local anchor tokenizer is only a proxy for Anthropic input tokens.
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / "analysis/arbn3/anchor_tokenizer.json"))
        token_proxy = "Qwen anchor tokenizer, not Anthropic billable tokens"
        count = lambda s: len(tok.encode(s, add_special_tokens=False))
    except ImportError:
        token_proxy = "whitespace count, not Anthropic billable tokens"
        count = lambda s: len(s.split())
    stats = {}
    proxy_stats = {}
    for setting in ("S3D", "ST"):
        picked = [r for r in rows if r["meta"]["r4w_setting"] == setting]
        n = [count(r["system"] + "\n" + ("\n".join(m["content"] for m in r["messages"][1:]) if setting == "ST" else r["user"])) for r in picked]
        stats[setting] = {"articles": len({r["doc"] for r in picked}), "tasks": len(picked),
                          "requests_per_model": len(picked) * REPS}
        proxy_stats[setting] = {"min": min(n), "median": statistics.median(n), "max": max(n)}
    audit = {"source": str(SOURCE.relative_to(ROOT)), "source_sha256": sha(SOURCE),
             "source_rows": len(source), "source_articles": len(docs),
             "source_agree_1_and_target_k": "present on all 23; no reconstruction",
             "source_raw_excerpt": str(RAW.relative_to(ROOT)), "source_raw_excerpt_sha256": sha(RAW),
             "full_article_absence_check": "Unavailable offline: source stores excerpts, not complete Wikipedia article snapshots; checked all frozen edited passages, raw contexts, merged excerpts, titles, and questions.",
             "excluded_from_S3D": EXCLUDED, "ST_includes_excluded_items": True,
             "high_priority_owner_review": {"Q110": A3["Q110"][1]},
             "settings": stats, "models": MODELS, "reps": REPS,
             "total_requests_all_models": len(rows) * REPS * len(MODELS),
             "duplicates_key_rep": 0, "S3D_bad_two_passages": 0,
             "non_authoritative_local_token_proxy": {"method": token_proxy, "settings": proxy_stats,
                 "caveat": "Not Anthropic count_tokens; exact model-specific counts belong in the parent review packet."},
             "sha256": {p.name: sha(p) for p in (OUT, HERE / "a3_review.tsv", HERE / "comparison_samples.md")}}
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
