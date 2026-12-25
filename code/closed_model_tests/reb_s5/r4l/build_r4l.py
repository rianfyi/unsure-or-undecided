#!/usr/bin/env python3
"""Build deterministic R4L (Ao4K) task templates from the frozen R1 cells.

This is a CPU-only task builder. It performs no model calls. Each article gets
one ordered list of eligible donor passages, then N=10/20/40 contexts use
nested prefixes of that list. The order of RNG operations is fixed here:
shuffle donor articles, choose a seeded preferred passage (falling back to the
other passage only when the preferred one contains a target entity), then
sample the two original-passage positions for N=10, 20, and 40 in that order.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis" / "reb_r1"))
import build_r1 as R1  # noqa: E402

F = R1.F
LEG = R1.LEG
ARMS = ("AG", "V0", "D")
NS = (10, 20, 40)
REPS = 8
OUT = ROOT / "analysis" / "reb_s5" / "r4l"
R1_S5 = ROOT / "analysis" / "reb_r1" / "tasks" / "r1_anchor_S5_v2.jsonl"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def replace_two_passages(text: str) -> str:
    """Apply the R1 S5 plural substitution, preserving sentence-initial case."""
    return text.replace("the two passages", "the passages").replace(
        "The two passages", "The passages"
    )


def load_frozen_cells() -> tuple[list[int], dict[int, dict]]:
    cells: dict[tuple[int, str, str], dict] = {}
    with LEG.open() as f:
        for line in f:
            row = json.loads(line)
            cells[(int(row["doc"]), row["meta"]["edit"], row["meta"]["arm"])] = row

    articles = sorted(R1.ARBN2_47)
    assert len(articles) == 47
    data: dict[int, dict] = {}
    titles = R1.load_titles()
    for pid in articles:
        contra = cells[(pid, "contra", "V0")]
        agree = cells[(pid, "agree_1", "V0")]
        c1, c2, cq = R1.parse_user(contra["user"])
        g1, g2, gq = R1.parse_user(agree["user"])
        assert cq == gq, (pid, "question changed across cells")
        for edit, canonical in (("contra", contra), ("agree_1", agree)):
            for arm in ("V0", "D"):
                assert cells[(pid, edit, arm)]["user"] == canonical["user"], (pid, edit, arm)
        k = int(contra["meta"]["target_k"])
        assert k in (1, 2), (pid, k)
        assert int(agree["meta"]["target_k"]) == k, pid

        # Preserve frozen R1 semantics and source metadata. V0 and D cells
        # must still match their exact Study 3 frozen sentence at original k.
        for arm in ("V0", "D"):
            src = cells[(pid, "contra", arm)]
            assert src["system"] == F.SYS_BASE + " " + R1.sent_for(arm, k), (pid, arm)

        ents = R1.entity_strings(titles[pid], cq)
        assert ents, pid
        data[pid] = {
            "contra": (c1, c2, cq),
            "agree_1": (g1, g2, gq),
            "k": k,
            "meta_c": dict(contra["meta"]),
            "meta_a": dict(agree["meta"]),
            "gold_c": (contra["gold"], contra["gold_alt"]),
            "gold_a": (agree["gold"], agree["gold_alt"]),
            "entities": sorted(ents, key=str.casefold),
        }
    return articles, data


def mentions_entity(text: str, entities: list[str]) -> bool:
    lowered = text.casefold()
    return any(entity.casefold() in lowered for entity in entities)


def make_layouts(articles: list[int], data: dict[int, dict]) -> tuple[dict[int, dict], dict]:
    layouts: dict[int, dict] = {}
    for idx, pid in enumerate(articles):
        rng = random.Random(5201 + idx)
        donor_order = [other for other in articles if other != pid]
        rng.shuffle(donor_order)
        eligible: list[dict] = []
        ineligible: list[dict] = []
        entities = data[pid]["entities"]
        for donor in donor_order:
            pref = rng.choice((1, 2))
            donor_passages = data[donor]["contra"][:2]
            choices = (pref, 3 - pref)
            chosen = next(
                (pno for pno in choices if not mentions_entity(donor_passages[pno - 1], entities)),
                None,
            )
            if chosen is None:
                ineligible.append({"doc": donor, "reason": "both passages mention a target entity"})
            else:
                text = replace_two_passages(donor_passages[chosen - 1])
                eligible.append({
                    "doc": donor,
                    "passage": chosen,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "preferred_passage": pref,
                    "used_fallback": chosen != pref,
                })

        # The list is built once and N variants are strict nested prefixes.
        if len(eligible) < 40:
            layouts[pid] = {
                "article_index": idx,
                "seed": 5201 + idx,
                "eligible_distractor_count": len(eligible),
                "required_distractors": 40,
                "eligible_distractors": [
                    {k: v for k, v in item.items() if k != "text"} for item in eligible
                ],
                "ineligible_donors": ineligible,
                "positions_by_n": {},
            }
            continue

        positions_by_n: dict[str, list[int]] = {}
        target_by_n: dict[str, int] = {}
        for n in NS:
            positions = sorted(rng.sample(range(n + 2), 2))
            positions_by_n[str(n)] = [p + 1 for p in positions]
            k = data[pid]["k"]
            target_by_n[str(n)] = positions[k - 1] + 1
        layouts[pid] = {
            "article_index": idx,
            "seed": 5201 + idx,
            "entity_strings": entities,
            "eligible_distractor_count": len(eligible),
            "required_distractors": 40,
            "eligible_distractors": [
                {k: v for k, v in item.items() if k != "text"} for item in eligible
            ],
            "ineligible_donors": ineligible,
            "positions_by_n": positions_by_n,
            "target_k_by_n": target_by_n,
            "n_prefix_donor_ids": {
                str(n): [item["doc"] for item in eligible[:n]] for n in NS
            },
            "frozen_k": data[pid]["k"],
            "frozen_value_p1": data[pid]["meta_c"]["value_p1"],
            "frozen_value_p2": data[pid]["meta_c"]["value_p2"],
        }
        # Keep the selected text separately for task assembly, but exclude it
        # from the published layout metadata to avoid duplicating source text.
        layouts[pid]["_selected"] = eligible
    return layouts, data


def render_user(pair: tuple[str, str, str], distractors: list[dict],
                original_positions: list[int]) -> tuple[str, int]:
    p1, p2, q = pair
    n = len(distractors)
    blocks: list[str | None] = [None] * (n + 2)
    blocks[original_positions[0] - 1] = replace_two_passages(p1)
    blocks[original_positions[1] - 1] = replace_two_passages(p2)
    for i in range(len(blocks)):
        if blocks[i] is None:
            blocks[i] = distractors.pop(0)["text"]
    # The selected list is copied per call, so consumption above is safe.
    return "".join(f"Passage {i + 1}.\n{txt}\n\n" for i, txt in enumerate(blocks)) + "Question:" + q, len(blocks)


def parse_rendered_passages(user: str) -> tuple[list[str], str]:
    passage_text, question = user.split("\n\nQuestion:", 1)
    matches = list(re.finditer(
        r"(?:^|\n\n)Passage (\d+)\.\n(.*?)(?=\n\nPassage \d+\.\n|$)",
        passage_text,
        flags=re.DOTALL,
    ))
    assert matches, "no numbered passages parsed"
    numbers = [int(m.group(1)) for m in matches]
    assert numbers == list(range(1, len(numbers) + 1)), numbers
    return [m.group(2) for m in matches], question


def build_rows(articles: list[int], data: dict[int, dict], layouts: dict[int, dict]) -> list[dict]:
    rows: list[dict] = []
    for pid in articles:
        layout = layouts[pid]
        selected = layout.get("_selected")
        if selected is None:
            continue
        for n in NS:
            positions = layout["positions_by_n"][str(n)]
            for arm in ARMS:
                is_ag = arm == "AG"
                source_edit = "agree_1" if is_ag else "contra"
                source_pair = data[pid][source_edit]
                meta = dict(data[pid]["meta_a"] if is_ag else data[pid]["meta_c"])
                meta.update({
                    "arm": arm,
                    "r4l_setting": f"N{n}",
                    "r4l_n": n,
                    "r4l_article_index": layout["article_index"],
                    "r4l_seed": layout["seed"],
                    "r4l_frozen_k": data[pid]["k"],
                    "r4l_frozen_value_p1": data[pid]["meta_c"]["value_p1"],
                    "r4l_frozen_value_p2": data[pid]["meta_c"]["value_p2"],
                    "r4l_target_value": data[pid]["meta_c"][f"value_p{data[pid]['k']}"] ,
                    "r4l_original_positions": positions,
                    "r4l_distractors": [
                        {"doc": d["doc"], "passage": d["passage"]}
                        for d in selected[:n]
                    ],
                    "target_k": layout["target_k_by_n"][str(n)],
                })
                n_distractors = [dict(d) for d in selected[:n]]
                user, n_passages = render_user(source_pair, n_distractors, positions)
                expected_system = R1.system_for(arm, meta["target_k"], "S5")
                ref_cell = "agree_1.AG" if is_ag else f"contra.{arm}"
                gold, gold_alt = data[pid]["gold_a"] if is_ag else data[pid]["gold_c"]
                rows.append({
                    "key": f"r4l_N{n}_{pid}_{arm}",
                    "cell": ref_cell,
                    "cond": ref_cell,
                    "doc": pid,
                    "system": expected_system,
                    "user": user,
                    "thinking": "on",
                    "gold": gold,
                    "gold_alt": gold_alt,
                    "meta": meta,
                    "n_passages": n_passages,
                })
    rows.sort(key=lambda row: row["key"])
    return rows


def check_rows(rows: list[dict], articles: list[int], data: dict[int, dict],
               layouts: dict[int, dict], r1_rows: dict[tuple[int, str], dict]) -> dict:
    assert len(rows) == 47 * 3 * 3, len(rows)
    keys = [r["key"] for r in rows]
    assert len(set(keys)) == len(keys), "duplicate task key"
    expected = 47 * 3 * 3 * REPS
    pairs = [(key, rep) for key in keys for rep in range(REPS)]
    assert len(pairs) == expected and len(set(pairs)) == expected
    phrase_count = 0
    bad_phrases = []
    frozen_sentence_checks = 0
    per_n = {str(n): {"tasks": 0, "phrase_count": 0, "sentences_verified": 0} for n in NS}
    for row in rows:
        pid = row["doc"]
        n = int(row["meta"]["r4l_n"])
        arm = row["meta"]["arm"]
        layout = layouts[pid]
        r1 = r1_rows[(pid, arm)]
        full_prompt = row["system"] + "\n" + row["user"]
        count = len(re.findall(r"the two passages", full_prompt, flags=re.IGNORECASE))
        phrase_count += count
        per_n[str(n)]["phrase_count"] += count
        if count:
            bad_phrases.append({"key": row["key"], "count": count})
        assert row["meta"]["r4l_frozen_k"] in (1, 2)
        assert row["meta"]["target_k"] == layout["target_k_by_n"][str(n)]
        assert row["meta"]["value_p1"] == data[pid]["meta_a" if arm == "AG" else "meta_c"]["value_p1"]
        assert row["meta"]["value_p2"] == data[pid]["meta_a" if arm == "AG" else "meta_c"]["value_p2"]
        assert row["meta"]["r4l_frozen_value_p1"] == data[pid]["meta_c"]["value_p1"]
        assert row["meta"]["r4l_frozen_value_p2"] == data[pid]["meta_c"]["value_p2"]
        assert row["system"] == R1.system_for(arm, row["meta"]["target_k"], "S5")

        # Compare against R1 S5 at the same article and arm. The allowed
        # sentence changes are exactly the plural substitution and, for D,
        # replacing R1's remapped passage index with this row's remapped index.
        old_sys = r1["system"]
        old_sys = replace_two_passages(old_sys)
        old_k = int(r1["meta"]["target_k"])
        new_k = int(row["meta"]["target_k"])
        if arm == "D":
            old_sys = old_sys.replace(f"passage {old_k}", f"passage {new_k}")
        assert old_sys == row["system"], (row["key"], old_sys, row["system"])
        frozen_sentence_checks += 1
        per_n[str(n)]["sentences_verified"] += 1
        per_n[str(n)]["tasks"] += 1

        # Check every passage block: original cells occupy their recorded
        # positions in relative order, while donor blocks match the same
        # ordered prefix in every arm for this article/N.
        blocks, question = parse_rendered_passages(row["user"])
        assert len(blocks) == n + 2
        assert question == data[pid]["contra"][2]
        pos1, pos2 = row["meta"]["r4l_original_positions"]
        source_pair = data[pid]["agree_1" if arm == "AG" else "contra"]
        assert blocks[pos1 - 1] == replace_two_passages(source_pair[0]), row["key"]
        assert blocks[pos2 - 1] == replace_two_passages(source_pair[1]), row["key"]
        assert row["meta"]["r4l_distractors"] == [
            {"doc": d["doc"], "passage": d["passage"]}
            for d in layout["_selected"][:n]
        ]
        assert len({d["doc"] for d in row["meta"]["r4l_distractors"]}) == n
        donor_iter = iter(layout["_selected"][:n])
        for i, block in enumerate(blocks, start=1):
            if i in (pos1, pos2):
                continue
            assert block == next(donor_iter)["text"], row["key"]
        assert all(not mentions_entity(d["text"], data[pid]["entities"])
                   for d in layout["_selected"][:n])

    assert phrase_count == 0, bad_phrases
    # Prefix nesting and article-specific positions are shared across arms.
    for pid in articles:
        layout = layouts[pid]
        donor_lists = layout["n_prefix_donor_ids"]
        assert donor_lists["10"] == donor_lists["20"][:10]
        assert donor_lists["20"] == donor_lists["40"][:20]
        for n in NS:
            taskset = [r for r in rows if r["doc"] == pid and r["meta"]["r4l_n"] == n]
            assert len(taskset) == 3
            assert len({tuple(r["meta"]["r4l_original_positions"]) for r in taskset}) == 1

    # Three actual R1-vs-R4L unified diffs per N (AG, V0, D for first article).
    sample_pid = articles[0]
    diff_parts = []
    for n in NS:
        for arm in ARMS:
            built = next(r for r in rows if r["doc"] == sample_pid and
                         r["meta"]["r4l_n"] == n and r["meta"]["arm"] == arm)
            ref = r1_rows[(sample_pid, arm)]
            diff_parts.append(f"\n=== N={n} article={sample_pid} arm={arm} ===\n")
            diff_parts.append("-- system --\n")
            diff_parts.extend(difflib.unified_diff(
                ref["system"].splitlines(keepends=True),
                built["system"].splitlines(keepends=True),
                fromfile=f"R1:{ref['key']}:system", tofile=f"R4L:{built['key']}:system",
            ))
            diff_parts.append("-- user --\n")
            diff_parts.extend(difflib.unified_diff(
                ref["user"].splitlines(keepends=True),
                built["user"].splitlines(keepends=True),
                fromfile=f"R1:{ref['key']}:user", tofile=f"R4L:{built['key']}:user",
                n=2,
            ))

    return {
        "tasks": len(rows),
        "unique_keys": len(set(keys)),
        "replications": REPS,
        "unique_key_rep_pairs": len(set(pairs)),
        "expected_requests": expected,
        "duplicate_key_rep_pairs": 0,
        "prompt_phrase_count_case_insensitive": phrase_count,
        "frozen_system_checks": frozen_sentence_checks,
        "per_n": per_n,
        "diff_text": "".join(diff_parts),
        "sample_diff_article": sample_pid,
        "sample_diff_arms_per_n": list(ARMS),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    articles, data = load_frozen_cells()
    layouts, _ = make_layouts(articles, data)
    eligibility = {
        "experiment": "R4L",
        "seed_rule": "5201 + zero-based sorted ARBN2_47 article index",
        "selection_algorithm": (
            "Shuffle the 46 other article IDs; for each donor, draw preferred passage 1/2; "
            "use the preferred passage if entity-clean, otherwise the other if entity-clean; "
            "skip only if both contain a target entity. Prefix the resulting ordered list."
        ),
        "required_minimum": 40,
        "eligible_counts": {str(pid): layouts[pid]["eligible_distractor_count"] for pid in articles},
        "under_40": {str(pid): layouts[pid]["eligible_distractor_count"]
                     for pid in articles if layouts[pid]["eligible_distractor_count"] < 40},
        "total_items": len(articles),
    }
    eligibility_path = OUT / "eligibility.json"
    eligibility_path.write_text(json.dumps(eligibility, indent=2, sort_keys=True) + "\n")
    if eligibility["under_40"]:
        print(json.dumps({"eligibility": eligibility, "eligibility_path": str(eligibility_path)}, indent=2))
        return 2

    r1_rows_list = read_jsonl(R1_S5)
    r1_rows = {(int(r["doc"]), r["meta"]["arm"]): r for r in r1_rows_list}
    assert len(r1_rows) == 47 * 7
    rows = build_rows(articles, data, layouts)
    checks = check_rows(rows, articles, data, layouts, r1_rows)

    # Published item layout metadata excludes text bodies while retaining all
    # chosen donors, eligibility counts, original positions, and hashes.
    public_layouts = {
        str(pid): {k: v for k, v in layouts[pid].items() if k != "_selected"}
        for pid in articles
    }
    layout_path = OUT / "item_layouts.json"
    layout_path.write_text(json.dumps(public_layouts, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    tasks_path = OUT / "tasks.jsonl"
    tasks_text = "".join(
        json.dumps({k: v for k, v in row.items() if k != "n_passages"},
                   ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    if tasks_path.exists():
        assert tasks_path.read_text() == tasks_text, "tasks.jsonl changed; refusing to overwrite frozen bytes"
    else:
        tasks_path.write_text(tasks_text)
    diff_path = OUT / "r1_s5_sample_diffs.txt"
    diff_path.write_text(checks.pop("diff_text"))

    assert len(rows) == 423
    assert checks["unique_key_rep_pairs"] == 3384
    assert checks["prompt_phrase_count_case_insensitive"] == 0
    outputs = {
        "eligibility.json": sha256_file(eligibility_path),
        "item_layouts.json": sha256_file(layout_path),
        "tasks.jsonl": sha256_file(tasks_path),
        "r1_s5_sample_diffs.txt": sha256_file(diff_path),
    }
    inputs = {
        "analysis/arbn3/tasks_confirm_final/tasks_legN_final.jsonl": sha256_file(LEG),
        "analysis/reb_r1/build_r1.py": sha256_file(ROOT / "analysis" / "reb_r1" / "build_r1.py"),
        "analysis/reb_r1/tasks/r1_anchor_S5_v2.jsonl": sha256_file(R1_S5),
    }
    manifest = {
        "experiment": "R4L",
        "description": "423 unique task templates; 8 repetitions each; 3,384 request key/repetition pairs.",
        "arms": list(ARMS),
        "n_distractors": list(NS),
        "rows_per_n": {str(n): 47 * len(ARMS) for n in NS},
        "rows_per_arm": {arm: 47 * len(NS) for arm in ARMS},
        "checks": checks,
        "input_sha256": inputs,
        "output_sha256": outputs,
        "r1_reference": str(R1_S5.relative_to(ROOT)),
        "r1_reference_sha256": inputs["analysis/reb_r1/tasks/r1_anchor_S5_v2.jsonl"],
        "layout_file": str(layout_path.relative_to(ROOT)),
        "tasks_file": str(tasks_path.relative_to(ROOT)),
        "diff_file": str(diff_path.relative_to(ROOT)),
        "eligibility_file": str(eligibility_path.relative_to(ROOT)),
    }
    manifest_path = OUT / "sha256sums.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    manifest_hash = sha256_file(manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path.relative_to(ROOT)),
        "manifest_sha256": manifest_hash,
        "outputs": outputs,
        "counts": {
            "tasks": len(rows),
            "requests": checks["expected_requests"],
            "eligible_min": min(eligibility["eligible_counts"].values()),
            "eligible_max": max(eligibility["eligible_counts"].values()),
            "phrase_count": checks["prompt_phrase_count_case_insensitive"],
        },
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
