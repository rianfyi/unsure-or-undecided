"""Regression gate: R4K v2 two-claim values with B's grading/bootstrap code."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as C
import b_map as M

R4K_DIR = "/tmp/r4k_rows"
TARGETS = {
    ("U", "E"): {"anchor": 0.0033, "20b": 0.0250, "120b": 0.2383},
    ("ET", "E"): {"anchor": 0.0033, "20b": 0.0633, "120b": 0.1050},
    ("ET", "N"): {"anchor": 1.0000, "20b": 0.9333, "120b": 0.9667},
}
ARM = {"U": "U", "ET-3": "ET"}
MAXTOK = 126976


def load_tasks(model):
    out = {}
    with open(C.R4K_TASKS[model], encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["key"]] = r
    return out


def gate_model(model):
    tasks = load_tasks(model)
    gpt = model in ("20b", "120b")
    per_gen_world = {}  # (gen, twin, rep) -> [correct,...] for E
    per_gen_n = {}  # gen -> [conflict indicators] for N ET
    diag = {"rows": 0, "d2": 0, "valid": 0, "capped": 0,
            "unmatched_key": 0, "gold_miss": 0}
    n_rep = {}
    with open(os.path.join(R4K_DIR, "rows_%s.jsonl" % model),
              encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            diag["rows"] += 1
            r = json.loads(line)
            key = r["key"]
            if not key.startswith("s521_d2_"):
                continue
            diag["d2"] += 1
            t = tasks.get(key)
            if t is None:
                diag["unmatched_key"] += 1
                continue
            m = t["meta"]
            arm = ARM[m["arm"]]
            try:
                ctok = int(r.get("completion_tokens", 0))
            except (TypeError, ValueError):
                ctok = 0
            if r.get("think_closed") is not True:
                diag["unclosed"] = diag.get("unclosed", 0) + 1
            diag["valid"] += 1
            rep = int(r.get("rep", 0))
            n_rep[rep] = n_rep.get(rep, 0) + 1
            capped = (r.get("finish_reason") == "length" or ctok >= MAXTOK)
            if capped:
                diag["capped"] += 1
            cands = m["candidates"]
            text = M._HF1.clean_text(r.get("text") or "")
            if gpt:
                text = M._HF1.clean_text(M._HF2.clean_hf2_text(text))
            cls, _ = M._R2.grade_r2(text, {"a": cands["a"],
                                           "b": cands["b"]})
            gold = r.get("gold", t.get("gold"))
            lab = M.truth_label(gold, [cands["a"], cands["b"]])
            if lab is None:
                diag["gold_miss"] += 1
                correct = False
            else:
                want = lab
                correct = (not capped) and cls == want
            gen = m["generator"]
            if m["stratum"] == "E":
                per_gen_world.setdefault(
                    (arm, gen, m["twin_id"], rep), []).append(correct)
            elif arm == "ET":
                per_gen_n.setdefault(gen, []).append(cls == "CONFLICT")
    return per_gen_world, per_gen_n, diag, n_rep, tasks


def mean_of_generator_means(per_gen):
    gm = {g: sum(v) / len(v) for g, v in per_gen.items() if v}
    return sum(gm.values()) / len(gm), gm


def main():
    ok_all = True
    for model in ("anchor", "20b", "120b"):
        worlds, n_et, diag, n_rep, tasks = gate_model(model)
        print("=" * 20, model, diag, "reps:", n_rep)
        exp_w = {}
        for key, t in tasks.items():
            if not key.startswith("s521_d2_"):
                continue
            m = t["meta"]
            if m["stratum"] != "E":
                continue
            for rep in sorted(n_rep):
                exp_w.setdefault(ARM[m["arm"]], {}).setdefault(
                    m["generator"], set()).add((m["twin_id"], rep))
        for arm in ("U", "ET"):
            pg = {}
            for (a, g, t, rep), vals in worlds.items():
                if a == arm:
                    pg.setdefault(g, []).append(
                        0.0 if all(vals) and len(vals) == 2 else 1.0)
            exp_n = {g: len(v) for g, v in exp_w[arm].items()}
            got_n = {g: len(v) for g, v in pg.items()}
            assert got_n == exp_n, (model, arm, got_n, exp_n)
            point, gm = mean_of_generator_means(pg)
            tgt = TARGETS[(arm, "E")][model]
            ok = round(point, 4) == tgt
            ok_all = ok_all and ok
            print("  E world-fail %-3s point=%.4f target=%.4f %s n=%s gm=%s"
                  % (arm, point, tgt, "PASS" if ok else "FAIL",
                     {g: len(v) for g, v in pg.items()},
                     {g: round(v, 4) for g, v in gm.items()}))
        point, gm = mean_of_generator_means(n_et)
        tgt = TARGETS[("ET", "N")][model]
        ok = round(point, 4) == tgt
        ok_all = ok_all and ok
        print("  N ET-conflict  point=%.4f target=%.4f %s gm=%s"
              % (point, tgt, "PASS" if ok else "FAIL",
                 {g: round(v, 4) for g, v in gm.items()}))
    print("GATE:", "PASS" if ok_all else "FAIL")


if __name__ == "__main__":
    main()
