"""Agreement of implementation-B mapping/grading vs runner grades."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as C
import b_map as M

SENT_OTHER = "ZZZQZX"
SENT_CAPPED = "ZZZQZXCAP"


def grade_one(summary, final_capped, task_meta):
    pop = summary["population"]
    method = summary["method"]
    gpt = M.is_gpt_oss(summary.get("model_key"))
    cands = summary["candidates"]
    full = summary.get("final_text") or ""
    vis = summary.get("visible_answer") or ""
    if gpt:
        visible_ok = M.FINAL_MARK in full
    else:
        visible_ok = "</think>" in full
    seg = M.native_segment(vis, method, pop) if visible_ok else None
    mapped = M.map_answer_text(seg, cands, capped=bool(final_capped),
                               population=pop, meta=task_meta)
    cls = mapped["mapped_class"]
    if cls == "a":
        flag = cands[0]
    elif cls == "b":
        flag = cands[1]
    elif cls == "abstention":
        flag = "CONFLICT"
    elif cls == "capped":
        flag = SENT_CAPPED
    else:
        flag = SENT_OTHER
    canon_text = M.canonical_input(flag if seg is not None or
                                   mapped["capped"] else None,
                                   full, gpt, pop)
    if pop == "P2":
        task = {"meta": task_meta, "population": "P2"}
        canon_cls, _, _ = M.grade_p2_chain(canon_text, task, gpt)
        plain_cls, _, _ = M.grade_p2_chain(full, task, gpt)
    else:
        canon_cls, _ = M.grade_p1_plain(canon_text, gpt, cands)
        plain_cls, _ = M.grade_p1_plain(full, gpt, cands)
    return {"segment": seg, "mapped_class": cls,
            "mapped_value": mapped["mapped_value"],
            "canonical_class": canon_cls, "plain_class": plain_cls}


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "20b"
    summaries, calls = C.load_rows(model)
    tasks = {}
    with open(C.TASKS_JSONL, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                tasks[r["task_id"]] = r
    agree_m, agree_c, agree_p = {}, {}, {}
    disag = []
    for tid, s in summaries.items():
        fc = {c["call_id"]: c for c in calls.get(tid, [])}
        fcall = fc.get(s["final_call_id"], {})
        t = tasks.get(tid, {})
        mine = grade_one(s, fcall.get("capped"), t.get("meta", {}))
        g = s["grade"]
        m = s["method"]
        agree_m[m] = agree_m.get(m, [0, 0])
        agree_m[m][1] += 1
        agree_m[m][0] += (mine["mapped_class"] == g["mapped_class"])
        agree_c[m] = agree_c.get(m, [0, 0])
        agree_c[m][1] += 1
        agree_c[m][0] += (mine["canonical_class"] ==
                          g["canonical_grade"]["class"])
        agree_p[m] = agree_p.get(m, [0, 0])
        agree_p[m][1] += 1
        agree_p[m][0] += (mine["plain_class"] ==
                          g["frozen_grade"]["class"])
        if (mine["mapped_class"] != g["mapped_class"] or
                mine["canonical_class"] != g["canonical_grade"]["class"]):
            disag.append({"task_id": tid, "method": m,
                          "mine_mapped": mine["mapped_class"],
                          "runner_mapped": g["mapped_class"],
                          "mine_canon": mine["canonical_class"],
                          "runner_canon": g["canonical_grade"]["class"],
                          "answer_text": g.get("answer_text"),
                          "final_tail": (s.get("final_text") or "")[-200:]})
    print("model", model)
    for m in sorted(set(agree_m) | set(agree_c)):
        a, n = agree_m[m]
        c, _ = agree_c[m]
        p, _ = agree_p[m]
        print("%s mapped %d/%d=%.4f canon %d/%d=%.4f plain %d/%d=%.4f"
              % (m, a, n, a / n, c, n, c / n, p, n, p / n))
    out = os.path.join(C.DERIVE, "disagreements_%s.json" % model)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(disag, fh, indent=1)
    print("disagreements:", len(disag), "->", out)


if __name__ == "__main__":
    main()
