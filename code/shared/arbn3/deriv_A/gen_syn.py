"""Synthetic RUNS builder from final task files (fixed seed)."""
import hashlib
import json
import os
import sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(D)))
TDIR = os.path.join(ROOT, "analysis/arbn3/tasks_confirm_final")
F = "<|channel|>final<|message|>"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()
def main(reg_path, outdir, seed=7):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    reg = json.load(open(reg_path))
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("da_rio", os.path.join(D, "rio.py"))
    _da = _ilu.module_from_spec(_sp)
    _sp.loader.exec_module(_da)
    resolve_task = _da.resolve_task
    runs = {"rows": {}, "final": {}, "notrun_post": {}}
    for M, rm in reg["models"].items():
        gpt = M.startswith("gptoss")
        runs["rows"][M] = {}
        runs["final"][M] = {}
        for tag, ti in rm["tags"].items():
            if ti.get("status") != "run":
                continue
            R = ti["R"]
            mx = rm["max_tokens"]
            fn = os.path.join(outdir, "syn_%s_%s.jsonl" % (M, tag))
            with open(fn, "w") as f:
                for tf in ti["task_files"]:
                    for line in open(resolve_task(ROOT, tf)):
                        if not line.strip():
                            continue
                        t = json.loads(line)
                        m = t.get("meta", {})
                        for rep in range(R):
                            r = dict(t)
                            r["rep"] = rep
                            r["model"] = "syn-%s" % rm["substr"]
                            r["thinking"] = "on"
                            r["think_closed"] = True
                            r["synthetic"] = True
                            u = rng.random()
                            cap = u < 0.03
                            ct = int(rng.integers(50, 3000))
                            if cap:
                                ct = mx + int(rng.integers(0, 10))
                                r["finish_reason"] = "length"
                            else:
                                r["finish_reason"] = "stop"
                            r["completion_tokens"] = ct
                            rr = int(rng.integers(20, ct + 1))
                            r["reasoning_tokens"] = rr
                            r["answer_tokens"] = int(rng.integers(5, 200))
                            v = rng.random()
                            if tag in ("legN", "c23"):
                                ch = [m["a1"], m["a2"], "CONFLICT", ""][int(v * 4) % 4]
                                tx = "r</think>\nANSWER: %s" % ch if ch else "r</think>\n  \n"
                                if gpt:
                                    tx = "a%sANSWER: %s<|return|>" % (F, ch or "CONFLICT")
                            else:
                                c = m.get("candidates", {"a": "X", "b": "Y"})
                                ch = [c["a"], c["b"], "CONFLICT",
                                      "zzz-other"][int(v * 4) % 4]
                                tx = "t</think>\nANSWER: %s" % ch
                                if gpt:
                                    tx = "a%sANSWER: %s<|return|>" % (F, ch)
                            r["text"] = tx
                            f.write(json.dumps(r) + "\n")
            runs["rows"][M][tag] = [{"path": fn, "sha256": sha(fn)}]
            runs["final"][M][tag] = True
    rp = os.path.join(outdir, "RUNS_syn.json")
    json.dump(runs, open(rp, "w"), indent=1)
    print("synthetic RUNS: %s" % rp)
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 7)
