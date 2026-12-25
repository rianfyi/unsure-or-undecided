"""Load frozen vendor grading modules (implementation A)."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

FROZEN = Path(__file__).resolve().parents[1] / "frozen"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


HF1 = _load("clean_hf1", FROZEN / "clean_hf1.py")
HF2 = _load("clean_hf2", FROZEN / "clean_hf2.py")
X3 = _load("s531_x3_normalize", FROZEN / "x3_normalize.py")
LEGN = _load("s531_arbn_match_frozen", FROZEN / "arbn_match_frozen.py")
R2 = _load("s531_grade_r2", FROZEN / "analysis" / "reb_r2" / "grade_r2.py")
WGRADE = _load("s531_frozen_legn_grade", FROZEN / "wgrade.py")


def provenance() -> dict:
    out = {}
    for p in sorted(FROZEN.rglob("*.py")):
        import hashlib
        out[str(p.relative_to(FROZEN))] = hashlib.sha256(
            p.read_bytes()).hexdigest()
    return out
