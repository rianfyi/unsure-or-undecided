"""W269 ARB-N2 frozen selector. STDLIB ONLY."""
import random


def choose(pageid, eligible):
    """Deterministic pick. eligible: list of dicts with tag_index,
    vtag_offset, vother_offset. Empty -> None."""
    if not eligible:
        return None
    ordered = sorted(
        eligible,
        key=lambda d: (d["tag_index"], d["vtag_offset"], d["vother_offset"]),
    )
    return random.Random(2603 + pageid).choice(ordered)
