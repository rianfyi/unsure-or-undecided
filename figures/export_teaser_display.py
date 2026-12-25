"""Write teaser_survival_display.tex (Figure 1 display curves) from data/teaser_survival.csv.

Display only: shape-preserving PCHIP interpolation in log(t) on a 400-point log grid joined with the
original thresholds. Every original point is kept; the survival estimates and bootstrap bounds are unchanged.
"""
from pathlib import Path
import collections
import csv

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
groups = collections.defaultdict(list)
for row in csv.DictReader((HERE / "data/teaser_survival.csv").open()):
    groups[row["corpus"], row["curve"]].append(row)
colors = dict(unresolved="cUnres", agreeing="cAgree", directive="cDir", permission="cPerm")
display = []
for corpus in ("constructed", "wikipedia"):
    bands, curves = [], []
    for curve, color in colors.items():
        rows = groups[corpus, curve]
        ts = np.array([float(r["t"]) for r in rows])
        dense = np.unique(np.concatenate((np.geomspace(ts[0], ts[-1], 400), ts)))
        vals = {key: PchipInterpolator(np.log(ts), [float(r[key]) for r in rows])(np.log(dense))
                for key in ("S", "lo", "hi")}
        assert np.all(np.diff(vals["S"]) <= 1e-12)  # survival never increases
        assert np.all(vals["lo"] <= vals["S"] + 1e-12) and np.all(vals["S"] <= vals["hi"] + 1e-12)
        points = "\n".join(f"({t:.12g},{s:.12g})" for t, s in zip(dense, vals["S"]))
        path = "\n -- ".join(
            [f"(axis cs:{t:.12g},{s:.12g})" for t, s in zip(dense, vals["lo"])] +
            [f"(axis cs:{t:.12g},{s:.12g})" for t, s in zip(dense[::-1], vals["hi"][::-1])])
        bands.append(f"\\path[fill={color},draw=none] {path} -- cycle;")
        curves.append(f"\\addplot[pline,line width=1.3pt,line join=round,line cap=round,no marks,color={color},forget plot] coordinates {{\n{points}\n}};")
    display.append("\\expandafter\\def\\csname TeaserBands" + corpus + "\\endcsname{%\n" + "\n".join(bands) + "\n}")
    display.append("\\expandafter\\def\\csname TeaserCurves" + corpus + "\\endcsname{%\n" + "\n".join(curves) + "\n}")
(HERE / "teaser_survival_display.tex").write_text(
    "% Generated display-only PCHIP interpolation; original CSV is unchanged.\n" + "\n".join(display) + "\n")
