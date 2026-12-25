"""B legS S1-S5, CORE, calls."""
import math
import numpy as np
from scipy import stats as st
from analysis.arbn3.deriv_B.const import M25,TAU,cp
from analysis.arbn3.deriv_B.stats import boot_contrast,boot_share
def s_mean(per): return float(np.mean([np.mean(v) for v in per.values() if v])) if any(per.values()) else None
def binom_p(b,n,p0):
    from scipy.stats import binom
    return float(binom.cdf(b,n,p0))
def cp_ub(b,n,alpha=0.025):
    from scipy.stats import beta
    if b>=n: return 1.0
    return float(beta.ppf(1-alpha,b+1,n-b))
def s1_boot(dvals):
    per={"G1":[],"G2":[],"G3":[]}
    for (g,_),v in sorted(dvals.items()): per[g].append(v)
    return boot_contrast(per,{"G1":100,"G2":100,"G3":100},-1,0.05)
def core_rule(s1,s2,s3,s4):
    ps=[s1["p"],s2["p"],s3["p"],s4["p"]]
    fails=any([s1.get("harm"),s2.get("fail"),s3.get("fail"),s4.get("fail")])
    holds=all(p is not None and p<0.025 for p in ps)
    if fails: return "REFUTED",max([p for p in ps if p is not None] or [1.0])
    if holds: return "HOLDS",max(ps)
    # B3: withholding-labelled neither holds nor fails -> INCONCLUSIVE
    return "INCONCLUSIVE",max([p for p in ps if p is not None] or [1.0])
