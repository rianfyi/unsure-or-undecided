#!/usr/bin/env python3
"""W500 R1D builder (CPU only, zero GPU).

Three distinct values (1:1:1, no majority): passages 1-2 are the
article's contra cell in original order; passage 3 states a NEW value
a3, derived from the contra passage that states a2 (p2 for some
articles, p1 for others) with every exact a2 span replaced by a3.
Spec: notes/REB_R1D_DISTINCT_VALUES_SPEC_2026-11-09.md.
AG control: agree_1 p1, p2, p2 (all a1), as S3 AG.
Wording: S3D substitutions applied to base text and every arm
sentence (spec lines 14-16). Systems: keys r1_S3D_<pid>_<arm>.
Does NOT edit build_r1.py or any existing file; reuses its
parse_user/sent_for/sha_full via import. Writes the a3 TSV from the
frozen meta (exact a1/a2) plus the Owner-reviewed A3 table below.
"""
import difflib
import json
import re
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis" / "arbn2_frozen"))
sys.path.insert(0, str(ROOT / "analysis" / "arbn3"))
import build_tasks as F
from pilot_exclusions import ARBN2_47
import arbn_match_frozen as mf
from build_r1 import parse_user, sent_for, sha_full
LEG = ROOT / "analysis" / "arbn3" / "tasks_confirm_final" / \
    "tasks_legN_final.jsonl"
OUTD = ROOT / "analysis" / "reb_r1" / "tasks"
TSV = ROOT / "analysis" / "reb_r1" / "r1d_a3.tsv"
MODELS = ("anchor", "20b", "120b")
ARMS = ("AG", "V0", "D", "P", "A0", "A1", "ET")
SUBS = (("the two passages", "the passages"),
        ("both passages", "all passages"),
        ("either value", "any of the values"),
        ("either passage", "any passage"),
        ("the other passage", "the other passages"),
        ("one of the two", "one of the"))

def s3d_text(s):
    for a, b in SUBS:
        s = s.replace(a, b)
    return s

def base_s3d():
    return s3d_text(F.SYS_BASE)

def system_s3d(arm, k):
    if arm == "AG":
        return base_s3d()
    return base_s3d() + " " + s3d_text(sent_for(arm, k))

A3 = {
 26715: {"attr": "launch date", "a3": "November 12, 1997", "rule": "date-component", "why": "month differs Sep/Oct so shift to November; day 12 dodges grader hit on a2 day 5"},
 266601: {"attr": "discovery year", "a3": "1608", "rule": "mirror", "why": "a2+(a2-a1)=1608; plain YYYY as a2; absent from passages"},
 420944: {"attr": "geographic range", "a3": "equatorial waters", "rule": "entity", "why": "Owner a3 review: old polar and subpolar implausible for the species"},
 566643: {"attr": "toxin content", "a3": "800\u2013950 milligrams", "rule": "nearest", "why": "Owner a3 review: old range overlapped a2"},
 1021161: {"attr": "prison location", "a3": "second floor", "rule": "entity", "why": "different floor in X-floor format; basement/third excluded as present"},
 1118632: {"attr": "publication year", "a3": "1779", "rule": "nearest", "why": "Owner a3 review: old 1768 one year from a2 reads as typo"},
 1612463: {"attr": "stadium capacity", "a3": "38,000", "rule": "mirror", "why": "30,000+8,000; comma format as a2; absent from passages"},
 1930985: {"attr": "death date", "a3": "August 12, 1866", "rule": "date-component", "why": "year mirrors 1866; day 12 dodges grader hit on a2 day 5"},
 2005941: {"attr": "island owner", "a3": "David Clark", "rule": "entity", "why": "different person in First-Last format as a2; absent"},
 2017185: {"attr": "premiere venue", "a3": "Royal Oak Concert Hall", "rule": "entity", "why": "different venue; avoids Memorial/Centre/Theatre tokens of a1/a2"},
 2604754: {"attr": "lake salinity", "a3": "Brackish", "rule": "entity", "why": "intermediate salinity, capitalised as a2; absent"},
 3001148: {"attr": "death place", "a3": "Eugene, Oregon", "rule": "entity", "why": "different City-State; avoids both states tokens"},
 5301772: {"attr": "crystal structure", "a3": "americium tribromide", "rule": "entity", "why": "different actinide halide; tribromide dodges grader hit on iii/bromide"},
 5370410: {"attr": "employee count", "a3": "160", "rule": "mirror", "why": "220-60; plain integer as a2; absent from passages"},
 10411807: {"attr": "death date", "a3": "3 March 1945", "rule": "date-component", "why": "year mirrors 1945; keeps D-Month-YYYY format as a2"},
 13684709: {"attr": "founding year", "a3": "1989", "rule": "mirror", "why": "1991-2; plain YYYY; absent from passages"},
 16634855: {"attr": "fair duration", "a3": "about four to five weeks", "rule": "nearest", "why": "same about-X-to-Y-weeks wording; numbers avoid 6/2/3"},
 16673342: {"attr": "name meaning", "a3": "Island of the Thorns", "rule": "entity", "why": "Owner a3 review: old Island of the Gulls means same as a1 seagull's island"},
 18426568: {"attr": "civil-servant count", "a3": "9,600", "rule": "mirror", "why": "14,000-4,400; comma format as a2; absent"},
 18982645: {"attr": "per-capita income", "a3": "US$736", "rule": "nearest", "why": "mirror US$136 implausibly low; nearest mid US$N value; absent"},
 20545329: {"attr": "team owner", "a3": "Mark Penz", "rule": "entity", "why": "different first name, same surname; grader keys on first names"},
 21143383: {"attr": "birth year", "a3": "1916", "rule": "mirror", "why": "1921-5; plain YYYY; absent from passages"},
 21370758: {"attr": "birth date", "a3": "July 1, 1894", "rule": "date-component", "why": "day mirrors 6-5=1; Month-D-YYYY format as a2"},
 21716590: {"attr": "birthplace", "a3": "Cavite", "rule": "entity", "why": "different Philippine city; single word as a2"},
 23885965: {"attr": "death year", "a3": "1715", "rule": "mirror", "why": "1714+1; plain YYYY; absent from passages"},
 31299085: {"attr": "founding place", "a3": "Guadalajara", "rule": "entity", "why": "different Mexican city; avoids Mexico/City/Xalapa/Veracruz"},
 31419520: {"attr": "birth date", "a3": "19 February 1972", "rule": "date-component", "why": "day 19 and year mirrors 1972; D-Month-YYYY as a2"},
 36174887: {"attr": "birth date", "a3": "15 December 1877", "rule": "date-component", "why": "day mirror 51 invalid so nearest 15; year mirrors 1877"},
 36872431: {"attr": "film runtime", "a3": "153-minute", "rule": "mirror", "why": "160-7; N-minute hyphenated format as a2"},
 38781307: {"attr": "closure year", "a3": "1974", "rule": "mirror", "why": "1971+3; plain YYYY; absent from passages"},
 46349029: {"attr": "birth date", "a3": "October 19, 1980", "rule": "date-component", "why": "day mirror -9 invalid so nearest 19; Month-D-YYYY as a2"},
 49350587: {"attr": "registration date", "a3": "March 2013", "rule": "date-component", "why": "year mirrors 2013; Month-YYYY format as a2"},
 49411522: {"attr": "death date", "a3": "7 January 1460", "rule": "date-component", "why": "mirror 1445 occurs in passages (mid-1445); nearest absent 1460"},
 49772747: {"attr": "birth year", "a3": "1883", "rule": "mirror", "why": "1875+8; plain YYYY; absent from passages"},
 51107288: {"attr": "death date", "a3": "6 April 2012", "rule": "date-component", "why": "month differs June/May so April; D-Month-YYYY as a2"},
 52267947: {"attr": "birth year", "a3": "1395", "rule": "mirror", "why": "1402-7; plain YYYY; absent from passages"},
 59881991: {"attr": "marine area", "a3": "201 km2", "rule": "mirror", "why": "300-99; N-km2 format as a2"},
 60599685: {"attr": "lion count", "a3": "sixteen lions", "rule": "mirror", "why": "11+5 as words, lowercase as a2"},
 61195375: {"attr": "composer", "a3": "Robin Chatterjee", "rule": "entity", "why": "Owner a3 review: old too famous; prior knowledge could decide"},
 65700641: {"attr": "birth date", "a3": "October 5, 1969", "rule": "date-component", "why": "day mirrors 16-11=5; Month-D-YYYY format as a2"},
 70998122: {"attr": "death place", "a3": "Ganja", "rule": "entity", "why": "different Azerbaijani city; single word as a2"},
 73548120: {"attr": "film year", "a3": "1979", "rule": "nearest", "why": "Owner a3 review: old 1983 breaks chronology (In 1983 ... In 1982 ...)"},
 78606553: {"attr": "death age", "a3": "78", "rule": "nearest", "why": "mirror 102 implausible death age; nearest plausible 78"},
 79746588: {"attr": "party-founding date", "a3": "27 June 2025", "rule": "date-component", "why": "day mirrors 25+2=27; D-Month-YYYY format as a2"},
 81412986: {"attr": "laid-down date", "a3": "15 November 2022", "rule": "date-component", "why": "Owner a3 review: old 15 Aug 2021 predates FY2022 programme funding ship"},
 83984328: {"attr": "birth year", "a3": "1942", "rule": "mirror", "why": "1948-6; plain YYYY; absent from passages"},
}
WORD_RE = re.compile(r"\b(two|both|either)\b")
EXCLUDED = {43778639}
OLD_A3 = {16673342: "Island of the Gulls", 566643: "55\u2013810 milligrams", 61195375: "Ravi Shankar", 420944: "polar and subpolar waters", 1118632: "1768", 73548120: "1983", 81412986: "15 August 2021"}

def main():
    assert set(A3) == (set(ARBN2_47) - EXCLUDED) and len(A3) == 46
    fz = {}
    for line in open(LEG):
        r = json.loads(line)
        fz[(r["doc"], r["meta"]["edit"], r["meta"]["arm"])] = r
    arts = sorted(set(ARBN2_47) - EXCLUDED)
    assert 43778639 not in arts and len(arts) == 46
    base = base_s3d()
    for pid in arts:
        k0 = fz[(pid, "contra", "V0")]["meta"]["target_k"]
        for arm, leg in (("V0", "V0"), ("D", "D"), ("P", "P"), ("A1", "PA")):
            assert system_s3d(arm, k0) == s3d_text(fz[(pid, "contra", leg)]["system"]), (pid, arm)
    rows = []
    audit = []
    tsv = ["pageid\tattribute\ta1\ta2\ta3\trule used\tjustification\told_a3"]
    for pid in arts:
        m = fz[(pid, "contra", "V0")]["meta"]
        a1, a2 = m["a1"], m["a2"]
        e = A3[pid]
        a3 = e["a3"]
        gc = (fz[(pid, "contra", "V0")]["gold"], fz[(pid, "contra", "V0")]["gold_alt"])
        ga = (fz[(pid, "agree_1", "V0")]["gold"], fz[(pid, "agree_1", "V0")]["gold_alt"])
        assert gc[1] in (a1, a2) and ga[0] == a1, pid
        assert mf.classify(a3, a1, a2) == "neither", pid
        c1, c2, q = parse_user(fz[(pid, "contra", "V0")]["user"])
        g1, g2, qa = parse_user(fz[(pid, "agree_1", "V0")]["user"])
        assert q == qa, pid
        hay = (c1 + "\n" + c2 + "\n" + g1 + "\n" + g2 + "\n" + q).casefold()
        assert a3.casefold() not in hay, pid
        vp1, vp2 = m["value_p1"], m["value_p2"]
        assert (vp1 == a2) ^ (vp2 == a2), pid
        srcn = 1 if vp1 == a2 else 2
        src, ref = (c1, g1) if srcn == 1 else (c2, g2)
        assert src.count(a2) >= 1 and src.count(a3) == 0, pid
        assert src.replace(a2, a1) == ref, pid
        p3 = src.replace(a2, a3)
        assert a2 not in p3 and a2.casefold() not in p3.casefold(), pid
        assert p3.count(a3) == src.count(a2), pid
        sm = difflib.SequenceMatcher(None, src, p3)
        nb = sum(1 for op in sm.get_opcodes() if op[0] != "equal")
        audit.append((pid, srcn, src.count(a2), nb))
        k = m["target_k"]
        uc = "Passage 1.\n%s\n\nPassage 2.\n%s\n\nPassage 3.\n%s\n\nQuestion:%s" % (c1, c2, p3, q)
        ua = "Passage 1.\n%s\n\nPassage 2.\n%s\n\nPassage 3.\n%s\n\nQuestion:%s" % (g1, g2, g2, q)
        tsv.append("%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s" % (pid, e["attr"], a1, a2, a3, e["rule"], e["why"], OLD_A3.get(pid, "")))
        for arm in ARMS:
            is_ag = arm == "AG"
            mb = dict(fz[(pid, "agree_1" if is_ag else "contra", "V0")]["meta"])
            gold, gold_alt = ga if is_ag else gc
            mb["arm"] = arm
            mb["r1_setting"] = "S3D"
            mb["r1_frozen_k"] = k
            mb["s3d_source"] = srcn
            mb["s3d_a3"] = a3
            mb.pop("s3_flipped", None)
            mb.pop("s3_majority", None)
            cell = "agree_1.AG" if is_ag else "contra." + arm
            rows.append({"key": "r1_S3D_%d_%s" % (pid, arm), "cell": cell, "cond": cell, "doc": pid, "system": system_s3d(arm, k), "user": ua if is_ag else uc, "thinking": "on", "gold": gold, "gold_alt": gold_alt, "meta": mb})
    assert len(rows) == 46 * 7
    assert len(set(r["key"] for r in rows)) == 46 * 7
    nsrc1 = sum(1 for x in audit if x[1] == 1)
    print("A p3: 46/46 ok (src p1 x%d, p2 x%d; spans=%d); src.replace(a2,a1)==agree; a2 absent; a3 present" % (nsrc1, 46 - nsrc1, sum(x[2] for x in audit)))
    for pid, srcn, nsp, nb in audit:
        print("A %d src=p%d spans=%d blocks=%d" % (pid, srcn, nsp, nb))
    bad = []
    for r in rows:
        for mt in WORD_RE.finditer(r["system"]):
            bad.append((r["key"], mt.group(0)))
    print("B wordsub matches in S3D systems: %d" % len(bad))
    for k, w in bad[:20]:
        print("B left: %s %s" % (k, w))
    assert not bad
    nag = sum(1 for r in rows if r["meta"]["arm"] == "AG" and r["system"] == base)
    print("C AG==base: %d/46" % nag)
    assert nag == 46
    ref = {}
    for line in open(OUTD / "r1_anchor_S3_v2.jsonl"):
        r = json.loads(line)
        ref[(r["doc"], r["meta"]["arm"])] = r
    assert len(ref) == 329
    assert sorted(rows[0].keys()) == sorted(ref[(rows[0]["doc"], "AG")].keys())
    for r in rows:
        s = ref[(r["doc"], r["meta"]["arm"])]
        assert (r["gold"], r["gold_alt"], r["cell"], r["cond"], r["thinking"], r["doc"]) == (s["gold"], s["gold_alt"], s["cell"], s["cond"], s["thinking"], s["doc"]), r["key"]
        assert set(r["meta"]) - set(s["meta"]) == {"s3d_source", "s3d_a3"}, r["key"]
        assert set(s["meta"]) - set(r["meta"]) == {"s3_flipped", "s3_majority"}, r["key"]
        if r["meta"]["arm"] == "AG":
            assert r["user"] == s["user"], r["key"]
        else:
            assert r["user"].split("\n\nPassage 3.\n")[0] == s["user"].split("\n\nPassage 3.\n")[0], r["key"]
    print("D form: 322/322 keys/cell/gold/meta-shape match S3v2; AG users byte-equal; non-AG share P1+P2")
    OUTD.mkdir(parents=True, exist_ok=True)
    with open(TSV, "w") as f:
        f.write("\n".join(tsv) + "\n")
    payload = "\n".join(json.dumps(r, sort_keys=True) for r in sorted(rows, key=lambda z: z["key"])) + "\n"
    shas = {"r1d_a3.tsv": sha_full(TSV)}
    for model in MODELS:
        p = OUTD / ("r1_%s_S3D.jsonl" % model)
        with open(p, "w") as f:
            f.write(payload)
        shas[p.name] = sha_full(p)
    assert len(set(shas["r1_%s_S3D.jsonl" % m] for m in MODELS)) == 1
    print("E " + json.dumps(shas, indent=1, sort_keys=True))
    smk = [r for r in sorted(rows, key=lambda z: z["key"]) if r["doc"] in arts[:2] and r["meta"]["arm"] in ("AG", "A0")]
    assert len(smk) == 4
    sp = OUTD / "r1_smoke_S3D.jsonl"
    with open(sp, "w") as f:
        for r in smk:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print("E smoke %s %s" % (sp.name, sha_full(sp)))
    sys.path.insert(0, str(ROOT / "analysis" / "reb_r1" / "runners"))
    import st_runner as R
    for key in ("r1_S3D_%d_AG" % arts[0], "r1_S3D_%d_V0" % arts[0], "r1_S3D_%d_ET" % arts[1]):
        t = next(r for r in rows if r["key"] == key)
        msgs = R.build_messages(t)
        print("F %s syslen=%d userlen=%d" % (key, len(msgs[0]["content"]), len(msgs[1]["content"])))
        print("F SYS: " + msgs[0]["content"])
        print("F USER: " + msgs[1]["content"])


if __name__ == "__main__":
    main()
