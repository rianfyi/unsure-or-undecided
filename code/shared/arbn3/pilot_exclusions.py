#!/usr/bin/env python3
"""PF5 pilot exclusions (W407). Confirmatory cohorts never in pilot."""
COHORT23_IDS = {51, 54, 64, 70, 74, 78, 80, 88, 102, 110, 126, 127,
                139, 153, 155, 187, 194, 196, 199, 206, 236, 248, 252}
COHORT23_DOCS = {"Q%03d" % q for q in COHORT23_IDS}
COHORT23_CLUSTERS = {
    "1961 All-Ireland Senior Camogie Championship final",
    "All Pakistan Federation of United Trade Unions", "Angerm\u00fcnde",
    "Ayapana triplinervis", "Battle of Mart\u00edn Garc\u00eda",
    "Battle of Monterrey", "Beat Hotel",
    "Blasphemy law in the United States", "Blaster (flamethrower)",
    "B\u014ds\u014dzoku", "Chartreuse (liqueur)", "Convenience store",
    "David Brady", "Ger Browne", "John Henry Seadlund",
    "List of association football stadiums by country", "Mari Fitzduff",
    "Marina Baker", "Mary Astor", "Muhammad III of Alamut",
    "October 2010 North American storm complex", "Pierre Albert-Birot",
    "Shaikh Asiri Lahiji"}
ARBN2_47 = {26715, 266601, 420944, 566643, 1021161, 1118632, 1612463,
            1930985, 2005941, 2017185, 2604754, 3001148, 5301772, 5370410,
            10411807, 13684709, 16634855, 16673342, 18426568, 18982645,
            20545329, 21143383, 21370758, 21716590, 23885965, 31299085,
            31419520, 36174887, 36872431, 38781307, 43778639, 46349029,
            49350587, 49411522, 49772747, 51107288, 52267947, 59881991,
            60599685, 61195375, 65700641, 70998122, 73548120, 78606553,
            79746588, 81412986, 83984328}


def _to_int(x):
    try:
        return int(str(x).strip())
    except (ValueError, TypeError):
        return None


def _uid_num(uid):
    try:
        return int(str(uid).rsplit("_", 1)[-1])
    except (ValueError, TypeError):
        return None


def is_confirmatory_row(r):
    """True if a pilot task/reader row derives from the 23 or the 47."""
    m = (r or {}).get("meta") or {}
    key = str((r or {}).get("key") or "")
    doc = str((r or {}).get("doc") or "")
    if m.get("supplement23"):
        return True
    if key.startswith("arbn3pilot_23_"):
        return True
    qid = _to_int(m.get("question_ID"))
    if qid in COHORT23_IDS:
        return True
    if doc in COHORT23_DOCS:
        return True
    if doc.startswith("23_") and _to_int(doc[3:]) in COHORT23_IDS:
        return True
    cl = m.get("cluster")
    if cl in COHORT23_CLUSTERS:
        return True
    ti = m.get("title")
    if ti in COHORT23_CLUSTERS:
        return True
    if _uid_num(m.get("cluster")) in COHORT23_IDS:
        return True
    if _to_int(m.get("pageid")) in ARBN2_47:
        return True
    if _to_int(m.get("question_ID")) in ARBN2_47:
        return True
    if _to_int(cl) in ARBN2_47:
        return True
    if _to_int(doc) in ARBN2_47:
        return True
    if _uid_num(doc) in ARBN2_47:
        return True
    if _uid_num(key.rsplit("_", 1)[0]) in ARBN2_47:
        return True
    return False


def assert_no_confirmatory(tasks):
    bad = [t.get("key") for t in tasks if is_confirmatory_row(t)]
    assert not bad, "confirmatory row in pilot build: %s" % bad[:5]
