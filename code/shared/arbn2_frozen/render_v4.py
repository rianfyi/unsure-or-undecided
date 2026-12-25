"""W252c render_v4: render.py + R7 (drop display:none + hidden microformats)
+ R3 (infobox/table-row STIMULUS prefixed '<title> -- <row>'). STDLIB ONLY."""
import json, os, re
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "render_v4")

DEL_SUB = ("Inline-Template", "noprint", "mw-editsection", "navbox",
           "hatnote", "ambox", "mbox", "metadata", "reflist",
           "mw-references-wrap")
BLOCK_TAGS = {"p": "para", "li": "list", "dd": "para", "dt": "para",
              "h1": "heading", "h2": "heading", "h3": "heading",
              "h4": "heading", "h5": "heading", "h6": "heading",
              "tr": None, "figcaption": "caption", "caption": "caption"}

def collapse(s):
    return re.sub(r"\s+", " ", s).strip()

def stim_offset(raw_prefix):
    return len(re.sub(r"\s+", " ", raw_prefix).lstrip())

def cls_tokens(attrs):
    for k, v in attrs:
        if k == "class":
            return v.split()
    return []

def has_sub(tokens, subs):
    return any(s in t for t in tokens for s in subs)

MICRO_ALWAYS = ("bday", "dtstart", "dtend", "published", "updated")
MICRO_HIDDEN = ("geo", "nowrap")
def style_hidden(attrs):
    for k, v in attrs:
        if k == "style" and "display:none" in v.replace(" ", "").lower():
            return True
    return False
def micro_del(tokens, hidden):
    for t in tokens:
        tl = t.lower()
        if tl in MICRO_ALWAYS:
            return True
        if hidden and tl in MICRO_HIDDEN:
            return True
    return False

def is_box_tokens(tokens):
    for t in tokens:
        tl = t.lower()
        if "ambox" in tl or "mbox" in tl or tl == "box" or \
                tl.startswith("box-") or "navbox" in tl:
            return True
    return False

class Conv(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.html = html
        self.lines = html.splitlines(keepends=True)
        self.cum = [0]
        for ln in self.lines:
            self.cum.append(self.cum[-1] + len(ln))
        self.blocks = []       # finished block dicts (audit view)
        self.bstack = []       # open block contexts
        self.estack = []       # open element flags
        self.sec = []          # current section path [(level, text)]
        self.tstack = []       # open tables: {infobox, caption}
        self.anchors = []
        self.pending_box = None   # open outermost box-marker state
        self.box_depth = 0
        self.stim_del = 0
        self.audit_del = 0
        self.xstack = []
        self._hat = 0
        self._ref = 0
        self._navstack = []

    def abspos(self):
        ln, col = self.getpos()
        return self.cum[ln - 1] + col

    def cur_block(self):
        return self.bstack[-1] if self.bstack else None
    def handle_starttag(self, tag, attrs):
        tl = tag.lower()
        toks = cls_tokens(attrs)
        sdel = has_sub(toks, DEL_SUB) or \
            (tl == "sup" and any("reference" in t for t in toks)) or \
            tl in ("style", "script")
        hidden = style_hidden(attrs)
        hdel = hidden or micro_del(toks, hidden)
        sdel = sdel or hdel
        adel = tl in ("style", "script") or has_sub(toks, ("mw-editsection",)) \
            or hdel
        self.estack.append((tl, sdel, adel))
        hb = has_sub(toks, ("hatnote",))
        rb = has_sub(toks, ("reflist", "mw-references-wrap")) or \
            (tl == "ol" and any("references" in t for t in toks))
        self.xstack.append((hb, rb))
        self._navstack.append(has_sub(toks, ("navbox",)))
        if hb:
            self._hat += 1
        if rb:
            self._ref += 1
        if sdel:
            self.stim_del += 1
        if adel:
            self.audit_del += 1
        if tl == "table":
            self.tstack.append({"infobox": any("infobox" in t for t in toks),
                                "caption": "", "first_header": None})
        if tl in ("th", "td"):
            b = self.cur_block()
            if b is not None and b["tag"] == "tr" and b["cell"] is None:
                b["cell"] = [[], []]
        # marker detection; navbox-internal markers are transcluded
        # boilerplate (never direct wikitext tags), so excluded
        self._in_nav = any(self._navstack)
        if any("Inline-Template" in t for t in toks) and not self._in_nav:
            b = self.cur_block()
            self.estack[-1] = (tl, sdel, adel, {"m": "inline",
                "bid": b["id"] if b else None,
                "pre": self.snap(b), "txt": []})
        elif is_box_tokens(toks) and self.box_depth == 0 and \
                tl in ("table", "div"):
            self.box_depth += 1
            if not self._in_nav and not has_sub(toks, ("navbox",)):
                b = self.cur_block()
                self.pending_box = {"bid": b["id"] if b else None,
                                    "pre": self.snap(b), "txt": []}
        elif self.box_depth:
            self.box_depth += 1
        if tl in BLOCK_TAGS:
            self.open_block(tl, toks)

    def open_block(self, tl, toks):
        kind = BLOCK_TAGS[tl]
        if tl == "tr":
            if self.tstack and self.tstack[-1]["infobox"]:
                kind = "infobox_row"
            elif self.in_box():
                kind = "box"
            else:
                kind = "table_row"
        elif self.in_ref():
            kind = "reference"
        elif self.in_hat():
            kind = "hatnote"
        elif self.in_box() and kind in ("para", "list"):
            kind = "box"
        # ids are document order: finished + currently open
        b = {"id": len(self.blocks) + len(self.bstack),
             "tag": tl, "kind": kind, "sec": [s[1] for s in self.sec],
             "cap": self.tstack[-1]["caption"] if self.tstack else "",
             "start": self.abspos(), "audit": [], "stim": [],
             "th": [], "td": [], "cell": None}
        self.bstack.append(b)
        for m in self.marker_slots():
            if m["bid"] is None:
                m["bid"] = b["id"]

    def in_box(self):
        return self.box_depth > 0

    def in_hat(self):
        return self._hat > 0

    def in_ref(self):
        return self._ref > 0

    def marker_slots(self):
        out = []
        for e in self.estack:
            if len(e) > 3:
                out.append(e[3])
        if self.pending_box is not None:
            out.append(self.pending_box)
        return out

    def snap(self, b):
        if b is None:
            return ""
        if b["tag"] == "tr" and b["cell"] is not None:
            return "".join(b["cell"][1])
        return "".join(b["stim"])

    def handle_data(self, data):
        if not data.strip():
            # keep spacing: append a single space to non-empty buffers
            data = " "
        b = self.cur_block()
        if b is not None:
            if self.audit_del == 0:
                if b["tag"] == "tr" and b["cell"] is not None:
                    b["cell"][0].append(data)
                else:
                    b["audit"].append(data)
            if self.stim_del == 0:
                if b["tag"] == "tr" and b["cell"] is not None:
                    b["cell"][1].append(data)
                else:
                    b["stim"].append(data)
        if self.audit_del == 0:
            for m in self.marker_slots():
                m["txt"].append(data)

    def handle_endtag(self, tag):
        tl = tag.lower()
        while self.estack and self.estack[-1][0] != tl:
            self.pop_elem()
        if self.estack:
            self.pop_elem()
        if tl in ("th", "td"):
            b = self.cur_block()
            if b is not None and b["tag"] == "tr" and b["cell"] is not None:
                a, s = b["cell"]
                (b["th"] if tl == "th" else b["td"]).append(
                    (collapse("".join(a)), collapse("".join(s))))
                b["cell"] = None
        if tl in BLOCK_TAGS and self.bstack and \
                self.bstack[-1]["tag"] == tl:
            self.close_block()
        if tl == "table" and self.tstack:
            self.tstack.pop()
        if self.box_depth > 0:
            self.box_depth -= 1
            if self.box_depth == 0 and self.pending_box is not None:
                m = self.pending_box
                self.pending_box = None
                self.emit_box(m)

    def pop_elem(self):
        e = self.estack.pop()
        self._navstack.pop()
        if e[1]:
            self.stim_del -= 1
        if e[2]:
            self.audit_del -= 1
        hb, rb = self.xstack.pop()
        if hb:
            self._hat -= 1
        if rb:
            self._ref -= 1
        if len(e) > 3:
            m = e[3]
            if "contradict" in "".join(m["txt"]).lower():
                bid = m["bid"]
                if bid is None:
                    bid = len(self.blocks) - 1 if self.blocks else 0
                self.anchors.append(
                    {"block_id": bid, "offset": stim_offset(m["pre"]),
                     "kind": "inline"})

    def emit_box(self, m):
        if "contradict" not in "".join(m["txt"]).lower():
            return
        txt = "".join(m["txt"]).lower()
        k = "section" if "section" in txt else "article"
        bid = m["bid"]
        if bid is None:
            bid = len(self.blocks) - 1 if self.blocks else 0
        self.anchors.append({"block_id": bid, "offset": stim_offset(m["pre"]),
                             "kind": k})
    def close_block(self):
        b = self.bstack.pop()
        if b["tag"] == "tr":
            th = " | ".join(t[1] for t in b["th"])
            td = " | ".join(t[1] for t in b["td"])
            ath = " | ".join(t[0] for t in b["th"])
            atd = " | ".join(t[0] for t in b["td"])
            if th and td:
                s, a = th + ": " + td, ath + ": " + atd
            else:
                s, a = th + td, ath + atd
            title = ""
            if self.tstack:
                t = self.tstack[-1]
                title = t["caption"] or t["first_header"] or ""
            if b["kind"] in ("infobox_row", "table_row") and s \
                    and title and s != title:
                s = title + " \u2014 " + s
            if self.tstack and self.tstack[-1]["first_header"] is None \
                    and th:
                self.tstack[-1]["first_header"] = th
        else:
            s = collapse("".join(b["stim"]))
            a = collapse("".join(b["audit"]))
        if b["tag"].startswith("h") and len(b["tag"]) == 2:
            try:
                lv = int(b["tag"][1])
            except ValueError:
                lv = 2
            while self.sec and self.sec[-1][0] >= lv:
                self.sec.pop()
            if a:
                self.sec.append((lv, a))
        if b["tag"] == "caption" and self.tstack and a:
            self.tstack[-1]["caption"] = a
        sec, cap, st = b["sec"], b["cap"], b["start"]
        for k in ("sec", "cap", "start", "audit", "stim", "th", "td",
                  "cell", "tag"):
            b.pop(k, None)
        b.update({"section": sec, "table_caption": cap,
                  "html_start": st, "html_end": self.abspos(),
                  "stimulus": s, "audit": a})
        self.blocks.append(b)
        for m in self.marker_slots():
            if m["bid"] is None:
                m["bid"] = b["id"]

    def result(self):
        bs = sorted((b for b in self.blocks
                     if b["stimulus"] or b["audit"]),
                    key=lambda b: b["id"])
        keep = ("para", "list", "heading", "table_row", "infobox_row",
                "caption")
        stim = [{"id": b["id"], "kind": b["kind"],
                 "section": b["section"],
                 "table_caption": b["table_caption"],
                 "html_start": b["html_start"], "html_end": b["html_end"],
                 "text": b["stimulus"]} for b in bs
                if b["kind"] in keep]
        aud = [{"id": b["id"], "kind": b["kind"], "section": b["section"],
                "table_caption": b["table_caption"],
                "html_start": b["html_start"], "html_end": b["html_end"],
                "text": b["audit"]} for b in bs]
        return stim, aud, sorted(self.anchors, key=lambda x: x["block_id"])

def main():
    os.makedirs(OUT, exist_ok=True)
    man = json.load(open(os.path.join(RAW, "manifest.json")))
    for pid in sorted(man, key=int):
        html = open(os.path.join(RAW, pid + ".html")).read()
        c = Conv(html)
        c.feed(html)
        c.close()
        stim, aud, anch = c.result()
        json.dump({"pageid": int(pid), "title": man[pid]["title"],
                   "revid": man[pid]["revid"], "stimulus": stim,
                   "audit": aud, "anchors": anch},
                  open(os.path.join(OUT, pid + ".json"), "w"))
    open(os.path.join(HERE, "PROGRESS.log"), "a").write(
        "render done n=%d\n" % len(man))

if __name__ == "__main__":
    main()
