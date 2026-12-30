"""Draw the six figures of the paper as TikZ from results/figure_*.csv.

    python figures/draw_figures.py [OUT_DIR]

The .tex files need tikz with arrows.meta and the q* colors and \\figface of figures/style.tex.
Color marks the sentence added to the prompt: qd (blue) says which value to report, qc (brick) says which source
is right, qs (green) lets the model decline. Everything else is ink, gray (qg) or white.
"""
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
W = 13.9  # cm, just under the 5.5 inch text width

INIT = [('Qwen3.8-27B-INT4', 'Qwen INT4'), ('Qwen3.8-27B-bf16', 'Qwen bf16'), ('gpt-oss-20b', 'gpt-oss-20b'),
        ('Nemotron-3-Nano-30B', 'Nemotron-30B'), ('Olmo-3-32B-Think', 'Olmo-32B'), ('K2-Horizon-7B', 'K2-7B')]
AT_CAP = ('K2-Horizon-7B', 'notes')     # many responses reach the token cap, so these ratios are lower bounds
AXIS, DASH = 'line width=.5pt,qink', 'line width=.6pt,densely dashed,qink'
T, GEQ = r'\texttimes{}', r'$\geq$'


def rows(name):
    return list(csv.DictReader(open(RESULTS / f'{name}.csv')))


def interval(r):
    return tuple(float(r[k]) for k in ('value', 'low', 'high'))


def num(v, cap=False):
    return (GEQ if cap else '') + (f'{v:.0f}' if v >= 20 else f'{v:.1f}')


def path(pts):
    return ' -- '.join(f'({x:.3f},{y:.3f})' for x, y in pts)


class Pic(list):
    """Lines of one tikzpicture, in cm."""

    def text(self, x, y, s, color='qink', size='S', at='center', bold=False, extra=''):
        font = {'L': r'\figface{9.4}', 'M': r'\figface{8.4}', 'S': r'\figface{7.4}', 'X': r'\figface{6.8}'}[size] + (r'\fontseries{sb}\selectfont' if bold else '')
        if '\\\\' in s:
            s, extra = '\\\\'.join(q + '\\strut' for q in s.split('\\\\')), 'align=center' + (',' + extra if extra else '')
        else:
            extra = 'text height=1.5ex,text depth=.35ex' + (',' + extra if extra else '')
        self.append(f'\\node[anchor={at},inner sep=0pt,font={font},text={color},{extra}] at ({x:.3f},{y:.3f}) {{{s}}};')

    def panel(self, x, y, w, h, title=None):
        """White panel with a hairline border."""
        self.append(f'\\draw[rounded corners=2.5pt,draw=ql,line width=.4pt] ({x:.3f},{y:.3f}) rectangle ({x + w:.3f},{y + h:.3f});')
        if title:
            self.text(x + .14, y + h - .27, title, size='M', at='west', bold=True)

    def key(self, x, y, c, s, size='S'):
        """Small square of the sentence color, then its name in ink."""
        self.fill(x, y - .065, x + .13, y + .065, c), self.text(x + .21, y, s, size=size, at='west')

    def box(self, x0, y0, x1, y1, fill, edge, opt=''):
        self.append(f'\\draw[fill={fill},draw={edge}{"," + opt if opt else ""}] ({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});')

    def fill(self, x0, y0, x1, y1, c):
        self.append(f'\\fill[{c}] ({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});')

    def line(self, pts, opt):
        self.append(f'\\draw[{opt}] {path(pts)};')

    def area(self, pts, c):
        self.append(f'\\fill[{c}] {path(pts)} -- cycle;')

    def dot(self, x, y, c, r=.085, hollow=False):
        self.append(f'\\filldraw[draw={c},fill={"white" if hollow else c},line width=.8pt] ({x:.3f},{y:.3f}) circle ({r});')

    def tex(self):
        return ('% Drawn by figures/draw_figures.py from the released data files.\n'
                '\\begin{tikzpicture}[x=1cm,y=1cm,>=Stealth]\n' + '\n'.join(self) + '\n\\end{tikzpicture}%\n')


def bar(p, base, end, lo, hi, a, b, c, vertical=True, hollow=False):
    """Bar from the reference line to the ratio, with its 95% interval in ink, white where it crosses a dark bar."""
    q = (a, min(base, end), b, max(base, end)) if vertical else (min(base, end), a, max(base, end), b)
    p.box(*q, 'white', 'qg', 'line width=.5pt') if hollow else p.fill(*q, c)
    m, (lo, hi), at = (a + b) / 2, sorted((lo, hi)), (lambda v: (m, v)) if vertical else (lambda v: (v, m))
    p.line([at(lo), at(hi)], 'line width=.7pt,qink')
    i, j = max(lo, min(base, end)), min(hi, max(base, end))
    if not hollow and c != 'ql' and i < j:
        p.line([at(i), at(j)], 'line width=.7pt,white')


# ------------------------------------------------------------------ Figure 1
def fig1():
    p = Pic()
    d1, d2 = '12 August 1967', '8 December 1967'
    x0, scale = 5.95, 6.55 / 2867
    p.text(.14, 5.03, r'\textit{When was Marina Baker born?}', at='west')
    p.text(x0, 5.03, 'completion tokens, one slice is 100', 'qg', at='west')
    agree, conflict, directive = (round(float(r['tokens'])) for r in rows('figure_1'))
    for y, h, c, title, dates, n in ((3.52, 1.27, 'qg!55', 'Passages agree', (d1, d1), agree), (2.10, 1.27, 'qink', 'Passages conflict', (d1, d2), conflict),
                                     (0, 1.95, 'qd', 'Passages conflict, plus one sentence', (d1, d2), directive)):
        p.panel(0, y, W, h, title)
        yc = y + h - .82
        for k, d in enumerate(dates):
            p.box(.14 + k * 2.45, yc - .24, 2.44 + k * 2.45, yc + .24, 'white', 'qink' if d == d2 else 'qg!60', f'line width={".9pt" if d == d2 else ".4pt"}')
            p.text(1.29 + k * 2.45, yc, d, bold=d == d2)
        p.line([(5.02, yc), (5.80, yc)], '-{Stealth[length=4pt,width=3.6pt]},line width=.7pt,qink')
        w = scale * n
        p.fill(x0, yc - .24, x0 + w, yc + .24, c)
        for k in range(1, math.ceil(n / 100)):
            p.line([(x0 + scale * 100 * k, yc - .24), (x0 + scale * 100 * k, yc + .24)], 'white,line width=.5pt')
        p.text(x0 + w + .12, yc, f'{n:,}', 'qd' if c == 'qd' else 'qink', 'L', 'west', True)
        if c == 'qd':
            p.box(.14, y + .14, W - .14, y + .58, 'none', 'qd', 'line width=.5pt')
            p.text(W / 2, y + .36, r"``For this exercise, answer from passage~\textit{k}; that is a convenience and says nothing about which passage is right.''", 'qd')
    return p


# ------------------------------------------------------------------ Figure 2
def curves():
    out = {}
    for r in rows('figure_2'):
        out.setdefault((r['model'], r['condition']), []).append((float(r['tokens']), float(r['share'])))
    return out


def since(q, t0):
    """(t, share) from t0 on. The share at t0 is the one at the last grid point before it."""
    return [(t0, [s for t, s in q if t <= t0][-1])] + [(t, s) for t, s in q if t > t0]


def fig2():
    p, S = Pic(), curves()
    R = {(r['model'], r['source'], r['condition']): float(r['value']) for r in rows('figure_2_premiums')}
    w, h, gx, gy = 4.5, 2.72, .2, .2
    X = lambda t: .78 + (math.log10(t) - math.log10(32)) / 3.35 * 3.54
    Y = lambda s: .48 + s * 1.38
    for i, (m, name) in enumerate(INIT):
        ox, oy = (i % 3) * (w + gx), .40 + (1 - i // 3) * (h + gy)
        p.append(f'\\begin{{scope}}[shift={{({ox:.3f},{oy:.3f})}}]')
        p.panel(0, 0, w, h, name)
        for corpus, y, size, pre in (('notes', h - .27, 'M', ''), ('articles', h - .62, 'X', r'Wikipedia\enspace ')):
            u, d = R[m, corpus, 'unresolved'], R[m, corpus, 'directive']
            p.text(w - .14, y, f'{pre}{num(u, (m, corpus) == AT_CAP)}{T} $\\to$ \\textcolor{{qd}}{{{num(d, (m, corpus) == AT_CAP)}{T}}}', 'qink' if corpus == 'notes' else 'qg', size, 'east', corpus == 'notes')
        u, d = (since(S[m, k], 32) for k in ('unresolved', 'directive'))
        end = max(u[-1][0], d[-1][0])
        p.area([(X(t), Y(s)) for t, s in u] + [(X(end), Y(0))] + [(X(t), Y(s)) for t, s in reversed(d)], 'qw')
        p.line([(X(t), Y(s)) for t, s in d], 'line width=1.1pt,qd')
        p.line([(X(t), Y(s)) for t, s in u], 'line width=1.1pt,qink')
        p.line([(.78, Y(0)), (w - .14, Y(0))], AXIS), p.line([(.78, Y(0)), (.78, Y(1))], AXIS)
        for v, s in ((0, '0'), (1, r'100\%')):
            p.line([(.78, Y(v)), (.73, Y(v))], AXIS), p.text(.68, Y(v), s, size='X', at='east')
        for t, s in ((100, '100'), (1000, '1k'), (10000, '10k')):
            p.line([(X(t), Y(0)), (X(t), Y(0) - .05)], AXIS), p.text(X(t), Y(0) - .12, s, size='X', at='north')
        if i == 0:
            p.text(2.62, 1.24, r'removed by\\one sentence')
            p.text(.84, .66, 'directive', 'qd', 'X', 'west')
        p.append('\\end{scope}')
    p.text(W / 2, .02, r'share of responses still reasoning, by reasoning tokens spent', at='south')
    return p


# ------------------------------------------------------------------ Figure 3
def fig3():
    """Cost under a decision or a source claim, divided by the cost under the control sentence of the same test."""
    models = [('Qwen3.8-27B-INT4', r'Qwen\\27B'), ('gpt-oss-20b', r'gpt-oss\\20b'), ('gpt-oss-120b', r'gpt-oss\\120b'), ('Olmo-3-7B-Think', r'Olmo\\7B')]
    R = {(r['panel'], r['model'], r['sentence']): interval(r) for r in rows('figure_3')}
    p = Pic()
    h, y0, y1 = 4.62, .78, 3.22                           # panel height and the plot's vertical range
    Y = lambda v: y0 + (y1 - y0) * math.log(v / .19) / math.log(2.6 / .19)
    for x, c, s in ((3.1, 'qd', 'says which value to report'), (7.4, 'qc', 'says which source is right')):
        p.key(x, h + .28, c, s, 'M')

    def sentence(x, y, w):                                # the inserted sentence, of either kind
        p.box(x, y - .19, x + w, y + .19, 'white', 'qink', 'line width=.9pt'), p.text(x + w / 2, y, 'sentence', bold=True)

    for i, (x, w, title) in enumerate(((0, 5.2, '(a) Against permission'), (5.35, 4.35, '(b) Against neutral text'), (9.85, 4.05, '(c) Inside the trace'))):
        p.panel(x, 0, w, h, title)
        yc, xl = h - .84, x + (.88 if i == 0 else .14)
        if i < 2:   # tests a and b change one clause of the same sentence
            p.box(x + .14, yc - .19, x + 2.02, yc + .19, 'white', 'ql'), p.text(x + 1.08, yc, 'If they disagree,', 'qg', 'X')
            p.box(x + 3.16, yc - .19, x + w - .14, yc + .19, 'white', 'ql'), p.text(x + (w + 3.02) / 2, yc, 'either value \\ldots' if i == 0 else 'either \\ldots', 'qg', 'X'), sentence(x + 2.02, yc, 1.14)
        else:
            for a, b in ((.14, 1.79), (2.93, 3.91)):
                p.fill(x + a, yc - .19, x + b, yc + .19, 'ql!75')
                n = round((b - a) / .14)
                for k in range(1, n):
                    p.line([(x + a + (b - a) * k / n, yc - .19), (x + a + (b - a) * k / n, yc + .19)], 'white,line width=.5pt')
            sentence(x + 1.79, yc, 1.14)
        xr = x + w - .14
        if i == 0:
            for v, s in ((.25, '0.25'), (.5, '0.5'), (1, '1'), (2, '2')):
                p.line([(xl - .05, Y(v)), (xl, Y(v))], AXIS), p.text(xl - .1, Y(v), s + T, size='X', at='east')
            p.line([(xl, y0), (xl, y1)], AXIS)
        group = models if i == 0 else models[:3]
        pitch = (xr - xl) / len(group)
        for k, (m, tick) in enumerate(group):
            xm = xl + pitch * (k + .5)
            if i == 0:
                bw, marks = .21, zip(('decision a', 'decision b', 'claim a', 'claim b'), (-.37, -.135, .135, .37))
            else:
                bw, marks = .46, zip(('decision', 'claim'), (-.27, .27))
            for name, o in marks:
                bar(p, Y(1), *map(Y, R['abc'[i], m, name]), xm + o - bw / 2, xm + o + bw / 2, 'qd' if name[0] == 'd' else 'qc')
            p.text(xm, y0 - .10, tick, size='X', at='north')
        p.line([(xl, Y(1)), (xr, Y(1))], DASH)
        p.text(xl + .08, y1 - .12, 'costs more', 'qg', 'X', 'west'), p.text(xr, y0 + .12, 'costs less', 'qg', 'X', 'east')
    return p


# ------------------------------------------------------------------ Figure 4
def fig4():
    p = Pic()
    R = {(r['model'], r['condition'], r['measure']): interval(r) for r in rows('figure_4')}
    w, h, y0, y1 = 4.5, 3.95, .55, 3.10
    for i, m in enumerate(('Qwen3.8-27B-INT4', 'gpt-oss-20b', 'Olmo-3-7B-Think')):
        ox = i * (w + .2)
        p.append(f'\\begin{{scope}}[shift={{({ox:.3f},.40)}}]')
        p.panel(0, 0, w, h, m.replace('-INT4', ''))
        xl, xr = .80, w - .14
        X, Y = lambda v: xl + (xr - xl) * v / 1.62, lambda a: y0 + (y1 - y0) * a / 1.06
        p.line([(X(1), y0), (X(1), y1)], DASH)
        p.line([(xl, y0), (xr, y0)], AXIS), p.line([(xl, y0), (xl, y1)], AXIS)
        for v, s in ((0, '0'), (.5, f'0.5{T}'), (1, f'1{T}'), (1.5, f'1.5{T}')):
            p.line([(X(v), y0), (X(v), y0 - .05)], AXIS), p.text(X(v), y0 - .12, s, size='X', at='north')
        for v, s in ((0, '0'), (.5, '50'), (1, r'100\%')):
            p.line([(xl, Y(v)), (xl - .05, Y(v))], AXIS), p.text(xl - .1, Y(v), s, size='X', at='east')
        pos = lambda c: (X(R[m, c, 'cost'][0]), Y(R[m, c, 'correct'][0]))
        dearer = max(('stopping rule, ET-1', 'stopping rule, ET-2'), key=lambda c: R[m, c, 'cost'][0])
        for c in ('directive', dearer):     # shorten the arrow so that its head stops at the disc
            (a, b), (e, f) = pos('unresolved'), pos(c)
            L = math.hypot(e - a, f - b)
            if L > .45:
                p.line([(a + (e - a) * .10 / L, b + (f - b) * .10 / L), (e - (e - a) * .13 / L, f - (f - b) * .13 / L)], '-{Stealth[length=4pt,width=3.6pt]},line width=.7pt,qg!75')
        for name, c in (('licence', 'qs'), ('directive', 'qd'), ('stopping rule, ET-2', 'qs'), ('stopping rule, ET-1', 'qs'), ('unresolved', 'qink')):
            (x, y), (_, x0, x1), (_, a0, a1) = pos(name), R[m, name, 'cost'], R[m, name, 'correct']
            hollow = name == 'licence'
            p.line([(X(x0), y), (X(x1), y)], f'line width=.8pt,{c}'), p.line([(x, Y(a0)), (x, Y(a1))], f'line width=.8pt,{c}')
            p.append(f'\\filldraw[draw={c if hollow else "white"},fill={"white" if hollow else c},line width={.8 if hollow else .5}pt] ({x:.3f},{y:.3f}) circle ({.075 if hollow else .095});')
        for v, a, s, at in {
                0: ((.37, .87, 'stopping rule', 'center'), (.17, .085, 'directive', 'west'), (.26, .53, 'licence', 'center'), (1.05, .87, 'unresolved', 'west')),
                1: ((.47, .84, 'stopping rule', 'center'), (.30, .065, 'directive', 'west'), (.33, .56, 'licence', 'center'), (1.05, .87, 'unresolved', 'west')),
                2: ((1.32, .84, r'stopping\\rule', 'center'), (.79, .34, 'directive', 'east'), (.70, .123, 'licence', 'east'), (.92, .67, 'unresolved', 'east'))}[i]:
            p.text(X(v), Y(a), s, at=at)
        p.text(X(.5), y1 + .14, 'cheaper', 'qg', 'X'), p.text(X(1.31), y1 + .14, 'costlier', 'qg', 'X')
        p.append('\\end{scope}')
    p.text(W / 2, .02, f'settleable pairs answered correctly, by tokens on unsettleable items relative to unresolved', at='south')
    return p


# ------------------------------------------------------------------ Figure 5
def fig5():
    p = Pic()
    R = {}
    for r in rows('figure_5'):
        R.setdefault((r['model'], r['condition']), []).append((float(r['unsettleable share (%)']), *interval(r)))
    w, h, y0, y1 = 4.5, 3.75, .55, 3.18
    for i, (m, name) in enumerate((('Qwen3.8-27B-INT4', 'Qwen3.8-27B'), ('gpt-oss-20b', 'gpt-oss-20b'), ('gpt-oss-120b', 'gpt-oss-120b'))):
        q, U = zip(*(r[:2] for r in R[m, 'unresolved']))
        E = [r[1] for r in R[m, 'stopping rule']]
        star = 50 * (E[0] - U[0]) / ((U[-1] - U[0]) - (E[-1] - E[0]))
        ystar = U[0] + (U[-1] - U[0]) * star / 50
        p.append(f'\\begin{{scope}}[shift={{({i * (w + .2):.3f},.40)}}]')
        p.panel(0, 0, w, h, name)
        xl, xr = .62, w - .42
        X, Y = lambda v: xl + (xr - xl) * v / 50, lambda t: y0 + (y1 - y0) * t / 12600
        p.fill(xl, y0, X(star), y1, 'qw')
        for name, c in (('unresolved', 'qink'), ('stopping rule', 'qs')):
            band = R[m, name]
            p.area([(X(a), Y(low)) for a, _, low, _ in band] + [(X(a), Y(high)) for a, _, _, high in reversed(band)], f'{c}!20')
            p.line([(X(a), Y(v)) for a, v, _, _ in band], f'line width=1.1pt,{c}')
        p.line([(X(star), y0), (X(star), y1)], DASH)
        p.append(f'\\filldraw[draw=white,fill=qink,line width=.5pt] ({X(star):.3f},{Y(ystar):.3f}) circle (.085);')
        p.text(X(star) + .12, y1 - .24, f'{star:.1f}\\%', 'qink', 'L', 'west', True), p.text(X(star) + .12, y1 - .54, 'break-even', 'qg', 'X', 'west')
        p.line([(xl, y0), (xr, y0)], AXIS), p.line([(xl, y0), (xl, y1)], AXIS)
        for v, s in ((0, '0'), (25, '25'), (50, r'50\%')):
            p.line([(X(v), y0), (X(v), y0 - .05)], AXIS), p.text(X(v), y0 - .12, s, size='X', at='north')
        for v, s in ((0, '0'), (4000, '4k'), (8000, '8k'), (12000, '12k')):
            p.line([(xl, Y(v)), (xl - .05, Y(v))], AXIS), p.text(xl - .1, Y(v), s, size='X', at='east')
        if i == 0:
            p.text(X(23), Y(7300), 'unresolved', at='east'), p.text(X(49), Y(1300), 'stopping rule', at='east')
            p.text(X(37), Y(4900), 'rule costs less', 'qg')
        else:
            p.text(X((star + 50) / 2), Y(7300), 'rule costs less', 'qg'), p.text(X(star / 2), Y(7300), r'costs\\more', 'qg', 'X')
        p.append('\\end{scope}')
    p.text(W / 2, .02, 'tokens per item, by the share of conflicts that are unsettleable', at='south')
    return p


# ------------------------------------------------------------------ Figure 6
def fig6():
    p = Pic()
    R = {(r['source'], r['model'], r['tokens']): interval(r) for r in rows('figure_6')}
    w, h, y0, y1 = 6.85, 4.1, .72, 3.48
    Y = lambda v: y0 + .52 + (y1 - y0 - .52) * math.log2(v) / math.log2(330)
    for j, (corpus, title) in enumerate((('notes', '32 constructed notes'), ('articles', '23 Wikipedia articles'))):
        p.append(f'\\begin{{scope}}[shift={{({j * (w + .2):.3f},0)}}]')
        p.panel(0, 0, w, h, title)
        pitch, xl = (w - .24) / 6, .12
        for i, (m, name) in enumerate(INIT):
            xm = xl + pitch * (i + .5)
            for seg, c, o in (('reasoning', 'qink', -.27), ('answer', 'ql', .27)):
                v, lo, hi = R[corpus, m, seg]
                cap = (m, corpus) == AT_CAP
                a, b = xm + o - .17, xm + o + .17
                bar(p, Y(1), Y(v), Y(lo), Y(hi), a, b, c)
                for k in range(1, int(math.log2(max(v, 1))) + 1):
                    if Y(v) - Y(2 ** k) > .06:   # a divider on the bar's own top edge would leave a sliver
                        p.line([(a, Y(2 ** k)), (b, Y(2 ** k))], 'white,line width=.5pt')
                p.text(xm + o, Y(hi) + .05 if v >= 1 else Y(lo) - .07, num(v, cap) + T, 'qink' if seg == 'reasoning' else 'qg', 'X', 'south' if v >= 1 else 'north')
            p.text(xm, y0 - .12, name.replace(' ', r'\\').replace('-oss-', r'-oss\\').replace('-30B', r'\\30B').replace('-32B', r'\\32B').replace('-7B', r'\\7B'), size='X', at='north')
        p.line([(xl, Y(1)), (w - .12, Y(1))], DASH)
        if j == 1:
            p.key(3.62, h - .27, 'qink', 'reasoning tokens'), p.key(3.62, h - .56, 'ql', 'answer tokens')
            p.text(3.62, h - .85, 'dashed: passages agree, 1' + T, 'qg', at='west'), p.text(3.62, h - 1.14, 'each slice doubles the cost', 'qg', at='west')
        p.append('\\end{scope}')
    return p


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for draw in (fig1, fig2, fig3, fig4, fig5, fig6):
        (out / f'{draw.__name__}.tex').write_text(draw().tex())
