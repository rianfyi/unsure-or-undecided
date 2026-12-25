"""v19i: restyle appendix tables to >= 7.5 pt without shading; add the Study 1 permission / directive
simultaneous row (m = 10) computed from analysis/w229 keys (effect D_P mean, sd, n)."""
import re, json, math
from scipy import stats
SEC = '/path/to/repo/analysis/v19i/sec/'
A = '/path/to/repo/analysis/'


def rw(name, fn):
    s = open(SEC + name).read()
    s2 = fn(s)
    open(SEC + name, 'w').write(s2)
    print('restyled', name, len(s), '->', len(s2))


def base(s):
    s = s.replace('\\scriptsize', '\\tabfont')
    return s


# ---- Study 1 table: no shading, narrower label column, compact intervals, simultaneous row for permission / directive
W229 = {'Qwen INT4': ('w229/qwen/keys_A.json', ''), 'gpt-oss-20b': ('w229/gptoss20b/keys_A_r.json', ''),
        'Nemotron': ('w229/nemo30b/keys_A_r.json', ''), 'Olmo-32B': ('w229/olmo32t/keys_A.json', ''),
        'K2-7B': ('w229/k2h7b/keys_A.json', 'res.all.')}
COLS = ['Qwen INT4', 'Qwen bf16', 'gpt-oss-20b', 'Nemotron', 'Olmo-32B', 'K2-7B']


def simrow(corpus):
    top = {'constructed': 'arbc', 'wikipedia': 'arbn_two'}[corpus]
    cells = []
    for c in COLS:
        if c not in W229:
            cells.append('---')
            continue
        f, pre = W229[c]
        d = json.load(open(A + f))[top]
        eff = d['res']['all']['effect_D_P'] if pre else d['effect']['D_P']
        n, mu, sd = eff['n'], eff['mean'], eff['sd']
        se = sd / math.sqrt(n)
        t95 = stats.t.ppf(0.975, n - 1)
        assert abs(mu - t95 * se - eff['ci95_lo']) < 1e-9 and abs(mu + t95 * se - eff['ci95_hi']) < 1e-9
        ts = stats.t.ppf(1 - 0.025 / 10, n - 1)
        cells.append('sim [%.2f,%.2f]' % (math.exp(mu - ts * se), math.exp(mu + ts * se)))
    return '\\quad simultaneous (10 reads) & ' + ' & '.join(cells) + ' \\\\'


def study1(s):
    s = base(s)
    s = re.sub(r'\\cellcolor\{[^}]*\}', '', s)
    s = s.replace('Shading grows with the ratio.', 'Below each permission~/~directive row: Bonferroni simultaneous 95\\% interval over the ten permission-run reads.')
    s = s.replace('\\begin{tabular}{@{}l*{6}{c}@{}}', '\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.2\\linewidth}*{6}{c}@{}}')
    s = re.sub(r'\[(\d+\.\d+), (\d+\.\d+)\]', r'[\1,\2]', s)
    lines = s.split('\n')
    out = []
    seen = 0
    for ln in lines:
        out.append(ln)
        if ln.startswith('permission / directive$^{\\dagger}$'):
            out.append(simrow('constructed' if seen == 0 else 'wikipedia'))
            seen += 1
    assert seen == 2
    return '\n'.join(out)


rw('tab_app_study1.tex', study1)


# ---- per-article table: no shading; values below 1 in italics
def articles(s):
    s = base(s)
    s = re.sub(r'\\cellcolor\{red![0-9]+\}([0-9.]+)', r'\\textit{\1}', s)
    s = re.sub(r'\\cellcolor\{blue![0-9]+\}', '', s)
    s = s.replace('Blue: conflicting costs more; red: costs less.', 'Italic: the conflicting version costs less than its agreeing controls.')
    return s


rw('tab_app_articles.tex', articles)


def compact(s):
    s = base(s)
    return re.sub(r'\[(\$?-?\$?\d+\.\d+), (\$?-?\$?\d+\.\d+)\]', r'[\1,\2]', s)


for name in ('tab_app_study2.tex', 'tab_app_resolv.tex', 'tab_app_qd.tex', 'tab_app_split.tex', 'tab_app_instructions.tex'):
    rw(name, compact)
