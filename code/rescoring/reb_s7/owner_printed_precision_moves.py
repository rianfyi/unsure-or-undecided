"""Owner printed-precision moves: every implementation-B cell whose point or interval
moves at its printed precision after re-scoring, with an identical implementation-A partner.
Verbatim copy of the inline command that wrote analysis/reb_s7/owner_printed_precision_moves.csv;
run from analysis/reb_s7.
"""
import csv, collections
A=list(csv.DictReader(open('regrade_A/cells_A.csv')))+list(csv.DictReader(open('regrade_A/cells_A2.csv')))
B=list(csv.DictReader(open('regrade_B/cells_B.csv')))
MN={'20b':'gpt_oss_20b','120b':'gpt_oss_120b','qwen':'qwen3.8_27b','olmo':'olmo_3_7b_think'}
def f(x):
    try: return float(x)
    except: return None
def dec(p):
    p=p.strip(); return len(p.split('.')[1]) if '.' in p else 0
Aidx=collections.defaultdict(list)
for a in A: Aidx[MN.get(a['model'],a['model'])].append(a)
out=[]
for b in B:
    if b['display']=='MIX': continue
    s,g=f(b['stored']),f(b['regraded'])
    if s is None or g is None or not b['printed'].strip(): continue
    d=dec(b['printed'])
    pt = round(s,d)!=round(g,d)
    ci = any(f(b[k1]) is not None and f(b[k2]) is not None and round(f(b[k1]),d)!=round(f(b[k2]),d) for k1,k2 in (('stored_lo','regraded_lo'),('stored_hi','regraded_hi')))
    if not (pt or ci): continue
    partner=[a for a in Aidx[b['model']] if f(a['stored']) is not None and f(a['regraded']) is not None and abs(f(a['stored'])-s)<1e-6 and abs(f(a['regraded'])-g)<1e-6]
    out.append(dict(key=b['key'],printed=b['printed'],stored=round(s,6),regraded=round(g,6),regraded_lo=b['regraded_lo'],regraded_hi=b['regraded_hi'],changed_flag=b['changed'],point_moves=int(pt),interval_moves=int(ci),A_partner=(partner[0]['key'] if partner else 'NONE')))
w=csv.DictWriter(open('owner_printed_precision_moves.csv','w'),fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print(len(out), 'cells; flag0:', sum(1 for o in out if o['changed_flag']=='0'), '; no A partner:', [o['key'] for o in out if o['A_partner']=='NONE'])
print(collections.Counter(o['key'].split('|')[0] for o in out if o['changed_flag']=='0'))
for o in out:
    if o['changed_flag']=='0' and not o['key'].startswith('F7'): print(o['key'], o['printed'], o['stored'], '->', o['regraded'], o['regraded_lo'][:6], o['regraded_hi'][:6])
