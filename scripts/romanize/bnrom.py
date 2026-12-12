"""Rule-based Bangla -> informal ASCII romanizer with optional stochastic variants.

Canonical mode maps each grapheme to its most frequent informal rendering as
measured on BanglaTLit word alignments (see probes.py). Sampling mode draws
alternatives with probabilities estimated from the same alignments.
Research prototype; heuristics for schwa (inherent vowel) deletion are approximate.
"""
import random, re, unicodedata

CONS = {
 'ক':'k','খ':'kh','গ':'g','ঘ':'gh','ঙ':'ng','চ':'ch','ছ':'ch','জ':'j','ঝ':'jh','ঞ':'n',
 'ট':'t','ঠ':'th','ড':'d','ঢ':'dh','ণ':'n','ত':'t','থ':'th','দ':'d','ধ':'dh','ন':'n',
 'প':'p','ফ':'f','ব':'b','ভ':'v','ম':'m','য':'j','র':'r','ল':'l','শ':'sh','ষ':'s','স':'s',
 'হ':'h','\u09dc':'r','\u09dd':'rh','\u09df':'y','ৎ':'t'}
VSIGN = {'া':'a','ি':'i','ী':'i','ু':'u','ূ':'u','ৃ':'ri','ে':'e','ৈ':'oi','ো':'o','ৌ':'ou'}
VIND = {'অ':'o','আ':'a','ই':'i','ঈ':'i','উ':'u','ঊ':'u','ঋ':'ri','এ':'e','ঐ':'oi','ও':'o','ঔ':'ou'}
HAS = '্'

# Alternatives with probabilities (from BanglaTLit alignment probes, rounded; 'other' mass dropped)
ALT = {
 'ভ':[('v',.88),('bh',.07),('b',.03),('vh',.02)],
 'শ':[('sh',.65),('s',.35)], 'ষ':[('s',.52),('sh',.48)], 'স':[('s',.89),('sh',.11)],
 'ছ':[('ch',.73),('c',.15),('s',.12)], 'চ':[('ch',.80),('c',.20)],
 'থ':[('th',.91),('t',.09)], 'ধ':[('dh',.84),('d',.16)], 'খ':[('kh',.91),('k',.09)],
 'ঘ':[('gh',.89),('g',.11)], 'ঝ':[('jh',.80),('j',.20)], 'ফ':[('f',.71),('ph',.29)],
 'জ':[('j',.87),('g',.10),('z',.03)], 'য':[('j',.98),('z',.02)],
 'INH':[('o',.91),('a',.04),('',.05)],            # medial/initial inherent vowel
 'অ':[('o',.56),('a',.44)], 'এ':[('e',.55),('a',.45)], 'ে':[('e',.92),('a',.06),('ay',.02)],
 'ী':[('i',.88),('ee',.12)], 'ূ':[('u',.99),('oo',.01)], 'ো':[('o',.99),('u',.01)], 'ো$':[('o',.94),('w',.03),('u',.01),('a',.02)],
 'ং':[('ng',.49),('n',.51)], 'ঁ':[('',.87),('n',.13)],
 'ক্ষ':[('kkh',.56),('kh',.40),('kk',.04)], 'জ্ঞ':[('gg',.55),('gy',.45)],
 'চ্ছ':[('cch',.45),('cc',.30),('ss',.25)],   # from যাচ্ছে/হচ্ছে/আছে-type alignments
}

def normalize(w):
    w = unicodedata.normalize('NFC', w)
    return w.replace('\u09a1\u09bc','\u09dc').replace('\u09a2\u09bc','\u09dd').replace('\u09af\u09bc','\u09df').replace('\u200c','').replace('\u200d','')

def syllabify(w):
    """Return list of units: dict(cons=[...], v=vowel-key or 'INH' or None, mods=[...], ind=bool)."""
    w = normalize(w); units=[]; i=0
    while i < len(w):
        ch = w[i]
        if ch in VIND:
            units.append({'cons':[], 'v':ch, 'mods':[], 'ind':True}); i+=1
        elif ch in CONS:
            cl=[ch]; i+=1
            while i+1 < len(w) and w[i]==HAS and w[i+1] in CONS:
                cl.append(w[i+1]); i+=2
            u={'cons':cl,'v':'INH','mods':[],'ind':False}
            if cl==['ৎ']: u['v']=None
            if i < len(w) and w[i]==HAS: u['v']=None; i+=1
            elif i < len(w) and w[i] in VSIGN: u['v']=w[i]; i+=1
            units.append(u)
        elif ch in 'ঁংঃ' and units:
            units[-1]['mods'].append(ch); i+=1
        else:
            units.append({'cons':[], 'v':None, 'mods':[], 'raw':ch}); i+=1
    return units

def pick(key, default, rng):
    if rng is None or key not in ALT: return default
    opts, ps = zip(*ALT[key]); return rng.choices(opts, ps)[0]

def cons_map(c, rng):
    return pick(c, CONS[c], rng)

def cluster(cl, pos, rng):
    s = HAS.join(cl)
    if s in ('ঙ্গ','ঙ্ক'):
        return {'ঙ্গ':'ng','ঙ্ক':'nk'}[s]
    if s in ('ক্ষ','জ্ঞ','চ্ছ'):
        out = pick(s, {'ক্ষ':'kkh','জ্ঞ':'gg','চ্ছ':'cch'}[s], rng)
        if pos == 0: out = {'kkh':'kh','kk':'k','gg':'g','gy':'g','cch':'ch','cc':'c','ss':'s'}.get(out,out)
        return out
    cl = list(cl); out = ''
    if len(cl) > 1 and cl[0]=='র':            # reph
        out += 'r'; cl = cl[1:]
    yaphala = len(cl) > 1 and cl[-1]=='য'
    if yaphala: cl = cl[:-1]
    baphala = len(cl) > 1 and cl[-1]=='ব' and cl[-2] not in 'মদ'
    if baphala: cl = cl[:-1]
    for k,c in enumerate(cl):
        if c=='ক' and k+1 < len(cl) and cl[k+1]=='ষ': continue
        out += cons_map(c, rng)
    if (yaphala or baphala) and pos > 0 and len(cl)==1:   # medial phola -> gemination
        out += cons_map(cl[-1], rng)
    return out, yaphala

def romanize(w, rng=None):
    units = syllabify(w); out=[]; n=len(units)
    for i,u in enumerate(units):
        if 'raw' in u: out.append(u['raw']); continue
        if u['ind']:
            v = pick(u['v'], VIND[u['v']], rng) if u['v'] in ('অ','এ') else VIND[u['v']]
            out.append(v)
        else:
            r = cluster(u['cons'], i, rng)
            if isinstance(r, tuple): cs, yaph = r
            else: cs, yaph = r, False
            v = u['v']
            if v is None: vs=''
            elif v=='INH':
                final = (i == n-1)
                nxt = units[i+1] if i+1 < n else None
                if final:
                    # keep final o after conjunct, single-letter words, -ito participles, final h
                    keep = len(u['cons'])>1 or n==1 or u['cons']==['হ'] or (u['cons']==['ত'] and i>0 and units[i-1].get('v')=='ি')
                    vs = 'o' if keep else ''
                    if u['mods']: vs = 'o' if keep else ('o' if u['cons'][0] not in 'য়' else '')
                elif i==0 or len(u['cons'])>1 or not nxt or nxt.get('v') in ('INH',None) or nxt.get('ind') or 'raw' in nxt or nxt['cons']==['\u09df'] or (len(nxt['cons'])>1 and nxt['cons'][0]=='র'):
                    vs = pick('INH','o',rng)
                    if i==0 and vs=='': vs = 'o' if rng is None else vs
                else:
                    vs = ''   # medial schwa deletion: V C(a) C V  ->  V C C V
                if yaph and i==0: vs = 'a' if vs else vs
            else:
                key = 'ো$' if (v=='ো' and i==n-1) else v
                vs = pick(key, VSIGN[v], rng) if key in ALT else VSIGN[v]
                if yaph and i==0 and v=='া': cs = cs  # ব্যাগ -> bag
                elif yaph and i==0: vs = 'e' + vs if v in (None,) else vs
            out.append(cs+vs)
        for m in u['mods']:
            if m=='ং': out.append(pick('ং','ng',rng))
            elif m=='ঁ': out.append(pick('ঁ','',rng))
    s = ''.join(out)
    s = re.sub(r'oo(?!$)', 'o', s) if rng is None else s
    return s

def variants(w, k=5, seed=0, max_tries=200):
    rng = random.Random(seed); canon = romanize(w); seen=[canon]
    for _ in range(max_tries):
        v = romanize(w, rng)
        if v and v not in seen: seen.append(v)
        if len(seen) >= k+1: break
    return canon, seen[1:]

if __name__ == '__main__':
    import sys
    for w in sys.argv[1:]:
        print(w, romanize(w), variants(w)[1])
