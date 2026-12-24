"""Fetch 1d klines and funding-rate zips from the Binance public archive. Resumable. Run with python3 -I."""
import sys, os, io, time, json, zipfile, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.environ.get('SURVIVORSHIP_DATA_DIR') or os.path.join(HERE,'data')
S3='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
DL='https://data.binance.vision/'
ROOT='data/futures/um/monthly/'
LAST='2026-11'
EXCL={'USDCUSDT','BTCDOMUSDT','DEFIUSDT','FOOTBALLUSDT','BLUEBIRDUSDT'}
UA={'User-Agent':'market-data-research/1.0'}
def get(url,tries=6):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=60) as r: return r.read()
        except Exception as e:
            if a==tries-1: raise
            time.sleep(1.5*2**a)
def listing(prefix):
    """all CommonPrefixes and Keys under prefix, following the 1000-entry pagination"""
    ns='{http://s3.amazonaws.com/doc/2006-03-01/}'; marker=''; pre=[]; keys=[]
    while True:
        q=urllib.parse.urlencode({'delimiter':'/','prefix':prefix,**({'marker':marker} if marker else {})})
        x=ET.fromstring(get(f'{S3}?{q}'))
        p=[e.find(ns+'Prefix').text for e in x.findall(ns+'CommonPrefixes')]
        k=[e.find(ns+'Key').text for e in x.findall(ns+'Contents')]
        pre+=p; keys+=k
        if x.findtext(ns+'IsTruncated')!='true': return pre,keys
        nm=x.findtext(ns+'NextMarker') or max(p+k)
        assert nm>marker; marker=nm
def files(sym_kind):
    sym,kind=sym_kind
    pref=f'{ROOT}klines/{sym}/1d/' if kind=='klines' else f'{ROOT}fundingRate/{sym}/'
    out=[]
    for k in listing(pref)[1]:
        name=k.rsplit('/',1)[1]
        if not name.endswith('.zip'): continue
        month=name[:-4][-7:]
        if month<=LAST: out.append((sym,kind,name,k))
    return out
def fetch(f):
    sym,kind,name,key=f
    p=f'{DATA}/raw/{kind}/{sym}/{name}'
    if os.path.exists(p) and os.path.getsize(p)>0: return None
    os.makedirs(os.path.dirname(p),exist_ok=True)
    for a in range(3):
        try:
            b=get(DL+urllib.parse.quote(key))
            assert zipfile.ZipFile(io.BytesIO(b)).testzip() is None
            with open(p+'.part','wb') as o: o.write(b)
            os.replace(p+'.part',p); return None
        except Exception as e:
            err=f'{key}: {type(e).__name__} {e}'; time.sleep(3)
    return err
syms=[p[len(ROOT+'klines/'):].strip('/') for p in listing(ROOT+'klines/')[0]]
uni=[s for s in syms if s.endswith('USDT') and '_' not in s and s not in EXCL]
assert all('/' not in s and '\\' not in s and not s.startswith('.') for s in uni)
print('symbols in klines listing',len(syms),'| in universe',len(uni),'| excluded by name',sorted(set(syms)&EXCL))
drop=[s for s in syms if s not in uni]
print('dropped (underscore / other quote / fixed exclusions):',len(drop)); print(' ',drop)
with ThreadPoolExecutor(12) as ex:
    fl=[f for r in ex.map(files,[(s,k) for s in uni for k in ('klines','funding')]) for f in r]
    print('files listed',len(fl),{k:sum(f[1]==k for f in fl) for k in ('klines','funding')})
    os.makedirs(f'{DATA}/built',exist_ok=True)
    json.dump({'universe':uni,'files':fl},open(f'{DATA}/built/listing.json','w'))
    err=[]
    for n,e in enumerate(ex.map(fetch,fl),1):
        if e: err.append(e)
        if n%5000==0: print('fetched',n,flush=True)
print('failed',len(err)); print('\n'.join(err[:50]))
