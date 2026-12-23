"""Assemble the downloaded zips (parsed in memory) into one kline table and one daily funding table. Run with python3 -I."""
import sys, os, io, glob, zipfile, csv
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, pandas as pd
from common import DATA
def rows(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist(); assert len(names)==1 and names[0].endswith('.csv'),(path,names)
        r=list(csv.reader(io.TextIOWrapper(z.open(names[0]),encoding='utf-8')))
    head=bool(r) and not r[0][0].strip().isdigit()
    return (r[0] if head else None),(r[1:] if head else r)
def month(path): return os.path.basename(path)[:-4][-7:]
K=[];F=[];FM=[];hdr={'klines':[0,0],'funding':[0,0]};us=0
for p in sorted(glob.glob(f'{DATA}/raw/klines/*/*.zip')):
    h,r=rows(p); sym=os.path.basename(os.path.dirname(p)); hdr['klines'][h is not None]+=1
    for x in r:
        ot=int(x[0])
        if ot>1e14: ot//=1000; us+=1
        K.append((sym,ot,float(x[1]),float(x[2]),float(x[3]),float(x[4]),float(x[5]),float(x[7]),month(p)))
odd=set()
for p in sorted(glob.glob(f'{DATA}/raw/funding/*/*.zip')):
    h,r=rows(p); sym=os.path.basename(os.path.dirname(p)); hdr['funding'][h is not None]+=1
    if h is not None and [c.strip() for c in h]!=['calc_time','funding_interval_hours','last_funding_rate']: odd.add(tuple(h))
    FM.append((sym,month(p)))
    for x in r:
        ot=int(x[0])
        if ot>1e14: ot//=1000; us+=1
        F.append((sym,ot,float(x[-1])))
k=pd.DataFrame(K,columns='symbol ms open high low close volume quote_volume file_month'.split())
k['t']=pd.to_datetime(k.ms,unit='ms').dt.floor('D')
off=int((k.ms%86400000!=0).sum()); wrongm=int((k.t.dt.strftime('%Y-%m')!=k.file_month).sum())
dup=int(k.duplicated(['symbol','t']).sum())
dupdiff=int((k.drop_duplicates(['symbol','t','open','high','low','close']).duplicated(['symbol','t'])).sum())
k=k.drop_duplicates(['symbol','t']).drop(columns=['ms','file_month']).sort_values(['symbol','t']).reset_index(drop=True)
assert k.groupby('symbol').t.apply(lambda s:s.is_monotonic_increasing).all()
f=pd.DataFrame(F,columns=['symbol','ms','rate'])
fdup=int(f.duplicated(['symbol','ms']).sum()); f=f.drop_duplicates(['symbol','ms'])
f['t']=pd.to_datetime(f.ms,unit='ms').dt.floor('D')
fd=f.groupby(['symbol','t']).rate.sum().reset_index()
have=set(FM)
k['has_funding_month']=[(s,m) in have for s,m in zip(k.symbol,k.t.dt.strftime('%Y-%m'))]
# The archive keeps writing flat zero-volume placeholder bars for contracts that no longer trade (DEVIATIONS.md D1).
raw=k; raw.to_pickle(f'{DATA}/built/klines_raw.pkl')
z0=raw.volume==0; flat=(raw.open==raw.high)&(raw.low==raw.close)&(raw.open==raw.close)
rawlast=raw.groupby('symbol').t.max()
print('AS DOWNLOADED: bars',len(raw),'| zero-volume bars',int(z0.sum()),'of which flat OHLC',int((z0&flat).sum()),'with quote volume>0',int((z0&(raw.quote_volume>0)).sum()),'| delisted by last file bar',int((rawlast<'2026-11-01').sum()))
k=raw[~z0].reset_index(drop=True)
tl=raw.symbol.map(k.groupby('symbol').t.max())
print('placeholder bars removed: trailing (after last trade)',int((z0&(raw.t>tl)).sum()),'| interior',int((z0&(raw.t<tl)).sum()),'| symbols affected',raw[z0].symbol.nunique(),'| symbols left with no bar',raw.symbol.nunique()-k.symbol.nunique())
print('\nEVERYTHING BELOW IS ON TRADED BARS (volume>0) unless stated')
k.to_pickle(f'{DATA}/built/klines.pkl'); fd.to_pickle(f'{DATA}/built/funding_daily.pkl')

print('kline files',sum(hdr['klines']),'with header',hdr['klines'][1],'| funding files',sum(hdr['funding']),'with header',hdr['funding'][1],'| unexpected funding headers',odd,'| microsecond stamps',us)
last=k.groupby('symbol').t.max(); first=k.groupby('symbol').t.min()
dl=last[last<'2026-11-01']
print('symbols',k.symbol.nunique(),'| delisted (last bar < 2026-11-01)',len(dl),'| listed in 2026-11',len(last)-len(dl))
print('bars',len(k),'| range',k.t.min().date(),'..',k.t.max().date())
print('duplicate (symbol,day) rows dropped',dup,'(with differing OHLC:',dupdiff,') | open_time not at 00:00',off,'| bars outside their file month',wrongm)
bad=(k.low>k[['open','close']].min(axis=1))|(k.high<k[['open','close']].max(axis=1))|(k.high<k.low)
nonpos=(k[['open','high','low','close']]<=0).any(axis=1)
print('OHLC sanity violations (repaired later by sim.repair)',int(bad.sum()),'| bars with non-positive price',int(nonpos.sum()),sorted(k[nonpos].symbol.unique())[:20])
gap=k.groupby('symbol').t.diff().dt.days
print('gaps >1 day',int((gap>1).sum()),'| gaps >3 days (new segment)',int((gap>3).sum()),'in',k[gap>3].symbol.nunique(),'symbols:',sorted(k[gap>3].symbol.unique()))
print('delisted symbols:',sorted(dl.index))
print('\nfunding rows',len(f),'| duplicate (symbol,time) dropped',fdup,'| symbol-days',len(fd))
m=k.assign(m=k.t.dt.strftime('%Y-%m')).groupby(['symbol','m']).has_funding_month.first()
miss=m[~m]
print('kline symbol-months',len(m),'| without funding file -> flat 7.4%/yr fallback',len(miss),f'({len(miss)/len(m):.2%}), bars',int((~k.has_funding_month).sum()))
print('fallback months per symbol:',miss.reset_index().groupby('symbol').size().sort_values(ascending=False).to_dict())
print('fallback symbol-months:'); print(' '+' '.join(f'{s}:{mm}' for s,mm in miss.index))
j=k[k.has_funding_month][['symbol','t']].merge(fd,on=['symbol','t'],how='left')
print('days with a bar in a funding-file month but no funding record (charged 0):',int(j.rate.isna().sum()))
b=f[f.symbol=='BTCUSDT']
print('unit check BTCUSDT: median per-settlement rate',b.rate.median(),'| mean 2021-03',round(b[b.t.dt.strftime('%Y-%m')=='2021-03'].rate.mean(),6),'| mean annualised daily sum',round(fd[fd.symbol=='BTCUSDT'].rate.mean()*365,4))
print('daily funding sum quantiles',fd.rate.quantile([0,.001,.01,.5,.99,.999,1]).to_dict())
r=k.close/k.groupby('symbol').close.shift(1)
x=k.assign(r=r)[(r>4)|(r<0.2)]
print('\ndaily close-to-close moves >4x or <0.2x:'); print(x[['symbol','t','r','close','quote_volume']].to_string(index=False))
