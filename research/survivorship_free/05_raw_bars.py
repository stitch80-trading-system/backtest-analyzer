"""Supplementary, not decisive: (a) the primary specification on the bars exactly as downloaded (DEVIATIONS.md D1),
(b) data checks on the primary trades. Run with python3 -I, after 03_primary.py."""
import sys, os
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, pandas as pd
from common import *
from pipeline import *
print('== (a) primary specification with zero-volume placeholder bars kept (not the primary)')
a=archive(raw=True); segs=make_segments(a); adm=admission(segs); rate=rates(segs)
tr=trades(segs,adm,rate,10.); S,N=daily(segs,adm,rate,tr,full=False); st=stats(tr,S)
print(' '.join(f'{k}={v:.3f}' if isinstance(v,float) else f'{k}={v}' for k,v in st.items()),'| Sharpe EMA Wave',round(sh(S[EW]),2))
print(f"AS-DOWNLOADED: T1={st['T1']:.2f} T2={st['T2']:.3f} T3={st['T3']:.3f} => {'PASS' if st['T1']>=2 and st['T2']>1 and st['T3']>=1 else 'FAIL'}")

print('\n== (b) checks on the primary trades (traded bars)')
a=archive(); segs=make_segments(a); tr=pd.read_pickle(f'{DATA}/built/primary_trades.pkl')
last=a.groupby('symbol').t.max()
e=tr[tr.why=='eod']
atend=(e.t1==a.t.max()); gone=(e.t1==e.symbol.map(last))&~atend; gap=~atend&~gone
for lab,m in [('open at data end 2026-11-30',atend),('coin stopped trading',gone),('closed by a >3-day hole in the series',gap)]:
    x=e[m]; print(f'end-of-series exits, {lab}: n={len(x)} mean R {x.R.mean():+.3f} sum {x.R.sum():+.1f}')
print(e[gap].t1.value_counts().head(6).to_string())
r=a.close/a.groupby('symbol').close.shift(1); j=a.assign(r=r,gap=a.groupby('symbol').t.diff().dt.days)
j=j[((r>4)|(r<0.2))&(j.gap<=3)]
print('\ntrades holding across a >4x / <0.2x daily close move inside a segment:')
rows=[]
for x in j.itertuples():
    for y in tr[(tr.symbol==x.symbol)&(tr.t0<x.t)&(tr.t1>=x.t)].itertuples():
        rows.append((x.symbol,str(x.t.date()),round(x.r,4),str(y.t0.date()),y.side,y.why,round(y.R,2)))
h=pd.DataFrame(rows,columns='symbol move_day ratio entry side why R'.split()); print(h.to_string(index=False)); print('sum R of these',round(h.R.sum(),1))
y=tr[~tr.index.isin([])]; clean=y[~y.set_index(['symbol','t0']).index.isin([(s,pd.Timestamp(d)) for s,_,_,d,*_ in rows])]
print(f'primary without these {len(y)-len(clean)} trades: mean R {clean.R.mean():+.3f} PF {pf(clean.R):.3f} PF ex-top-1% {pf_ex_top(clean.R):.3f}')
p=pd.DataFrame({s:g.set_index('t').close for s,g in a.groupby('symbol')})
print('\nBNXUSDT around 2023-02-22:'); print(a[(a.symbol=='BNXUSDT')&(a.t>='2023-02-08')&(a.t<='2023-02-25')][['t','open','close','quote_volume']].to_string(index=False))
