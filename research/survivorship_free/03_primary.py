"""PRIMARY specification of PROTOCOL.md. Run once, with python3 -I."""
import sys, os
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, pandas as pd
from common import *
from pipeline import *
a=archive(); segs=make_segments(a); adm=admission(segs); rate=rates(segs)
tr=trades(segs,adm,rate,10.)
pd.to_pickle(tr,f'{DATA}/built/primary_trades.pkl')
S,N=daily(segs,adm,rate,tr); S.to_pickle(f'{DATA}/built/primary_daily.pkl')
last=a.groupby('symbol').t.max(); delisted=set(last[last<SURV].index)
ever=sorted({d.symbol.iat[0] for k,d in segs.items() if adm[k].any()})
print('symbols',a.symbol.nunique(),'| ever admitted',len(ever),'| of which delisted',len(set(ever)&delisted))
first_adm=min(d.t[adm[k]].min() for k,d in segs.items() if adm[k].any())
print('first admission day',first_adm.date(),'| admitted coins per day, yearly mean:',N[N.index>=EVAL_START].groupby(N[N.index>=EVAL_START].index.year).mean().round(1).to_dict())
print('trades',len(tr),'on',tr.symbol.nunique(),'coins | on delisted coins',int(tr.symbol.isin(delisted).sum()),'| first entry',tr.t0.min().date(),'last',tr.t0.max().date())
print('exit mix',tr.why.value_counts().to_dict(),'| median bars',tr.bars.median(),'| mean fee R',round(tr.feeR.mean(),4),'mean funding R',round(tr.fundR.mean(),4))
print('stop distance quantiles',tr.sd.quantile([0,.01,.05,.5,.95,.99,1]).round(4).to_dict())
print('\n== Trade level (R units; month-block bootstrap, 10,000 draws, seed 7)')
line('full',tr)
line('long',tr[tr.side==1]); line('short',tr[tr.side==-1])
for y,g in tr.groupby(tr.t0.dt.year): line(f'entry year {y}',g)
line('survivor coins',tr[~tr.symbol.isin(delisted)]); line('delisted coins',tr[tr.symbol.isin(delisted)])
print('\n== Daily series',S.index.min().date(),'..',S.index.max().date(),'days',len(S),' SE of annual Sharpe',round(np.sqrt(365/len(S)),2))
def dd(x): x=x*(0.20/np.sqrt(365)/x.std()); e=(1+x).cumprod(); return (e/e.cummax()-1).min(), e.iloc[-1]**(365/len(x))-1
rows=[]
for c in S:
    x=S[c]; m,g=dd(x); rows.append((c,sh(x),g*100,m*100,x.corr(S['Buy&hold EW']),x.corr(S['TSMOM 30d L/S'])))
Z=zframe(S); x=Z['naive trend avg']; m,g=dd(x); rows.append(('naive trend avg',sh(x),g*100,m*100,x.corr(S['Buy&hold EW']),x.corr(S['TSMOM 30d L/S'])))
print(pd.DataFrame(rows,columns=['strategy','Sharpe full','CAGR%@20vol','MaxDD%@20vol','corr B&H','corr TSMOM30']).round(2).to_string(index=False))
print('\nSharpe by year')
T=S.assign(**{'naive trend avg':Z['naive trend avg']})
print(T.groupby(T.index.year).apply(lambda g:g.apply(sh)).round(2).T.to_string())
print('\n== Alpha regressions (HAC, 10 lags)')
for X in (['Buy&hold EW'],['naive trend avg','Buy&hold EW']):
    al=alpha(Z,None,X); print('full',X,'alpha/yr(in vol units)=%.2f t=%.2f R2=%.2f'%al[:3],'betas t',al[3])
f=alpha(Z,None,[EW,'Buy&hold EW'],'naive trend avg'); print('full REVERSE naive on EMA Wave+B&H: alpha=%.2f t=%.2f'%(f[0]/(Z['naive trend avg'].std()*np.sqrt(365)),f[1]))

T1=alpha(Z)[1]; q,p,z=boot(tr); T2=p[0]; k=int(np.ceil(0.01*len(tr))); T3=pf_ex_top(tr.R)
print('\n== Decision statistics')
print(f'T1  HAC t of alpha, EMA Wave on [naive trend avg, Buy&hold EW], {EVAL_START}..2026-11-30: {T1:.3f}')
print(f'T2  lower bound of 95% month-block bootstrap CI of PF(R), n={len(tr)}: {T2:.3f}  (PF {pf(tr.R):.3f}, CI [{p[0]:.3f},{p[1]:.3f}])')
print(f'T3  PF(R) after removing the best ceil(1%)={k} trades: {T3:.3f}')
ok=T1>=2.0 and T2>1.0 and T3>=1.0
print(f'\nPRIMARY: T1={T1:.2f} (>=2.0?) T2={T2:.3f} (>1.0?) T3={T3:.3f} (>=1.0?) => {"PASS" if ok else "FAIL"}')

def show(d): return d[['symbol','t0','t1','side','entry','exit','stop','why','bars','R']].to_string(index=False)
s=tr.sort_values('R',ascending=False)
print('\n== Top 10 trades by R'); print(show(s.head(10))); print(f'sum of top 10 = {s.R.head(10).sum():.1f} R of total {tr.R.sum():.1f} R => {s.R.head(10).sum()/tr.R.sum():.1%}')
print('\n== 5 largest negative trades'); print(show(s.tail(5).iloc[::-1]))
print('\n== 5 largest positive trades'); print(show(s.head(5)))
print('\ntrades with |R|>150:',int((tr.R.abs()>150).sum()))
if (tr.R.abs()>150).any(): print(show(tr[tr.R.abs()>150]))
print('trades with |R|>30:',int((tr.R.abs()>30).sum()),'| R < -3:',int((tr.R<-3).sum()))
by=tr.groupby('symbol').R.sum().sort_values(ascending=False)
print('profitable coins',int((by>0).sum()),'/',len(by),'| top5',by.head(5).round(1).to_dict(),'| bottom5',by.tail(5).round(1).to_dict())
for n in [1,3,5,10,20,50,100]: print(f'   drop top {n:3d}: total R {s.R.iloc[n:].sum():+9.1f} PF {pf(s.R.iloc[n:]):.3f}')

print('\n== Delisting check: LUNAUSDT')
l=a[a.symbol=='LUNAUSDT']; print('last bars:'); print(l.tail(7)[['t','open','high','low','close','quote_volume']].to_string(index=False))
x=tr[(tr.symbol=='LUNAUSDT')&(tr.t1>='2022-04-01')]
print('LUNAUSDT trades exiting from 2022-04:'); print(show(x) if len(x) else ' none')
lk=[key for key,d in segs.items() if d.symbol.iat[0]=='LUNAUSDT']
print('LUNAUSDT segments:',[(key,str(segs[key].t.min().date()),str(segs[key].t.max().date()),len(segs[key])) for key in lk])
d=pd.concat([segs[key].assign(admitted=adm[key]) for key in lk])
print('signals from 2022-01 (admitted flag):'); print(d[(d.sig!=0)&(d.t>='2022-01-01')][['t','sig','close','stp','admitted']].to_string(index=False))
print('all LUNAUSDT trades entered from 2021-10:'); print(show(tr[(tr.symbol=='LUNAUSDT')&(tr.t0>='2021-10-01')]))
e=tr[tr.why=='eod']; ed=e[e.symbol.isin(delisted)]
print(f'\ntrades closed by end of series: {len(e)}, on delisted coins {len(ed)}, their mean R {ed.R.mean():+.3f}, sum {ed.R.sum():+.1f}')
