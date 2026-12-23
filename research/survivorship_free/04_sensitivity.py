"""Pre-registered sensitivities S1..S6 (reported, never decisive). Run with python3 -I."""
import sys, os
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, pandas as pd
from common import *
from pipeline import *
a=archive(); segs=make_segments(a); base=admission(segs); real=rates(segs)
last=a.groupby('symbol').t.max(); delisted=set(last[last<SURV].index)
rows=[]; books={}
def run(name,sg,adm,rate,slip=0.):
    tr=trades(sg,adm,rate,10.,slip); S,N=daily(sg,adm,rate,tr,slip,full=False)
    st=stats(tr,S); rows.append((name,st['trades'],st['meanR'],st['PF'],st['T1'],st['T2'],st['T3'])); books[name]=(tr,S,N)
    coins=len({d.symbol.iat[0] for k,d in sg.items() if adm[k].any()})
    Z=zframe(S)
    print(f'{name}: coins ever admitted {coins}, mean admitted/day {N[N.index>=EVAL_START].mean():.1f} | Sharpe EMA Wave {sh(S[EW]):.2f}, naive avg {sh(Z["naive trend avg"]):.2f}, B&H EW {sh(S["Buy&hold EW"]):.2f}',flush=True)
    return tr,S
tr,S=run('primary (reference)',segs,base,real)
run('S1 no volume threshold',segs,admission(segs,'bars'),real)
run('S2 top 50 by 30d volume',segs,admission(segs,'top50'),real)
run('S3 flat 7.4% funding',segs,base,rates(segs,'flat'))
run('S4 +5bps slippage/side',segs,base,real,5.)
for lab,keep in [('S5a survivors (listed 2026-11)',lambda s:s not in delisted),('S5b delisted',lambda s:s in delisted)]:
    sg={k:d for k,d in segs.items() if keep(d.symbol.iat[0])}
    run(lab,sg,{k:base[k] for k in sg},{k:real[k] for k in sg})
print('\n== S5 equal-weight buy-and-hold (admitted coins, daily rebalanced, costs and funding), 2020-03-01..2026-11-30')
for name in ['primary (reference)','S5a survivors (listed 2026-11)','S5b delisted']:
    x=books[name][1]['Buy&hold EW']; e=(1+x).cumprod(); y=len(x)/365
    print(f'{name:32s} Sharpe {sh(x):+.2f} | total return {e.iloc[-1]-1:+.1%} | CAGR {e.iloc[-1]**(1/y)-1:+.1%} | MaxDD {(e/e.cummax()-1).min():.1%} | ann.vol {x.std()*np.sqrt(365):.0%} | ann.mean {x.mean()*365:+.1%}')
    print('   Sharpe by year',x.groupby(x.index.year).apply(sh).round(2).to_dict())
cut=pd.Timestamp('2026-09-06')
x=tr[tr.t0>cut]; m=S.index>cut; Z=zframe(S)
q,p,_=boot(x)
t1=alpha(Z,m)[1]
rows.append(('S6 after 2026-09-06 (slice)',len(x),x.R.mean(),pf(x.R),t1,p[0],pf_ex_top(x.R)))
print('\n== S6 slice after 2026-09-06 (small sample: days',int(m.sum()),', trades',len(x),', entry months',x.t0.dt.to_period('M').nunique(),'; T2 from so few month blocks is not meaningful)')
print('trades still open at data end',int((x.why=='eod').sum()),'| mean R',round(x.R.mean(),3),'| PF CI',p.round(3).tolist())
print('daily Sharpe after 2026-09-06:',{c.strip():round(float(sh(v)),2) for c,v in S[m].items()},'naive trend avg',round(float(sh(Z.loc[m,"naive trend avg"])),2),'| SE of annual Sharpe',round(float(np.sqrt(365/m.sum())),2))
print('\n== Table')
T=pd.DataFrame(rows,columns=['specification','trades','mean R','PF(R)','T1','T2','T3'])
print(T.to_string(index=False,formatters={'mean R':'{:+.3f}'.format,'PF(R)':'{:.3f}'.format,'T1':'{:.2f}'.format,'T2':'{:.3f}'.format,'T3':'{:.3f}'.format}))
