"""Protocol gates P1 (signal parity) and P2 (pipeline parity on the review's 29 coins). Run with python3 -I."""
import sys, os
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, pandas as pd
from common import *
from pipeline import *
from sim import trades_for, segment
coins=[s for s in eligible() if s not in ['ARB','BTC','ETH','SOL']]
reg=registry().set_index('storage_symbol')
print(len(coins),'coins, venues',reg.loc[coins].venue.unique().tolist())
a=archive(); missing=[s for s in coins if s not in set(a.symbol)]
print('missing from archive:',missing); coins=[s for s in coins if s not in missing]
a=a[a.symbol.isin(coins)]
g=klines('1d'); g=g[g.symbol.isin(coins)]
th=dict(BUY=1,SELL=-1)

print('\n== P1: signals from archive bars vs engine stored ew_signal, common dates')
segs=make_segments(a)
print('segments',len(segs),'for',len(coins),'coins')
ours=pd.concat([d[['symbol','t','sig','stp','close']] for d in segs.values()])
j=ours.merge(g[['symbol','t','ew_signal','ew_sl_atr_price','close']],on=['symbol','t'],suffixes=('','_g'))
j['th']=j.ew_signal.map(th).fillna(0).astype(int)
m=int(((j.sig!=0)&(j.sig==j.th)).sum()); ou=int(((j.sig!=0)&(j.sig!=j.th)).sum()); to=int(((j.th!=0)&(j.sig!=j.th)).sum())
P1=m/(m+ou+to)
print('common bars',len(j),'| close differs >1e-9 rel on',int((abs(j.close/j.close_g-1)>1e-9).sum()),'bars')
print('match',m,'archive only',ou,'engine only',to,f'| agreement match/(union of signal bars) = {P1:.4%} | of engine signals reproduced {m/(j.th!=0).sum():.4%}')
ok=(j.sig!=0)&(j.sig==j.th)
print('max rel stop difference on matched signals',float(np.nanmax(abs(j.stp[ok]/j.ew_sl_atr_price[ok]-1))))
if ou+to: print(j[(j.sig!=j.th)][['symbol','t','sig','th']].to_string(index=False))
print('grounding bars in coin date ranges absent from archive:')
gm=g.merge(ours[['symbol','t']],on=['symbol','t'],how='left',indicator=True); gm=gm[gm._merge=='left_only']
print(gm.groupby('symbol').t.agg(['count','min','max']).to_string() if len(gm) else ' none')
print('P1', 'PASS' if P1>=0.99 else 'FAIL', f'{P1:.4f} (>=0.99)')

def p2(segs,label):
    rate={k:np.full(len(d),reg.loc[d.symbol.iat[0]].funding_apr/100/365) for k,d in segs.items()}
    fee={k:reg.loc[d.symbol.iat[0]].fee_bps for k,d in segs.items()}
    tr=trades(segs,None,rate,fee)
    S,_=daily(segs,None,rate,tr)
    al=alpha(zframe(S))
    print(f'{label}: trades {len(tr)} meanR {tr.R.mean():+.4f} PF {pf(tr.R):.3f} T1 t={al[1]:.3f} (alpha {al[0]:.2f}, R2 {al[2]:.2f}) days {len(S)}')
    print('  Sharpe full:',{c.strip():round(sh(S[c]),2) for c in S})
    return tr,al[1]

print('\n== Harness check: this pipeline on the grounding bars + stored signals (must equal candidate-1: 1575, +0.407, 1.22, Sharpe 1.12)')
gs={}
for s,d in g.groupby('symbol'):
    d=segment(repair(d),'1d'); d['sig']=d.ew_signal.map(th).fillna(0).astype(int); d['stp']=d.ew_sl_atr_price; gs[s]=d
p2(gs,'grounding')

print('\n== constant-rate wrapper vs sim.trades_for')
for s in ['BTCUSDT','ZECUSDT']:
    d=gs[s]
    x=trades_for(d,d.sig.values,d.stp.values,10.,8.4,'1d',5.); y=trades_for_rate(d,d.sig.values,d.stp.values,10.,np.full(len(d),8.4/100*24/8760),'1d',5.)
    num=x.select_dtypes('number').columns
    print(s,'trades',len(x),len(y),'| non-numeric equal',x.drop(columns=num).equals(y.drop(columns=num)),'| max abs numeric diff',float(np.abs(x[num].values.astype(float)-y[num].values.astype(float)).max()))

print('\n== P2: archive bars, 29 coins, ending 2026-09-06, candidate-1 costs (listing fee_bps and flat funding_apr), no admission mask')
tr,t1=p2(make_segments(a,end=pd.Timestamp('2026-09-06')),'archive')
dn=len(tr)/1575-1; dm=tr.R.mean()-0.407; dt=t1-1.22
ok2=abs(dn)<=0.02 and abs(dm)<=0.03 and abs(dt)<=0.2
print(f'P2 {"PASS" if ok2 else "FAIL"}: trades {len(tr)} ({dn:+.2%}, limit 2%) meanR {tr.R.mean():+.3f} (diff {dm:+.3f}, limit 0.03) T1 {t1:.2f} (diff {dt:+.2f}, limit 0.2)')
print(f'\nGATES: P1={"PASS" if P1>=0.99 else "FAIL"} P2={"PASS" if ok2 else "FAIL"}')
