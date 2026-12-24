"""Shared wiring: segments, admission, funding, trades, daily panels, decision statistics.
Signal, simulator, statistics and benchmark logic is candidate-1's (engine.py, sim.py, 03_edge.py, 04_bench.py)."""
import numpy as np, pandas as pd
import statsmodels.api as sm
from common import DATA, registry
from engine import signals
from sim import trades_for, repair, pf

FLAT_APR=7.4
EVAL_START='2020-03-01'
SURV=pd.Timestamp('2026-11-01')
NAIVE=['TSMOM 30d L/S','TSMOM 90d L/S','SMA50 L/S','SMA100 L/S','SMA200 L/S','EMA8/21 cross L/S','Donchian20 L/S']
EW='EMA Wave (shipped)'

def trades_for_rate(g,sig,stop,fee_bps,rate,iv='1d',slip_bps=0.):
    """sim.trades_for, unchanged except that funding accrues from a per-bar rate array instead of one flat APR."""
    o,h,l,c=[g[x].values.astype(float) for x in ['open','high','low','close']]; t=g.t.values
    n=len(g); idx=np.flatnonzero(sig); out=[]
    for i in idx:
        d=sig[i]; e=c[i]; s=stop[i]
        if not np.isfinite(s) or (e-s)*d<=0 or abs(e-s)/e<1e-4 or i==n-1: continue
        x=None
        for j in range(i+1,n):
            if (o[j]-s)*d<=0: x=o[j]; why='gap'
            elif (l[j]<=s if d==1 else h[j]>=s): x=s; why='stop'
            elif sig[j]!=0: x=c[j]; why='rev' if sig[j]!=d else 'same'
            elif j==n-1: x=c[j]; why='eod'
            if x is not None: break
        dist=abs(e-s); gross=(x-e)*d
        fee=(fee_bps/2+slip_bps)/1e4*(e+x); fund=d*(rate[i+1:j+1]*c[i+1:j+1]).sum()
        out.append((t[i],t[j],d,e,x,s,why,j-i,dist/e,gross/dist,(gross-fee-fund)/dist,(gross-fee-fund)/e,fee/dist,fund/dist,i,j))
    return pd.DataFrame(out,columns='t0 t1 side entry exit stop why bars sd Rg R ret feeR fundR i j'.split())

def archive(raw=False):
    """raw=False: traded bars only (DEVIATIONS.md D1); raw=True: as downloaded, placeholder bars included"""
    k=pd.read_pickle(f'{DATA}/built/klines{"_raw" if raw else ""}.pkl')
    f=pd.read_pickle(f'{DATA}/built/funding_daily.pkl')
    return k.merge(f,on=['symbol','t'],how='left')

def split_segments(g,maxgap=3):
    cut=(g.t.diff()>maxgap*pd.Timedelta('1D')).cumsum()
    return [x.reset_index(drop=True) for _,x in g.groupby(cut)]

def make_segments(k,end=None):
    """{key: frame} - every segment of every symbol, with signals, stops and the trailing admission inputs."""
    out={}
    for s,g in k.groupby('symbol'):
        if end is not None: g=g[g.t<=end]
        if not len(g): continue
        parts=split_segments(repair(g.sort_values('t')))
        for n,d in enumerate(parts):
            sig,_,stop,_=signals(*[d[x].values.astype(float) for x in ['open','high','low','close']])
            d['sig']=sig; d['stp']=stop; d['symbol']=s
            d['nprior']=np.arange(len(d))                              # bars strictly before t in this segment
            d['qv30']=d.quote_volume.shift(1).rolling(30).mean()       # previous 30 bars, strictly before t
            out[s if len(parts)==1 else f'{s}#{n}']=d
    return out

def admission(segs,rule='primary'):
    """boolean mask per segment. primary: >=120 prior bars and qv30>=10m. S1 'bars': bars only. S2 'top50': bars and top 50 by qv30."""
    a={key:(d.nprior.values>=120) for key,d in segs.items()}
    if rule=='bars': return a
    if rule=='primary': return {key:a[key]&(d.qv30.values>=1e7) for key,d in segs.items()}
    assert rule=='top50'
    Q=pd.DataFrame({key:d.set_index('t').qv30.where(a[key]) for key,d in segs.items()})
    top=Q.rank(axis=1,ascending=False,method='first')<=50
    return {key:top[key].reindex(d.t).fillna(False).values.astype(bool) for key,d in segs.items()}

def rates(segs,mode='realised'):
    """daily funding rate per bar: realised sum where the symbol-month has a file, else flat FLAT_APR"""
    flat=FLAT_APR/100/365; out={}
    for key,d in segs.items():
        if mode=='flat': out[key]=np.full(len(d),flat)
        else: out[key]=np.where(d.has_funding_month.values,d.rate.fillna(0.).values,flat)
    return out

def trades(segs,adm,rate,fee_bps=10.,slip_bps=0.):
    """every signal is simulated (exits use all signals); entries are kept only where the coin is admitted on the signal day"""
    out=[]
    for key,d in segs.items():
        x=trades_for_rate(d,d.sig.values,d.stp.values,fee_bps if np.isscalar(fee_bps) else fee_bps[key],rate[key],'1d',slip_bps)
        if adm is not None and len(x): x=x[adm[key][x.i.values]]
        if len(x): x=x.assign(symbol=d.symbol.iat[0],seg=key); out.append(x)
    return pd.concat(out,ignore_index=True)

def daily(segs,live_adm,rate,tr,slip_bps=0.,full=True):
    """candidate-1's 04_bench: daily mark-to-market series. live_adm None = its warm-up rule (>34 bars)."""
    keys=list(segs); D={key:segs[key].set_index('t') for key in keys}
    cal=pd.DatetimeIndex(sorted(set().union(*[d.index for d in D.values()])))
    def panel(f): return pd.DataFrame({key:f(key) for key in keys}).reindex(cal)
    C=panel(lambda s:D[s].close); H=panel(lambda s:D[s].high); L=panel(lambda s:D[s].low); ret=C.pct_change(fill_method=None)
    if live_adm is None: live=C.notna()&(C.notna().cumsum()>34)
    else: live=panel(lambda s:pd.Series(live_adm[s].astype(float),index=D[s].index)).fillna(0).astype(bool)&C.notna()
    F=panel(lambda s:pd.Series(rate[s],index=D[s].index)).fillna(0.)
    vol=ret.rolling(20).std(); N=live.sum(axis=1); cost=0.0005+slip_bps/1e4
    def bench(sig,volscale=True):
        w=sig.where(live).fillna(0.); w=(w*(0.02/vol)).clip(-3,3).fillna(0) if volscale else w
        w=w.div(N.where(N>0),axis=0).fillna(0)
        g=(w.shift(1)*ret).sum(axis=1); c=(w.diff().abs()*cost).sum(axis=1).shift(0)+ (w.shift(1)*F).sum(axis=1)
        return g-c
    def strat(tr,side=None):
        P={}
        for x in tr.itertuples():
            if side and x.side!=side: continue
            d=D[x.seg]; m=d.close.values[x.i:x.j+1].copy(); m[-1]=x.exit
            p=np.diff(m)*x.side/abs(x.entry-x.stop); p[-1]-=x.feeR; p-=x.fundR/len(p)
            if x.seg not in P: P[x.seg]=pd.Series(0.,index=d.index)
            P[x.seg].iloc[x.i+1:x.j+1]+=p
        P=pd.DataFrame(P).reindex(cal).fillna(0.)
        return P.div(N.where(N>0),axis=0).fillna(0).sum(axis=1)
    sgn=np.sign
    S={EW:strat(tr),'  EMA Wave long only':strat(tr,1),'  EMA Wave short only':strat(tr,-1),'Buy&hold EW':bench(live*1.,False)}
    if full:
        btc=[key for key in keys if key.split('#')[0]=='BTCUSDT']
        S.update({'Buy&hold EW vol-scaled':bench(live*1.),
                  'BTC buy&hold':ret[btc].sum(axis=1)})
    S.update({'TSMOM 30d L/S':bench(sgn(C/C.shift(30)-1)),'TSMOM 90d L/S':bench(sgn(C/C.shift(90)-1)),
     'SMA50 L/S':bench(sgn(C-C.rolling(50).mean())),'SMA100 L/S':bench(sgn(C-C.rolling(100).mean())),'SMA200 L/S':bench(sgn(C-C.rolling(200).mean())),
     'EMA8/21 cross L/S':bench(sgn(C.ewm(span=8).mean()-C.ewm(span=21).mean()))})
    if full:
        S.update({'TSMOM 30d long/flat':bench((C>C.shift(30))*1.),'SMA100 long/flat':bench((C>C.rolling(100).mean())*1.)})
    don=pd.DataFrame(np.nan,index=cal,columns=keys); don[C>H.rolling(20).max().shift(1)]=1; don[C<L.rolling(20).min().shift(1)]=-1
    S['Donchian20 L/S']=bench(don.ffill())
    S=pd.DataFrame(S)
    return S[S.index>=EVAL_START],N

def sh(x): return x.mean()/x.std()*np.sqrt(365)

def zframe(S):
    Z=S/S.std()/np.sqrt(365)
    Z['naive trend avg']=S[NAIVE].div(S[NAIVE].std()).mean(axis=1)
    return Z

def alpha(Z,mask=None,X=('naive trend avg','Buy&hold EW'),y=EW):
    m=np.ones(len(Z),bool) if mask is None else mask
    f=sm.OLS(Z.loc[m,y],sm.add_constant(Z.loc[m,list(X)])).fit(cov_type='HAC',cov_kwds={'maxlags':10})
    return f.params['const']*365,f.tvalues['const'],f.rsquared,f.tvalues[1:].round(1).to_dict()

def boot(d,B=10000,by='M',seed=7):
    """03_edge's block bootstrap by entry calendar month; 10,000 draws per the protocol, fresh seed-7 generator per call"""
    rng=np.random.default_rng(seed)
    k=d.t0.dt.to_period(by); gs=[g.R.values for _,g in d.groupby(k)]; n=len(gs); m=[];p=[]
    for _ in range(B):
        x=np.concatenate([gs[i] for i in rng.integers(0,n,n)]); m.append(x.mean()); p.append(pf(x))
    return np.percentile(m,[2.5,50,97.5]),np.percentile(p,[2.5,97.5]),(np.array(m)<=0).mean()

def pf_ex_top(R,frac=0.01):
    R=np.sort(np.asarray(R))[::-1]; return pf(R[int(np.ceil(frac*len(R))):])

def stats(tr,S,mask=None):
    Z=zframe(S)
    q,p,_=boot(tr)
    return dict(trades=len(tr),meanR=tr.R.mean(),PF=pf(tr.R),T1=alpha(Z,mask)[1],T2=p[0],T3=pf_ex_top(tr.R))

def line(n,d,b=True):
    if len(d)<3: print(f'{n:28s} n={len(d)}'); return
    s=f'{n:28s} n={len(d):6d} win={np.mean(d.R>0):.2f} meanR={d.R.mean():+.3f} grossR={d.Rg.mean():+.3f} medR={d.R.median():+.2f} PF(R)={pf(d.R):.2f}'
    if b:
        q,p,z=boot(d); s+=f' CI meanR[{q[0]:+.3f},{q[2]:+.3f}] PF[{p[0]:.2f},{p[1]:.2f}] P(<=0)={z:.3f}'
    print(s)
