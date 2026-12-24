"""Own simulator: V1-SL. Entry at signal close; from next bar: gap->open, stop->stop, any signal->close; EOD close.
Returns one row per trade in R units (1R = |entry-stop|) and fractional returns, before and after costs."""
from common import *
def segment(g,iv,maxgap=3):
    step=pd.Timedelta('1D') if iv=='1d' else pd.Timedelta('4h')
    cut=(g.t.diff()>maxgap*step).cumsum()
    best=cut.value_counts().idxmax()
    return g[cut==best].reset_index(drop=True)
def repair(g):
    g=g.copy(); g['low']=g[['low','open','close']].min(axis=1); g['high']=g[['high','open','close']].max(axis=1); return g
def trades_for(g,sig,stop,fee_bps=10.,fund_apr=0.,iv='1d',slip_bps=0.):
    """sig: int array +-1/0; stop: price array. slip_bps is per leg, added to fees."""
    o,h,l,c=[g[x].values.astype(float) for x in ['open','high','low','close']]; t=g.t.values
    n=len(g); idx=np.flatnonzero(sig); out=[]; barh=24 if iv=='1d' else 4; fr=fund_apr/100*barh/8760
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
        fee=(fee_bps/2+slip_bps)/1e4*(e+x); fund=d*fr*c[i+1:j+1].sum()
        out.append((t[i],t[j],d,e,x,s,why,j-i,dist/e,gross/dist,(gross-fee-fund)/dist,(gross-fee-fund)/e,fee/dist,fund/dist,i,j))
    return pd.DataFrame(out,columns='t0 t1 side entry exit stop why bars sd Rg R ret feeR fundR i j'.split())
def pf(x): 
    x=np.asarray(x); lo=-x[x<0].sum(); return x[x>0].sum()/lo if lo>0 else np.inf
def all_trades(iv,syms=None,seg=True,stopcol='ew_sl_atr_price',slip_bps=0.,fund_mult=1.,costs=True):
    k=klines(iv); r=registry().set_index('storage_symbol'); out=[]
    for s,g in k.groupby('symbol'):
        if syms is not None and s not in syms: continue
        g=segment(repair(g),iv) if seg else repair(g).reset_index(drop=True)
        if (g[['open','high','low','close']]<=0).any().any(): continue
        L=r.loc[s]; L=L.iloc[0] if isinstance(L,pd.DataFrame) else L
        fee=L.fee_bps if costs and pd.notna(L.fee_bps) else 0.; fa=L.funding_apr if costs and pd.notna(L.funding_apr) else 0.
        sig=g.ew_signal.map({'BUY':1,'SELL':-1}).fillna(0).astype(int).values
        x=trades_for(g,sig,g[stopcol].values,fee,fa*fund_mult,iv,slip_bps); x['symbol']=s;x['und']=L.underlying;x['cluster']=L.cluster_id;x['family']=L.family
        out.append(x)
    return pd.concat(out,ignore_index=True)
def compounded(R):
    """$ pnl per trade under 1%-of-equity risk, sequential single-name account"""
    eq=100000.; p=[]
    for r in R: d=eq*.01*r; p.append(d); eq+=d
    return np.array(p),eq
