"""Independent re-implementation of the EMA Wave rules from EmaWaveSignalDetector.kt, using ONLY OHLC.
Every quantity at bar i uses bars <= i, so agreement with the stored signals proves the stored signals are causal."""
from common import *
def ema(x,n):
    out=np.full(len(x),np.nan)
    if len(x)<n: return out
    k=2/(n+1); out[n-1]=x[:n].mean()
    for i in range(n,len(x)): out[i]=x[i]*k+out[i-1]*(1-k)
    return out
def signals(o,h,l,c):
    n=len(c); H,C,L,F,S=ema(h,34),ema(c,34),ema(l,34),ema(c,8),ema(c,21)
    pc=np.r_[np.nan,c[:-1]]
    tr=np.where(np.isnan(pc),h-l,np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))))
    atr=pd.Series(tr).rolling(14).mean().values
    ab=be=0; trend=None; xd=None; xb=0; inside=False; lastB=lastS=lastA=-10**9
    sig=np.zeros(n,int); typ=[None]*n; stop=np.full(n,np.nan)
    for i in range(n):
        if np.isnan(H[i]): continue
        if c[i]>H[i]: ab+=1; be=0
        elif c[i]<L[i]: be+=1; ab=0
        if ab>=5: trend=1
        elif be>=5: trend=-1
        if not (np.isnan(F[i-1]) or np.isnan(S[i-1])):
            pa=F[i-1]>S[i-1]; ca=F[i]>S[i]
            if not pa and ca: xd=1; xb=0
            elif pa and not ca: xd=-1; xb=0
            if xd==1 and ca: xb+=1
            elif xd==-1 and not ca: xb+=1
            elif xd is not None: xd=None; xb=0
        s=0
        if trend is not None and xd==trend and xb>=3 and L[i]<=c[i]<=H[i]:
            d=trend; po,pcl,ph,pl=o[i-1],c[i-1],h[i-1],l[i-1]
            body=abs(c[i]-o[i]); rng=h[i]-l[i]; lw=min(o[i],c[i])-l[i]; uw=h[i]-max(o[i],c[i]); ty=None
            if d==1:
                if pcl<po and c[i]>po and o[i]<pcl and c[i]>o[i]: ty='BULLISH_ENGULFING'
                elif rng>0 and body<.3*rng and lw>2*body and uw<body: ty='BULLISH_HAMMER'
                elif inside and c[i]>ph: ty='INSIDE_BAR_BREAKOUT'
            else:
                if pcl>po and c[i]<po and o[i]>pcl and c[i]<o[i]: ty='BEARISH_ENGULFING'
                elif rng>0 and body<.3*rng and uw>2*body and lw<body: ty='BEARISH_HAMMER'
                elif inside and c[i]<pl: ty='INSIDE_BAR_BREAKOUT'
            if ty is None and abs(c[i]-C[i])<=C[i]*.001: ty='RIBBON_MIDPOINT'
            if ty is None and ((d==1 and c[i]<=S[i]) or (d==-1 and c[i]>=S[i])): ty='EMA21_CONFLUENCE'
            last=lastB if d==1 else lastS
            if ty and i-last>=20 and i-lastA>=10:
                s=d; lastA=i
                if d==1: lastB=i; ab=0
                else: lastS=i; be=0
                sig[i]=d; typ[i]=ty
                if not np.isnan(atr[i]): stop[i]=L[i]-atr[i] if d==1 else H[i]+atr[i]
        inside=i>0 and h[i]<h[i-1] and l[i]>l[i-1]
    return sig,typ,stop,atr
