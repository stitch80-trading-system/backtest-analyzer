"""Copy of review candidate-1's common.py (loaders for the read-only grounding folder).
Changes: the pickle cache goes to the experiment data folder, not next to this file, and both folders are
configurable: SURVIVORSHIP_DATA_DIR (default ./data), SURVIVORSHIP_GROUNDING_DIR (default ./grounding)."""
import os, numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__))
G=os.path.join(os.environ.get('SURVIVORSHIP_GROUNDING_DIR') or os.path.join(HERE,'grounding'),'')
DATA=os.environ.get('SURVIVORSHIP_DATA_DIR') or os.path.join(HERE,'data')
SPLIT=pd.Timestamp('2025-03-28')
COLS=['symbol','open_time','open','high','low','close','quote_volume','atr','ema_34_high','ema_34_close','ema_34_low','ema_8','ema_21','ew_signal','ew_signal_type','ew_sl_atr_price','ew_sl_swing_price','ew_sl_ribbon_price','data_source']
def klines(iv):
    p=f'{DATA}/built/_grounding_k{iv}.pkl'
    if os.path.exists(p): return pd.read_pickle(p)
    d=pd.read_csv(f'{G}klines_{iv}.csv',usecols=COLS)
    d['t']=pd.to_datetime(d.open_time,utc=True,format='ISO8601').dt.tz_localize(None)
    d=d.drop(columns='open_time').sort_values(['symbol','t']).reset_index(drop=True)
    d.to_pickle(p); return d
def registry():
    l=pd.read_csv(G+'listing.csv'); i=pd.read_csv(G+'instrument.csv').rename(columns={'id':'instrument_id'})
    m=l.merge(i,on='instrument_id'); return m
def members():
    u=pd.read_csv(G+'universe_member.csv'); r=registry()
    return u.merge(r,left_on='listing_id',right_on='id')
def eligible():
    m=members(); e=m[(m.interval=='1d')&(m.tier=='A')&(m.costs_modelled=='t')] if m.costs_modelled.dtype==object else m[(m.interval=='1d')&(m.tier=='A')&(m.costs_modelled)]
    return sorted(e.storage_symbol)
