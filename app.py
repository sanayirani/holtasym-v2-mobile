import json
from datetime import datetime, timedelta
from itertools import product
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_lightweight_charts import renderLightweightCharts
import yfinance as yf

st.set_page_config(page_title="HoltAsym_V2 Mobile", layout="wide")

st.markdown("""
<style>
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #eef2f6 !important;
    color: #0f172a !important;
  }
  .block-container {
    padding-top: 1rem;
    padding-bottom: 5rem;
    max-width: 850px;
  }
  label, p, span, div, h1, h2, h3 { color: #0f172a; }
  input[type="number"] {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #94a3b8 !important;
  }
  button[kind="secondary"] {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #94a3b8 !important;
  }
  .banner {
    padding: 14px; border-radius: 10px; font-weight: 800;
    font-size: 16px; text-align: center; margin: 10px 0;
  }
  .card {
    background: #ffffff !important; border: 1px solid #cbd5e1;
    border-radius: 10px; padding: 14px; margin-bottom: 10px;
    color: #0f172a !important;
  }
  .mono {
    font-family: monospace; font-size: 13px; font-weight: 700;
    line-height: 1.6; color: #0f172a !important;
  }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=120)
def load_nifty_history():
    df = yf.download("^NSEI", period="2y", interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Open', 'High', 'Low', 'Close']].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()

    m1 = yf.Ticker("^NSEI").history(period="5d", interval="1m")
    if not m1.empty:
        m1.index = m1.index.tz_convert("Asia/Kolkata").tz_localize(None)
        m1['TradeDate'] = m1.index.normalize()
        daily_1m = m1.groupby('TradeDate').agg(
            Open=('Open', 'first'), High=('High', 'max'),
            Low=('Low', 'min'), Close=('Close', 'last')
        ).dropna()
        for dt_idx, row in daily_1m.iterrows():
            if dt_idx not in df.index:
                df.loc[dt_idx] = row
        df = df.sort_index()

    tr = pd.concat([
        df['High'] - df['Low'],
        np.abs(df['High'] - df['Close'].shift()),
        np.abs(df['Low'] - df['Close'].shift())
    ], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    df['SMA10'] = df['Close'].rolling(10).mean()
    df['SMA125'] = df['Close'].rolling(125).mean()
    return df.iloc[130:].copy().reset_index()

def get_atm_ct(ref_dt, ref_px, side):
    strike = int(round(ref_px / 50.0) * 50)
    opt_t = "CE" if side == 1 else "PE"
    exp = ref_dt + timedelta(days=(1 - ref_dt.weekday()) % 7)
    while (exp - ref_dt).days < 12:
        exp += timedelta(days=7)
    dte = (exp - ref_dt).days
    dt_s = exp.strftime('%d-%b-%Y').upper()
    return f"NIFTY {dt_s} {strike} {opt_t} ({dte} DTE)"
def run_engine(df, live_spot=None):
    closes = np.asarray(df['Close'], dtype=float)
    atrs = np.asarray(df['ATR'], dtype=float)
    sma10 = np.asarray(df['SMA10'], dtype=float)
    sma125 = np.asarray(df['SMA125'], dtype=float)
    dates = pd.to_datetime(df['Date']).tolist()
    N = len(closes)

    al = (0.15, 0.25, 0.35, 0.45)
    bl = (0.10, 0.20, 0.30)
    ml = (0.40, 0.60, 0.75, 0.90)
    grid = list(product(al, bl, ml))
    p_fc, p_tr, p_up, p_dn = {}, {}, {}, {}

    for g_i, (a, b, m) in enumerate(grid):
        lvl, trd = closes.copy(), np.zeros(N)
        fcst = np.full(N, np.nan)
        for t in range(1, N):
            lvl[t] = a * closes[t] + (1 - a) * (lvl[t-1] + trd[t-1])
            trd[t] = b * (lvl[t] - lvl[t-1]) + (1 - b) * trd[t-1]
            if t + 1 < N:
                fcst[t + 1] = lvl[t] + trd[t]
        p_fc[g_i], p_tr[g_i] = fcst, trd
        p_up[g_i] = fcst + np.roll(atrs, 1) * m
        p_dn[g_i] = fcst - np.roll(atrs, 1) * m

    def opt_win(end_i, side):
        reg = (closes > sma10) if side == 1 else (closes < sma125)
        best_sc, best_g = -1e9, 18
        for g_i in range(len(grid)):
            fcst, trd = p_fc[g_i], p_tr[g_i]
            band = p_up[g_i] if side == 1 else p_dn[g_i]
            pos, e_px, days, pnls = 0, 0.0, 0, list()
            for i in range(max(2, end_i - 125), end_i):
                if pos != 0:
                    days += 1
                    ex = (closes[i] < fcst[i]) if side == 1 else (closes[i] > fcst[i])
                    if ex or days >= 5:
                        mv = (closes[i] - e_px) * side
                        dlt = np.clip(0.50 + 0.00032 * mv, 0.15, 0.85)
                        pnls.append((mv * dlt) - (days * 4.2) - 3.5)
                        pos, days = 0, 0
                if pos == 0:
                    v_ok = (trd[i] > 0 and trd[i] > trd[i-1]) if side == 1 else (trd[i] < 0 and trd[i] < trd[i-1])
                    if side == 1 and closes[i] > band[i] and reg[i] and v_ok:
                        pos, e_px, days = 1, closes[i], 0
                    elif side == -1 and closes[i] < band[i] and reg[i] and v_ok:
                        if (band[i] - closes[i]) <= atrs[i-1]:
                            pos, e_px, days = -1, closes[i], 0
            if len(pnls) >= 3:
                sc = float(np.mean(pnls) * np.sqrt(len(pnls)))
                if sc > best_sc:
                    best_sc, best_g = sc, g_i
        return best_g

    sim_s = 130
    ce_g, pe_g = np.zeros(N, dtype=int), np.zeros(N, dtype=int)
    curr_ce_g = opt_win(sim_s, 1)
    lock_cnt = 0
    for idx in range(sim_s, N):
        if idx > sim_s and dates[idx].month != dates[idx - 1].month:
            curr_ce_g = opt_win(idx, 1)
            lock_cnt = 1
        else:
            lock_cnt += 1
        ce_g[idx] = curr_ce_g

    for idx in range(max(sim_s, N - 30), N):
        pe_g[idx] = opt_win(idx, -1)

    now_dt = datetime.now()
    if now_dt.month != dates[-1].month:
        live_ce_g = opt_win(N, 1)
        lk_str = f"Day 1 of {now_dt.strftime('%b %Y')} (NEW!)"
    else:
        live_ce_g = ce_g[-1]
        lk_str = f"Day {lock_cnt} of {dates[-1].strftime('%b %Y')}"

    buf = 0.0005
    pos, e_px, e_dt, days, act_ct = 0, 0.0, None, 0, ""
    up_hist, dn_hist = np.full(N, np.nan), np.full(N, np.nan)

    for i in range(max(sim_s, N - 125), N):
        gc, gp = ce_g[i], pe_g[i]
        fc_c, tr_c, up_c = p_fc[gc][i], p_tr[gc], p_up[gc][i]
        fc_p, tr_p, dn_p = p_fc[gp][i], p_tr[gp], p_dn[gp][i]
        up_hist[i], dn_hist[i] = up_c, dn_p

        if i >= N - 25:
            ce_s = (closes[i] > up_c*(1+buf)) and (closes[i] > sma10[i]) and (tr_c[i] > 0) and (tr_c[i] > tr_c[i-1])
            pe_s = (closes[i] < dn_p*(1-buf)) and (closes[i] < sma125[i]) and (tr_p[i] < 0) and (tr_p[i] < tr_p[i-1]) and ((dn_p - closes[i]) <= atrs[i-1])
            if pos != 0:
                days += 1
                if (pos == 1 and (pe_s or closes[i] < fc_c*(1-buf) or days >= 5)) or \
                   (pos == -1 and (ce_s or closes[i] > fc_p*(1+buf) or days >= 5)):
                    pos, days, act_ct = 0, 0, ""
            if pos == 0:
                if ce_s and not pe_s:
                    pos, e_px, e_dt, days = 1, closes[i], dates[i], 0
                    act_ct = get_atm_ct(e_dt, e_px, 1)
                elif pe_s and not ce_s:
                    pos, e_px, e_dt, days = -1, closes[i], dates[i], 0
                    act_ct = get_atm_ct(e_dt, e_px, -1)

    a_c, b_c, m_c = grid[live_ce_g]
    a_p, b_p, m_p = grid[opt_win(N, -1)]

    def holt_nxt(a, b):
        sub = closes[-30:]
        lvl, trd = float(sub.item(0)), 0.0
        for v in sub[1:]:
            pl = lvl
            lvl = a * float(v) + (1 - a) * (pl + trd)
            trd = b * (lvl - pl) + (1 - b) * trd
        return lvl, trd, lvl + trd

    lc, tc, fc = holt_nxt(a_c, b_c)
    lp, tp, fp = holt_nxt(a_p, b_p)
    raw_up, raw_dn = fc + atrs[-1] * m_c, fp - atrs[-1] * m_p
    ce_tr, pe_tr = raw_up * (1 + buf), raw_dn * (1 - buf)
    pe_max = raw_dn - atrs[-1]
    ce_ex, pe_ex = fc * (1 - buf), fp * (1 + buf)

    ce_ref = live_spot if (live_spot and live_spot > ce_tr) else ce_tr
    pe_ref = live_spot if (live_spot and live_spot < pe_tr) else pe_tr
    ce_ct, pe_ct = get_atm_ct(now_dt, ce_ref, 1), get_atm_ct(now_dt, pe_ref, -1)

    b_txt, b_bg, b_fg = "STANDBY — ENTER 3:20 PM SPOT FOR LIVE SIGNAL", "#dbeafe", "#1e3a8a"
    if live_spot and live_spot > 0:
        lcl = a_c * live_spot + (1 - a_c) * (lc + tc)
        tcl = b_c * (lcl - lc) + (1 - b_c) * tc
        lpl = a_p * live_spot + (1 - a_p) * (lp + tp)
        tpl = b_p * (lpl - lp) + (1 - b_p) * tp

        ce_go = (live_spot > ce_tr) and (live_spot > sma10[-1]) and (tcl > 0) and (tcl > tc)
        pe_go = (pe_max <= live_spot < pe_tr) and (live_spot < sma125[-1]) and (tpl < 0) and (tpl < tp)
        ex_c = (pos == 1) and (live_spot < ce_ex or (days + 1) >= 5 or pe_go)
        ex_p = (pos == -1) and (live_spot > pe_ex or (days + 1) >= 5 or ce_go)

        if ex_c and pe_go:
            b_txt, b_bg, b_fg = f"EXIT CALL & SWITCH -> BUY {pe_ct}", "#b91c1c", "#ffffff"
        elif ex_p and ce_go:
            b_txt, b_bg, b_fg = f"EXIT PUT & SWITCH -> BUY {ce_ct}", "#15803d", "#ffffff"
        elif ex_c:
            b_txt, b_bg, b_fg = "ACTION: EXIT LONG CALL NOW!", "#c2410c", "#ffffff"
        elif ex_p:
            b_txt, b_bg, b_fg = "ACTION: EXIT LONG PUT NOW!", "#c2410c", "#ffffff"
        elif pos == 0 and ce_go:
            b_txt, b_bg, b_fg = f"ACTION: BUY {ce_ct} NOW!", "#15803d", "#ffffff"
        elif pos == 0 and pe_go:
            b_txt, b_bg, b_fg = f"ACTION: BUY {pe_ct} NOW!", "#b91c1c", "#ffffff"
        elif pos != 0:
            b_txt, b_bg, b_fg = f"HOLD OPEN TRADE (Session {days + 1}/5)", "#1d4ed8", "#ffffff"
        else:
            b_txt, b_bg, b_fg = "STAY FLAT — NO TRIGGER HIT", "#e2e8f0", "#0f172a"

    return {
        "dt": str(dates[-1].date()), "cl": closes[-1], "s10": sma10[-1], "s125": sma125[-1],
        "cp": f"A={a_c}, B={b_c}, M={m_c}", "pp": f"A={a_p}, B={b_p}, M={m_p}", "lk": lk_str,
        "fc": fc, "ru": raw_up, "ct": ce_tr, "ce": ce_ex, "tc": tc, "cc": ce_ct,
        "fp": fp, "rd": raw_dn, "pt": pe_tr, "pe": pe_ex, "pm": pe_max, "tp": tp, "pc": pe_ct,
        "pos": pos, "ac": act_ct, "dy": days, "ep": e_px, "ed": str(e_dt.date()) if e_dt else "-",
        "bt": b_txt, "bb": b_bg, "bf": b_fg, "up_h": up_hist, "dn_h": dn_hist
    }
st.markdown("### 📱 HoltAsym_V2 Mobile Terminal")
c1, c2 = st.columns((2, 1))
with c1:
    spot_in = st.number_input("3:20 PM IST NIFTY Spot (0 = Close Only)", min_value=0.0, value=0.0, step=5.0)
with c2:
    if st.button("↻ Refresh Data", use_container_width=True):
        st.cache_data.clear()

df_h = load_nifty_history()
r = run_engine(df_h, spot_in if spot_in > 0 else None)

st.caption(f"Last Confirmed Close: **{r['dt']} ({r['cl']:.2f})** | Strike: **ATM Nearest** | Expiry: **12–19 DTE**")
st.markdown(f"<div class='banner' style='background:{r['bb']};color:{r['bf']};'>{r['bt']}</div>", unsafe_allow_html=True)

if r["pos"] == 1:
    p_html = f"<span style='color:#15803d'>LONG CALL: {r['ac']}</span><br>Entry: {r['ed']} @ {r['ep']:.2f} (Day {r['dy']}/5) | Exit &lt; {r['ce']:.2f}"
elif r["pos"] == -1:
    p_html = f"<span style='color:#b91c1c'>LONG PUT: {r['ac']}</span><br>Entry: {r['ed']} @ {r['ep']:.2f} (Day {r['dy']}/5) | Exit &gt; {r['pe']:.2f}"
else:
    p_html = "FLAT — No Open Position (Waiting for 3:25 PM Trigger)"
st.markdown(f"<div class='card'><b>PORTFOLIO STATE</b><div class='mono'>{p_html}</div></div>", unsafe_allow_html=True)

col_ce, col_pe = st.columns(2)
with col_ce:
    st.markdown(f"""<div class='card'><b style='color:#15803d'>CALL ENGINE (10-SMA | Monthly)</b><div class='mono'>
    Lock Status : {r['lk']}<br>Params      : {r['cp']}<br>Daily 10-SMA: {r['s10']:.2f} (Vel {r['tc']:+.2f})<br>
    Forecast    : {r['fc']:.2f} | Up: {r['ru']:.2f}<br>
    <span style='color:#15803d'>BUY CE (+0.05): &gt; {r['ct']:.2f}</span><br>EXIT CE(-0.05): &lt; {r['ce']:.2f}<br>
    <u>{r['cc']}</u></div></div>""", unsafe_allow_html=True)

with col_pe:
    st.markdown(f"""<div class='card'><b style='color:#b91c1c'>PUT ENGINE (125-SMA | Daily)</b><div class='mono'>
    Roll Mode   : Daily Rolling (1d)<br>Params      : {r['pp']}<br>Daily 125SMA: {r['s125']:.2f} (Vel {r['tp']:+.2f})<br>
    Forecast    : {r['fp']:.2f} | Dn: {r['rd']:.2f}<br>
    <span style='color:#b91c1c'>BUY PE (-0.05): &lt; {r['pt']:.2f}</span><br>Max Cap (&gt;=): {r['pm']:.2f} | Ex: &gt; {r['pe']:.2f}<br>
    <u>{r['pc']}</u></div></div>""", unsafe_allow_html=True)

sub_df = df_h.iloc[-120:].copy()
up_s, dn_s = r["up_h"][-120:], r["dn_h"][-120:]
mid_s = (up_s + dn_s) * 0.5
# Compute Weekly (1W) Macro Cloud & Project Forward to Next Session
df_w = df_h.set_index('Date').resample('W-FRI').agg(
    {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
).dropna()
tr_w = pd.concat([
    df_w['High'] - df_w['Low'],
    np.abs(df_w['High'] - df_w['Close'].shift()),
    np.abs(df_w['Low'] - df_w['Close'].shift())
], axis=1).max(axis=1)
df_w['W_ATR'] = tr_w.rolling(14).mean().bfill()

ac_val, bc_val, mc_val = [float(x.split('=')[1]) for x in r['cp'].split(', ')]
ap_val, bp_val, mp_val = [float(x.split('=')[1]) for x in r['pp'].split(', ')]

wc, wc_trd = float(df_w['Close'].iloc[0]), 0.0
wp, wp_trd = float(df_w['Close'].iloc[0]), 0.0
w_up_s, w_dn_s = pd.Series(index=df_w.index, dtype=float), pd.Series(index=df_w.index, dtype=float)

for idx_w in range(len(df_w)):
    if idx_w > 0:
        plc, plp = wc, wp
        wc = ac_val * float(df_w['Close'].iloc[idx_w]) + (1 - ac_val) * (plc + wc_trd)
        wc_trd = bc_val * (wc - plc) + (1 - bc_val) * wc_trd
        wp = ap_val * float(df_w['Close'].iloc[idx_w]) + (1 - ap_val) * (plp + wp_trd)
        wp_trd = bp_val * (wp - plp) + (1 - bp_val) * wp_trd
    w_atr_v = float(df_w['W_ATR'].iloc[idx_w])
    w_up_s.iloc[idx_w] = (wc + wc_trd) + w_atr_v * mc_val
    w_dn_s.iloc[idx_w] = (wp + wp_trd) - w_atr_v * mp_val

# Align weekly bands to daily dates (shifted 1 week to prevent lookahead)
w_up_d = w_up_s.shift(1).reindex(pd.to_datetime(sub_df['Date']), method='ffill').bfill()
w_dn_d = w_dn_s.shift(1).reindex(pd.to_datetime(sub_df['Date']), method='ffill').bfill()

c_data, u_data, d_data, m_data, s10_data, s125_data = list(), list(), list(), list(), list(), list()
wu_data, wd_data = list(), list()
st.markdown("### 📱 HoltAsym_V2 Mobile Terminal")
c1, c2 = st.columns((2, 1))
with c1:
    spot_in = st.number_input("3:20 PM IST NIFTY Spot (0 = Close Only)", min_value=0.0, value=0.0, step=5.0)
with c2:
    if st.button("↻ Refresh Data", use_container_width=True):
        st.cache_data.clear()

df_h = load_nifty_history()
r = run_engine(df_h, spot_in if spot_in > 0 else None)

st.caption(f"Last Confirmed Close: **{r['dt']} ({r['cl']:.2f})** | Strike: **ATM Nearest** | Expiry: **12–19 DTE**")
st.markdown(f"<div class='banner' style='background:{r['bb']};color:{r['bf']};'>{r['bt']}</div>", unsafe_allow_html=True)

if r["pos"] == 1:
    p_html = f"<span style='color:#15803d'>LONG CALL: {r['ac']}</span><br>Entry: {r['ed']} @ {r['ep']:.2f} (Day {r['dy']}/5) | Exit &lt; {r['ce']:.2f}"
elif r["pos"] == -1:
    p_html = f"<span style='color:#b91c1c'>LONG PUT: {r['ac']}</span><br>Entry: {r['ed']} @ {r['ep']:.2f} (Day {r['dy']}/5) | Exit &gt; {r['pe']:.2f}"
else:
    p_html = "FLAT — No Open Position (Waiting for 3:25 PM Trigger)"
st.markdown(f"<div class='card'><b>PORTFOLIO STATE</b><div class='mono'>{p_html}</div></div>", unsafe_allow_html=True)

col_ce, col_pe = st.columns(2)
with col_ce:
    st.markdown(f"""<div class='card'><b style='color:#15803d'>CALL ENGINE (10-SMA | Monthly)</b><div class='mono'>
    Lock Status : {r['lk']}<br>Params      : {r['cp']}<br>Daily 10-SMA: {r['s10']:.2f} (Vel {r['tc']:+.2f})<br>
    Forecast    : {r['fc']:.2f} | Up: {r['ru']:.2f}<br>
    <span style='color:#15803d'>BUY CE (+0.05): &gt; {r['ct']:.2f}</span><br>EXIT CE(-0.05): &lt; {r['ce']:.2f}<br>
    <u>{r['cc']}</u></div></div>""", unsafe_allow_html=True)

with col_pe:
    st.markdown(f"""<div class='card'><b style='color:#b91c1c'>PUT ENGINE (125-SMA | Daily)</b><div class='mono'>
    Roll Mode   : Daily Rolling (1d)<br>Params      : {r['pp']}<br>Daily 125SMA: {r['s125']:.2f} (Vel {r['tp']:+.2f})<br>
    Forecast    : {r['fp']:.2f} | Dn: {r['rd']:.2f}<br>
    <span style='color:#b91c1c'>BUY PE (-0.05): &lt; {r['pt']:.2f}</span><br>Max Cap (&gt;=): {r['pm']:.2f} | Ex: &gt; {r['pe']:.2f}<br>
    <u>{r['pc']}</u></div></div>""", unsafe_allow_html=True)

sub_df = df_h.iloc[-120:].copy()
up_s, dn_s = r["up_h"][-120:], r["dn_h"][-120:]
mid_s = (up_s + dn_s) * 0.5

# Compute Weekly (1W) Macro Cloud
df_w = df_h.set_index('Date').resample('W-FRI').agg(
    {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
).dropna()
tr_w = pd.concat([
    df_w['High'] - df_w['Low'],
    np.abs(df_w['High'] - df_w['Close'].shift()),
    np.abs(df_w['Low'] - df_w['Close'].shift())
], axis=1).max(axis=1)
df_w['W_ATR'] = tr_w.rolling(14).mean().bfill()

ac_val, bc_val, mc_val = [float(x.split('=')[1]) for x in r['cp'].split(', ')]
ap_val, bp_val, mp_val = [float(x.split('=')[1]) for x in r['pp'].split(', ')]

wc, wc_trd = float(df_w['Close'].iloc[0]), 0.0
wp, wp_trd = float(df_w['Close'].iloc[0]), 0.0
w_up_s = pd.Series(index=df_w.index, dtype=float)
w_dn_s = pd.Series(index=df_w.index, dtype=float)

for idx_w in range(len(df_w)):
    if idx_w > 0:
        plc, plp = wc, wp
        wc = ac_val * float(df_w['Close'].iloc[idx_w]) + (1 - ac_val) * (plc + wc_trd)
        wc_trd = bc_val * (wc - plc) + (1 - bc_val) * wc_trd
        wp = ap_val * float(df_w['Close'].iloc[idx_w]) + (1 - ap_val) * (plp + wp_trd)
        wp_trd = bp_val * (wp - plp) + (1 - bp_val) * wp_trd
    w_atr_v = float(df_w['W_ATR'].iloc[idx_w])
    w_up_s.iloc[idx_w] = (wc + wc_trd) + w_atr_v * mc_val
    w_dn_s.iloc[idx_w] = (wp + wp_trd) - w_atr_v * mp_val

w_up_d = w_up_s.shift(1).reindex(pd.to_datetime(sub_df['Date']), method='ffill').bfill()
w_dn_d = w_dn_s.shift(1).reindex(pd.to_datetime(sub_df['Date']), method='ffill').bfill()

c_data, u_data, d_data, m_data, s10_data, s125_data = list(), list(), list(), list(), list(), list()
wu_data, wd_data = list(), list()

for k in range(len(sub_df)):
    dt_s = str(pd.to_datetime(sub_df['Date'].iloc[k]).date())
    c_val = float(sub_df['Close'].iloc[k])
    c_data.append({
        "time": dt_s,
        "open": float(sub_df['Open'].iloc[k]),
        "high": float(sub_df['High'].iloc[k]),
        "low": float(sub_df['Low'].iloc[k]),
        "close": c_val
    })
    if not np.isnan(up_s[k]) and not np.isnan(dn_s[k]):
        u_data.append({"time": dt_s, "value": float(up_s[k])})
        d_data.append({"time": dt_s, "value": float(dn_s[k])})
        m_data.append({"time": dt_s, "value": float(mid_s[k])})
    wu_data.append({"time": dt_s, "value": float(w_up_d.iloc[k])})
    wd_data.append({"time": dt_s, "value": float(w_dn_d.iloc[k])})
    s10_data.append({"time": dt_s, "value": float(sub_df['SMA10'].iloc[k])})
    s125_val = float(sub_df['SMA125'].iloc[k])
    if abs(s125_val - c_val) < 800:
        s125_data.append({"time": dt_s, "value": s125_val})

last_dt = pd.to_datetime(sub_df['Date'].iloc[-1])
next_dt = last_dt + timedelta(days=1)
while next_dt.weekday() >= 5:
    next_dt += timedelta(days=1)
nxt_s = str(next_dt.date())

u_data.append({"time": nxt_s, "value": float(r["ru"])})
d_data.append({"time": nxt_s, "value": float(r["rd"])})
m_data.append({"time": nxt_s, "value": float((r["ru"] + r["rd"]) * 0.5)})
wu_data.append({"time": nxt_s, "value": float(w_up_s.iloc[-1])})
wd_data.append({"time": nxt_s, "value": float(w_dn_s.iloc[-1])})

st.markdown(
    "<div style='font-size:12px;font-weight:700;color:#0f172a;margin:6px 0;'>"
    "<span style='color:#ab47bc;'>&#9632; Weekly Cloud</span> &nbsp;"
    "<span style='color:#42a5f5;'>&#9632; Daily Cloud (+Forward)</span> &nbsp;"
    "<span style='color:#263238;'>&#8212; Midpoint (MR)</span> &nbsp;"
    "<span style='color:#1565c0;'>&#8212; 10-SMA</span> &nbsp;"
    "<span style='color:#ef6c00;'>&#8212; 125-SMA</span>"
    "</div>",
    unsafe_allow_html=True
)

chart_opts = {
    "height": 420,
    "layout": {"background": {"type": "solid", "color": "#ffffff"}, "textColor": "#0f172a"},
    "grid": {"vertLines": {"color": "#f1f5f9"}, "horzLines": {"color": "#f1f5f9"}},
    "rightPriceScale": {"borderColor": "#cbd5e1", "autoScale": True},
    "timeScale": {"borderColor": "#cbd5e1", "rightOffset": 4},
    "handleScroll": {"horzTouchDrag": True, "vertTouchDrag": True},
    "handleScale": {"pinch": True, "axisPressedMouseMove": True, "axisTouchDrag": True}
}

series_list = [
    {
        "type": "Area",
        "data": wu_data,
        "options": {
            "topColor": "rgba(171, 71, 188, 0.14)",
            "bottomColor": "rgba(171, 71, 188, 0.14)",
            "lineColor": "rgba(171, 71, 188, 0.55)",
            "lineWidth": 1,
            "priceLineVisible": False
        }
    },
    {
        "type": "Area",
        "data": wd_data,
        "options": {
            "topColor": "#ffffff",
            "bottomColor": "#ffffff",
            "lineColor": "rgba(171, 71, 188, 0.55)",
            "lineWidth": 1,
            "priceLineVisible": False
        }
    },
    {
        "type": "Area",
        "data": u_data,
        "options": {
            "topColor": "rgba(66, 165, 245, 0.25)",
            "bottomColor": "rgba(66, 165, 245, 0.25)",
            "lineColor": "rgba(66, 165, 245, 0.75)",
            "lineWidth": 1,
            "priceLineVisible": False
        }
    },
    {
        "type": "Area",
        "data": d_data,
        "options": {
            "topColor": "#ffffff",
            "bottomColor": "#ffffff",
            "lineColor": "rgba(66, 165, 245, 0.75)",
            "lineWidth": 1,
            "priceLineVisible": False
        }
    },
    {
        "type": "Line",
        "data": m_data,
        "options": {"color": "#263238", "lineWidth": 2, "priceLineVisible": False}
    },
    {
        "type": "Line",
        "data": s10_data,
        "options": {"color": "#1565c0", "lineWidth": 1, "priceLineVisible": False}
    },
    {
        "type": "Line",
        "data": s125_data,
        "options": {"color": "#ef6c00", "lineWidth": 2, "priceLineVisible": False}
    },
    {
        "type": "Candlestick",
        "data": c_data,
        "options": {
            "upColor": "#16a34a",
            "downColor": "#dc2626",
            "borderVisible": False,
            "wickUpColor": "#16a34a",
            "wickDownColor": "#dc2626"
        }
    }
]

renderLightweightCharts([{"chart": chart_opts, "series": series_list}], key="holtasym_tv_chart")
st.markdown("<div style='height: 75px;'></div>", unsafe_allow_html=True)
