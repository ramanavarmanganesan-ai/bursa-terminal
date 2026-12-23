import math, os, re, shutil
from pathlib import Path
from urllib.parse import quote
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import feedparser

T = 0.005  # Bursa tick size below RM1 (used by original screener/backtest)
LOG = Path(__file__).with_name("signals_log.csv")
PORT = Path(__file__).with_name("portfolio_log.csv")
RED = r"pn17|gn3|suspen|fraud|macc|probe|raid|default|winding|placement|rights issue|unusual market|tax bill|\bsuit\b|covenant|sukuk default|miss\w* .{0,30}payment|auditor.{0,15}resign|\buma\b|net loss|lawsuit|freez"
GOOD = r"contract|award|secures|profit (up|rise|jump)|dividend|acqui|partnership|buyback"

LABELS = {
    "0138.KL": "Zetrix AI",
    "1155.KL": "Maybank",
    "5347.KL": "Tenaga Nasional",
    "7113.KL": "Top Glove",
    "5296.KL": "MR DIY",
    "0166.KL": "Inari Amertron",
    "7095.KL": "Pantech Group",
    "7277.KL": "Dialog Group",
    "5225.KL": "IHH Healthcare",
    "6888.KL": "Axiata Group",
}

st.set_page_config("Bursa Terminal", layout="wide")

st.markdown(
    """
    <style>
      [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
      .block-container { padding-top: 1.15rem; padding-bottom: 2rem; max-width: 1380px; }
      [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; font-size: 1.35rem; }
      [data-testid="stMetricDelta"] { font-variant-numeric: tabular-nums; }
      div[data-testid="stExpander"] { border: 1px solid rgba(148,163,184,0.22); border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

down = lambda p: round(math.floor(p / T + 1e-9) * T, 3)
up = lambda p: round(math.ceil(p / T - 1e-9) * T, 3)

def bursa_tick(p):
    if p < 1.0:
        return 0.005
    if p < 10.0:
        return 0.01
    if p < 100.0:
        return 0.02
    return 0.10

def down_t(p, tick):
    return round(math.floor(p / tick + 1e-9) * tick, 3)

def up_t(p, tick):
    return round(math.ceil(p / tick - 1e-9) * tick, 3)

top_l, top_r = st.columns([5, 1])
with top_l:
    st.title("Bursa terminal")
with top_r:
    if st.button("Refresh data", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.expander("Terminal Parameters (Screener, Risk & Fees)", expanded=False):
    r1 = st.columns(5)
    min_px = r1[0].number_input("Lowest price (RM)", 0.05, 0.90, 0.15, 0.05)
    min_val = r1[1].number_input("Min daily value traded (RM)", 50000, 10000000, 300000, 50000)
    sm = r1[2].slider("Stop loss (x ATR)", 1.0, 3.0, 1.5, 0.1)
    rr = r1[3].slider("Reward : risk", 1.0, 4.0, 2.0, 0.5)
    hold = r1[4].slider("Hard max holding days", 3, 30, 10)

    r2 = st.columns(4)
    brok = r2[0].number_input("Brokerage %", 0.0, 1.0, 0.10, 0.01)
    min_brok = r2[1].number_input("Minimum brokerage (RM)", 0.0, 50.0, 8.0, 1.0)
    risk_rm = r2[2].number_input("Max loss per trade (RM)", 50, 100000, 200, 50)
    pct_fee = (brok * 1.08 + 0.0324 + 0.1) / 100

def fees(v):
    return (max(v * brok / 100, min_brok) + min(v * 0.0003, 1000)) * 1.08 + min(math.ceil(v / 1000), 1000)

@st.cache_data(ttl=86400, show_spinner=False)
def stock_label(sym, fallback_name=None):
    if fallback_name and fallback_name != sym:
        return f"{sym} — {fallback_name}"
    if sym in LABELS:
        return f"{sym} — {LABELS[sym]}"
    try:
        info = yf.Ticker(sym).info or {}
        nm = info.get("shortName") or info.get("longName")
        if nm:
            return f"{sym} — {nm}"
    except Exception:
        pass
    return sym

@st.cache_data(ttl=3600, show_spinner="Finding stocks below RM1...")
def universe(lo):
    Q = yf.EquityQuery
    q = Q("and", [Q("eq", ["region", "my"]), Q("btwn", ["intradayprice", lo, 0.995]),
                  Q("gt", ["avgdailyvol3m", 300000])])
    out = {}
    for off in range(0, 1500, 250):
        rows = yf.screen(q, offset=off, size=250).get("quotes", [])
        for r in rows:
            if re.fullmatch(r"\d{4}\.KL", r["symbol"]):
                out[r["symbol"]] = r.get("longName") or r.get("shortName") or LABELS.get(r["symbol"], r["symbol"])
        if len(rows) < 250:
            break
    return out

@st.cache_data(ttl=900, show_spinner="Downloading 5 years of prices...")
def prices(syms):
    raw = yf.download(list(syms), period="5y", group_by="ticker", auto_adjust=False, progress=False)
    now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur")
    out = {}
    for x in syms:
        if isinstance(raw.columns, pd.MultiIndex):
            if x not in raw.columns.get_level_values(0):
                continue
            d = raw[x].dropna()
        else:
            d = raw.dropna()
        if now.hour * 60 + now.minute < 1035:
            d = d[d.index.date < now.date()]
        if len(d) > 60:
            out[x] = d
    return out

@st.cache_data(ttl=900, show_spinner="Fetching stock history...")
def fetch_single(sym):
    tk = yf.Ticker(sym)
    d = tk.history(period="2y", auto_adjust=False).dropna()
    name = LABELS.get(sym, sym)
    try:
        info = tk.info or {}
        name = info.get("longName") or info.get("shortName") or name
    except Exception:
        pass
    return d, name

def analyse(d):
    h, l, c, v = d.High, d.Low, d.Close, d.Volume
    e20, e50 = c.ewm(span=20).mean(), c.ewm(span=50).mean()
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
    g = c.diff()
    rsi = 100 - 100 / (1 + g.clip(lower=0).ewm(alpha=1/14).mean() / (-g.clip(upper=0)).ewm(alpha=1/14).mean())
    vr = v / v.shift().rolling(20).mean()
    base = (((c * v).rolling(20).median() >= min_val) & c.between(min_px, 0.995) & (e20 > e50)
            & (c > e50) & (c.pct_change() < 0.15) & (rsi < 75))
    base.iloc[:60] = False
    return atr, vr, {
        "Breakout": base & (c > h.shift().rolling(20).max()) & (vr >= 2),
        "Pullback": base & (l.rolling(3).min() <= e20 * 1.01) & (c > h.shift()) & rsi.between(45, 65) & (vr >= 1.2),
    }

def trade(d, i, a, sm, rr, hold):
    if i + 1 >= len(d) or not a > 0:
        return None
    c = d.Close.iat[i]
    e = up(d.Open.iat[i + 1]) + T
    if e > max(down(c * 1.03), c + T) + 1e-9:
        return None
    sl = down(min(e - sm * a, e - 2 * T))
    tp = up(e + rr * (e - sl))
    last = min(i + hold, len(d) - 1)
    for j in range(i + 1, last + 1):
        if d.Low.iat[j] <= sl:
            x, how = min(d.Open.iat[j], sl) - T, "SL"
            break
        if d.High.iat[j] >= tp:
            x, how = max(d.Open.iat[j], tp), "TP"
            break
    else:
        if last < i + hold:
            return dict(how="OPEN", ret=d.Close.iat[last] / e - 1, days=last - i)
        x, how, j = d.Close.iat[last] - T, "TIME", last
    return dict(how=how, ret=x / e - 1 - 2 * pct_fee, days=j - i)

@st.cache_data(show_spinner="Backtesting...")
def backtest(data, settings):
    rows = []
    for sym, d in data.items():
        atr, _, sig = analyse(d)
        for name, sg in sig.items():
            free = 0
            for i in np.flatnonzero(sg.values):
                if i < free:
                    continue
                t = trade(d, i, atr.iat[i], sm, rr, hold)
                if t and t["how"] != "OPEN":
                    rows.append(dict(sym=sym, strat=name, date=d.index[i], **t))
                    free = i + t["days"] + 1
    return pd.DataFrame(rows, columns=["sym", "strat", "date", "how", "ret", "days"])

def stats(t):
    if t.empty:
        return dict(trades=0, win_pct=0.0, avg_net_pct=0.0, profit_factor=0.0)
    loss = -t.ret[t.ret < 0].sum()
    return dict(
        trades=len(t),
        win_pct=round((t.ret > 0).mean() * 100, 1),
        avg_net_pct=round(t.ret.mean() * 100, 2),
        profit_factor=round(t.ret[t.ret > 0].sum() / loss, 2) if loss else 0.0,
    )

@st.cache_data(ttl=900)
def macro():
    tickers = {
        "FBM KLCI": "^KLSE", "S&P 500": "^GSPC", "Hang Seng": "^HSI", "VIX": "^VIX",
        "Brent oil": "BZ=F", "Gold": "GC=F", "USD/MYR": "MYR=X",
    }
    out = {}
    for n, t in tickers.items():
        c = yf.Ticker(t).history(period="6mo").Close.dropna()
        if len(c) > 50:
            out[n] = (c.iat[-1], (c.iat[-1] / c.iat[-2] - 1) * 100, c.iat[-1] > c.tail(50).mean())
    return out

@st.cache_data(ttl=1800)
def news(q):
    url = f"https://news.google.com/rss/search?q={quote(q + ' when:14d')}&hl=en-MY&gl=MY&ceid=MY:en"
    return [(e.title, e.link) for e in feedparser.parse(url).entries[:8]]

def tag(title):
    t = title.lower()
    return "RED" if re.search(RED, t) else "GOOD" if re.search(GOOD, t) else "INFO"

def show_news(items):
    if not items:
        st.write("No headlines found. Check Bursa announcements yourself.")
    for title, link in items:
        tg = tag(title)
        icon = "🚨" if tg == "RED" else "🟢" if tg == "GOOD" else "⚪"
        st.markdown(f"{icon} **[{tg}]** [{title}]({link})")

def render_chart(close_s, ema20_s, ema50_s, levels=None):
    df = pd.DataFrame({
        "Date": close_s.index,
        "Close": close_s.values,
        "EMA20": ema20_s.values,
        "EMA50": ema50_s.values,
    })
    melted = df.melt("Date", var_name="Series", value_name="Price")
    base = alt.Chart(melted).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Price:Q", scale=alt.Scale(zero=False), title="MYR"),
        color=alt.Color("Series:N", legend=alt.Legend(orient="top")),
        tooltip=["Date:T", "Series:N", alt.Tooltip("Price:Q", format=".3f")],
    )
    layers = [base]
    if levels:
        lvl_df = pd.DataFrame([{"Level": k, "Price": v} for k, v in levels.items()])
        rules = alt.Chart(lvl_df).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(
            y="Price:Q",
            color=alt.Color("Level:N", scale=alt.Scale(
                domain=["Entry", "SL", "TP"],
                range=["#38bdf8", "#f87171", "#4ade80"],
            )),
            tooltip=["Level:N", alt.Tooltip("Price:Q", format=".3f")],
        )
        layers.append(rules)
    st.altair_chart(alt.layer(*layers).properties(height=320).interactive(), use_container_width=True)

def position_advice(px, entry, sl, tp, e20_v, e50_v, rsi_v, days_held, max_hold, red_hit, atr_v):
    reasons = []
    if red_hit:
        reasons.append("RED news")
    if px <= sl:
        return "EXIT NOW", max(0, max_hold - days_held), ["Breached stop loss"] + reasons
    if px >= tp:
        return "TAKE PROFIT", 0, ["Reached target"] + reasons
    if days_held >= max_hold:
        return "TIME EXIT", 0, [f"Hit {max_hold}d ceiling"] + reasons
    if red_hit:
        return "TRIM / EXIT", 1, reasons

    trend_ok = (e20_v > e50_v) and (px >= e20_v * 0.99)
    dist_to_tp = max(0.0, tp - px)
    est_days = int(np.clip(math.ceil(dist_to_tp / max(atr_v * 0.5, 1e-6)), 1, max(1, max_hold - days_held)))

    if rsi_v >= 72 and px > entry:
        return "TRAIL / TRIM", min(2, est_days), ["Overbought RSI"]
    if not trend_ok:
        reasons.append("Lost EMA20/50 support")
        return "REVIEW / CUT", min(2, max(1, max_hold - days_held)), reasons
    return "HOLD", est_days, ["Trend intact"]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, input, button {font-family:'IBM Plex Sans',sans-serif}
.stApp {background:#F3F5F8; color:#14273D}
header[data-testid="stHeader"] {background:transparent}
h1 {font-size:1.6rem!important; border-bottom:3px solid #14273D; padding-bottom:.5rem!important}
[data-testid="stMetric"] {background:#fff; border:1px solid #D8DEE8; border-radius:4px; padding:.6rem .8rem}
[data-testid="stMetricValue"] {font-size:1.15rem}
.stTabs [data-baseweb="tab-list"] {background:#fff; border-bottom:1px solid #D8DEE8; gap:1.4rem; padding:0 .8rem}
</style>""", unsafe_allow_html=True)


def save(df, path):
    """Atomic write that keeps the previous file as .bak."""
    if path.exists():
        shutil.copy(path, f"{path}.bak")
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

port_cols = ["id", "entry_date", "sym", "name", "lots", "entry_px", "sl_px", "tp_px", "strat", "status", "exit_date", "exit_px", "pnl_rm", "note"]
if PORT.exists():
    port = pd.read_csv(PORT)
    for col in port_cols:
        if col not in port.columns:
            port[col] = None
    port = port[port_cols]
else:
    port = pd.DataFrame(columns=port_cols)

m = macro()
score = sum(m[k][2] for k in ("FBM KLCI", "S&P 500", "Hang Seng") if k in m)
score += ("VIX" in m and m["VIX"][0] < 20) + ("USD/MYR" in m and not m["USD/MYR"][2])
mood = "Risk-on" if score >= 4 else "Neutral" if score >= 2 else "Risk-off"
{"Risk-on": st.success, "Neutral": st.warning, "Risk-off": st.error}[mood](
    f"Market mood: {mood} ({score}/5 — based on 50-day MA, VIX < 20, USD/MYR < 50-day MA)"
)
for col, (n, (p, ch, _)) in zip(st.columns(max(len(m), 1)), m.items()):
    col.metric(n, f"{p:,.2f}", f"{ch:+.2f}%")

try:
    names = universe(min_px)
except Exception as ex:
    st.warning(f"Stock screener failed: {ex}")
    names = {}
watch = Path(__file__).with_name("watchlist.txt")
watch_list = [x.strip() for x in watch.read_text().splitlines() if x.strip()] if watch.exists() else []
if not names:
    seed_codes = watch_list or list(LABELS.keys())
    names = {x: LABELS.get(x, x) for x in seed_codes}
if not names:
    st.error("No stocks loaded. Add watchlist.txt with codes such as 0138.KL, one per line, then refresh.")
    st.stop()

cols = ["date", "sym", "strat", "verdict", "sm", "rr", "hold", "entry", "sl", "tp", "why", "mood"]
log = pd.read_csv(LOG, parse_dates=["date"]) if LOG.exists() else pd.DataFrame(columns=cols)
open_syms = set(port[port["status"] == "OPEN"]["sym"].dropna()) if not port.empty else set()
data = prices(tuple(sorted(set(names) | set(log.sym) | open_syms)))
if not data:
    st.error("No price data came back. Wait a few minutes, then press Refresh data.")
    st.stop()

bt = backtest(data, (sm, rr, hold, min_px, min_val, pct_fee))
end = max(d.index[-1] for d in data.values())
cut = end - pd.DateOffset(months=18)

passed = {}
for name in ("Breakout", "Pullback"):
    t = bt[bt.strat == name]
    old, new = stats(t[t.date < cut]), stats(t[t.date >= cut])
    passed[name] = old["avg_net_pct"] > 0 and new["avg_net_pct"] > 0 and new["profit_factor"] >= 1.2 and new["trades"] >= 30

picks = []
for sym, d in data.items():
    if sym not in names or d.index[-1] != end:
        continue
    atr, vr, sig = analyse(d)
    for name, sg in sig.items():
        if not sg.iat[-1]:
            continue
        c = round(float(d.Close.iat[-1]), 3)
        e = round(c + T, 3)
        sl = down(min(e - sm * atr.iat[-1], e - 2 * T))
        clean = re.sub(r"\b(Berhad|Bhd)\b\.?", "", names[sym]).strip()
        red = any(tag(x) == "RED" for x, _ in news(f'"{clean}" Malaysia'))
        why = [w for w, bad in (("strategy fails backtest", not passed[name]),
                                ("market risk-off", mood == "Risk-off"), ("red-flag news", red)) if bad]
        own = bt[(bt.sym == sym) & (bt.strat == name)]
        wins = bt[(bt.strat == name) & (bt.how == "TP")].days
        picks.append(dict(
            verdict="WATCH" if why else "BUY", code=sym, name=names[sym], setup=name,
            entry=e, max_buy=max(down(c * 1.03), e), sl=sl, tp=up(e + rr * (e - sl)),
            typical_days_to_tp=int(wins.median()) if len(wins) else None, max_days=hold,
            volume_x=round(float(vr.iat[-1]), 1),
            own_history=f"{(own.ret > 0).sum()}/{len(own)} won", why=", ".join(why),
        ))

new_rows = pd.DataFrame([
    dict(date=end, sym=p["code"], strat=p["setup"], verdict=p["verdict"], sm=sm, rr=rr, hold=hold, entry=p["entry"], sl=p["sl"], tp=p["tp"], why=p["why"], mood=mood)
    for p in picks
], columns=cols)
log = pd.concat([log, new_rows]).drop_duplicates(["date", "sym", "strat"])
save(log, LOG)

categories = {
    "Screened Sub-RM1 (Live)": sorted(names.keys()),
    "Watchlist (watchlist.txt)": sorted(watch_list) if watch_list else sorted(names.keys()),
    "Curated Starter List": sorted(LABELS.keys()),
    "Logged Signals": sorted(set(log["sym"].dropna())) if not log.empty else sorted(names.keys()),
}

t_desk, t0, t1, t_pos, t2, t3, t4 = st.tabs(["Desk", "Analyzer", "Today's signals", "Positions and journal", "Backtest", "Signal record", "News"])

with t0:
    st.caption("Pick from a category dropdown or enter any 4-digit code. Entry, SL, and TP stay locked until safety gates pass.")
    col_cat, col_stock, col_custom = st.columns([2, 3, 2])
    cat = col_cat.selectbox("Category", list(categories.keys()))
    pool = categories[cat] or sorted(names.keys())
    picked = col_stock.selectbox("Select stock", pool, format_func=lambda x: stock_label(x, names.get(x)))
    custom_raw = col_custom.text_input("Optional: type 4-digit code", placeholder="e.g. 5347").strip().upper()
    sym_in = (f"{custom_raw}.KL" if re.fullmatch(r"\d{4}", custom_raw) else custom_raw) if custom_raw else picked

    if sym_in in data and sym_in in names:
        sd, sname = data[sym_in], names[sym_in]
    else:
        try:
            sd, sname = fetch_single(sym_in)
        except Exception as ex:
            sd, sname = pd.DataFrame(), sym_in
            st.error(f"Could not fetch {sym_in}: {ex}")

    if sd.empty or len(sd) < 60:
        st.warning(f"Not enough price history for `{sym_in}`. Choose another counter or check the Bursa `.KL` code.")
    else:
        h, l, c, v = sd.High, sd.Low, sd.Close, sd.Volume
        e20 = c.ewm(span=20).mean()
        e50 = c.ewm(span=50).mean()
        atr_s = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
        g = c.diff()
        rsi_s = 100 - 100 / (1 + g.clip(lower=0).ewm(alpha=1/14).mean() / (-g.clip(upper=0)).ewm(alpha=1/14).mean())
        vr_s = v / v.shift().rolling(20).mean()

        px = float(c.iat[-1])
        prev_px = float(c.iat[-2])
        chg_pct = (px / prev_px - 1) * 100
        tick = bursa_tick(px)
        e20_v, e50_v = float(e20.iat[-1]), float(e50.iat[-1])
        atr_v = float(atr_s.iat[-1]) if pd.notna(atr_s.iat[-1]) else tick * 2
        rsi_v = float(rsi_s.iat[-1]) if pd.notna(rsi_s.iat[-1]) else 50.0
        vr_v = float(vr_s.iat[-1]) if pd.notna(vr_s.iat[-1]) else 1.0
        hi52 = float(h.tail(252).max())
        lo52 = float(l.tail(252).min())
        val_med = float((c * v).rolling(20).median().iat[-1])

        clean_name = re.sub(r"\b(Berhad|Bhd)\b\.?", "", sname).strip()
        stock_news = news(f'"{clean_name}" Malaysia')
        red_hit = any(tag(x) == "RED" for x, _ in stock_news)
        good_hit = any(tag(x) == "GOOD" for x, _ in stock_news)

        trend_ok = (e20_v > e50_v) and (px > e50_v)
        liq_ok = val_med >= min_val
        rsi_ok = 40 <= rsi_v <= 70
        news_ok = not red_hit
        macro_ok = mood != "Risk-off"
        all_clear = trend_ok and liq_ok and rsi_ok and news_ok and macro_ok

        if red_hit:
            st.error(f"🛑 SIFU VERDICT: BLOCKED — Red-flag news detected for {sname} ({sym_in}). Entry, SL, and TP are locked.")
        elif all_clear:
            st.success(f"✅ SIFU VERDICT: READY — {sname} ({sym_in}) passes trend, liquidity, RSI, news, and macro gates.")
        else:
            st.warning(f"⚠️ SIFU VERDICT: HOLD / WATCH — {sname} ({sym_in}) has unpassed safety gate(s). Review before acting.")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Last close", f"RM {px:.3f}", f"{chg_pct:+.2f}%")
        k2.metric("Trend (EMA20/50)", "Uptrend" if e20_v > e50_v else "Downtrend", f"{((e20_v/e50_v)-1)*100:+.1f}%")
        k3.metric("RSI (14)", f"{rsi_v:.1f}", "Overbought" if rsi_v >= 70 else "Oversold" if rsi_v <= 30 else "Normal")
        k4.metric("Volume vs 20d", f"{vr_v:.2f}x", "High" if vr_v >= 1.5 else "Normal")
        k5.metric("52W Range", f"{lo52:.3f} - {hi52:.3f}", f"{((px/hi52)-1)*100:+.1f}% from high")

        st.divider()
        allow_plan = st.checkbox(
            "Unlock Entry, SL, TP & Lot Planner (auto-enabled only when all gates pass)",
            value=all_clear,
            key=f"unlock_{sym_in}_{all_clear}", disabled=red_hit,
        )

        levels = None; allow_plan = allow_plan and not red_hit
        if allow_plan:
            entry = up_t(px + tick, tick)
            sl = max(tick, down_t(min(entry - sm * atr_v, entry - 2 * tick), tick))
            tp = up_t(entry + rr * (entry - sl), tick)
            levels = {"Entry": entry, "SL": sl, "TP": tp}

        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Price & Moving Averages (120 sessions)")
            render_chart(c.tail(120), e20.tail(120), e50.tail(120), levels=levels)
            if re.fullmatch(r"\d{4}\.KL", sym_in):
                st.markdown(f"[Open {sym_in} on KLSE Screener](https://www.klsescreener.com/v2/stocks/view/{sym_in[:4]})")

        with right:
            st.markdown("#### Gatekeeper Checklist")
            checks = [
                ("Trend alignment", trend_ok, "Price & EMA20 above EMA50" if trend_ok else "Weak trend (below EMA50 or EMA20 < EMA50)"),
                ("Liquidity (20d med value)", liq_ok, f"RM {val_med:,.0f}/day (min RM {min_val:,.0f})"),
                ("Momentum / RSI", rsi_ok, f"RSI {rsi_v:.1f} ({'healthy 40-70' if rsi_ok else 'extended/weak'})"),
                ("News risk (14d)", news_ok, "RED flag headline found!" if red_hit else ("Positive catalyst found" if good_hit else "No red-flag headlines")),
                ("Macro backdrop", macro_ok, f"Market mood: {mood} ({score}/5)"),
            ]
            for label, ok, detail in checks:
                st.markdown(f"{'✅' if ok else '❌'} **{label}:** {detail}")
            st.markdown("#### Recent News")
            show_news(stock_news)

        st.markdown(f"#### Trade & Lot Planner (tick size RM {tick:.3f})")
        if not allow_plan:
            st.info("Entry, SL, TP, and lot sizing are **locked** because one or more safety gates did not pass. Check the box above only if you want to simulate manually.")
        else:
            per_share_risk = max(tick, entry - sl + tick)
            fit = max(1, int(risk_rm // (per_share_risk * 100)))
            lots = st.number_input(
                f"Lots (100 shares each) for {sym_in}. Max loss RM {risk_rm} allows ~{fit}",
                1, 100000, fit, key=f"lots_{sym_in}",
            )
            q = lots * 100
            cost = entry * q + fees(entry * q)

            entry_dt = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").normalize()
            if entry_dt.weekday() >= 5:
                entry_dt = entry_dt + pd.offsets.BDay(1)
            settle_dt = entry_dt + pd.offsets.BDay(2)
            est_runway = int(np.clip(math.ceil((tp - entry) / max(atr_v * 0.5, 1e-6)), 1, hold))
            est_exit_dt = entry_dt + pd.offsets.BDay(est_runway)

            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Planned Entry", f"RM {entry:.3f}", f"SL {sl:.3f} | TP {tp:.3f}")
            p2.metric("Capital needed", f"RM {cost:,.2f}", f"Settle ~{settle_dt:%d %b}")
            p3.metric("Net profit @ TP", f"RM {tp * q - fees(tp * q) - cost:,.2f}", f"RR {rr:.1f}x")
            p4.metric("Net loss @ SL", f"RM {cost - ((sl - tick) * q - fees((sl - tick) * q)):,.2f}", f"Cap {hold}d")
            p5.metric("Est. Runway", f"~{est_runway}d", f"By {est_exit_dt:%d %b}")

            if st.button("Bought — Log to My Positions", type="primary", key=f"buy_{sym_in}"):
                new_pos = pd.DataFrame([dict(
                    id=f"{sym_in}_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}",
                    entry_date=pd.Timestamp.now(tz="Asia/Kuala_Lumpur").strftime("%Y-%m-%d"),
                    sym=sym_in, name=sname, lots=int(lots), entry_px=entry, sl_px=sl, tp_px=tp,
                    strat="Sifu Plan", status="OPEN",
                )])
                port = pd.concat([port, new_pos], ignore_index=True)
                save(port, PORT)
                st.success(f"Logged {lots} lots of {sym_in} at RM {entry:.3f}.")
                st.rerun()


with t1:
    st.caption(f"Based on candles up to {end:%d %b %Y}. Orders are for the next trading session.")
    if not picks:
        st.info("No setup today. Holding cash is a valid result. Use the **Stock Analyzer (Sifu)** tab to pick from a category dropdown.")
    else:
        df = pd.DataFrame(picks).sort_values(["verdict", "volume_x"], ascending=[True, False])
        st.dataframe(df, hide_index=True)
        code = st.selectbox("Stock to plan", df.code.unique(), format_func=lambda x: stock_label(x, names.get(x)))
        p = df[df.code == code].iloc[0]
        if p.verdict != "BUY":
            st.warning(f"Not a buy: {p.why}")
        fit = int(risk_rm // ((p.entry - p.sl + T) * 100))
        if not fit:
            st.warning("Even 1 lot exceeds your max loss per trade.")
        lots = st.number_input(f"Lots (100 shares each). Your max loss allows about {fit}", 1, 100000, max(fit, 1))
        q = lots * 100
        cost = p.entry * q + fees(p.entry * q)
        a, b, c3, d4 = st.columns(4)
        a.metric("Capital needed", f"RM {cost:,.2f}")
        b.metric("Net profit at TP", f"RM {p.tp * q - fees(p.tp * q) - cost:,.2f}")
        c3.metric("Net loss at SL", f"RM {cost - (p.sl - T) * q + fees((p.sl - T) * q):,.2f}")
        d4.metric("Hard cap", f"{hold} trading days")
        st.line_chart(data[code].Close.tail(120))
        show_news(news(f'"{re.sub(r"(Berhad|Bhd)", "", names[code]).strip()}" Malaysia'))
        st.markdown(f"[Chart and announcements](https://www.klsescreener.com/v2/stocks/view/{code[:4]})")

with t2:
    for name, ok in passed.items():
        t = bt[bt.strat == name]
        st.subheader(f"{name}: {'passes' if ok else 'fails'}")
        st.table(pd.DataFrame([stats(t[t.date < cut]), stats(t[t.date >= cut])],
                              index=["Older years", "Last 18 months"]))


with t4:
    for heading, q in (("Malaysia", "Bursa Malaysia OR Bank Negara OPR OR Malaysia economy"),
                       ("Global", "global markets OR US Federal Reserve OR tariffs OR oil prices")):
        st.subheader(heading)
        show_news(news(q))

def review(r):
    d = data.get(r.sym)
    if d is None:
        d = fetch_single(r.sym)[0]
    if len(d) < 60:
        return dict(code=r.sym, action="NO DATA")
    c, px = d.Close, float(d.Close.iat[-1])
    since = d[d.index.date > pd.to_datetime(r.entry_date).date()]
    q, e, sl, tp = int(r.lots) * 100, float(r.entry_px), float(r.sl_px), float(r.tp_px)
    nm = LABELS.get(r.sym) or str(r.name)
    if nm == r.sym:
        nm = fetch_single(r.sym)[1]
    clean = re.sub(r"\b(Berhad|Bhd)\b\.?", "", nm).strip()
    red = any(tag(x) == "RED" for x, _ in news(f'"{clean}" Malaysia'))
    rsi_g = c.diff()
    rsi_v = 100 - 100 / (1 + rsi_g.clip(lower=0).ewm(alpha=1/14).mean().iat[-1] / (-rsi_g.clip(upper=0)).ewm(alpha=1/14).mean().iat[-1])
    action, left, why = position_advice(px, e, sl, tp, c.ewm(span=20).mean().iat[-1], c.ewm(span=50).mean().iat[-1],
                                        rsi_v, len(since), hold, red, analyse(d)[0].iat[-1])
    for day, x in since.iterrows():  # first intraday touch wins; stop assumed first
        if x.Low <= sl or x.High >= tp:
            hit = "STOP" if x.Low <= sl else "TARGET"
            action, left, why = f"{hit} TOUCHED", 0, [f"on {day:%d %b}, confirm with broker"]
            break
    tk = bursa_tick(px)
    be = up_t(e, bursa_tick(e))
    while be * q - fees(be * q) < e * q + fees(e * q):
        be = round(be + bursa_tick(be), 3)
    stop = sl
    if len(since) and since.Close.max() >= e + (e - sl):  # up 1R: trail, never lower
        trail = (since.Close.cummax() - sm * analyse(d)[0].reindex(since.index)).max()
        stop = down_t(max(sl, be, trail), tk)
    if red:
        call = "SELL: red-flag news"
    elif action == "STOP TOUCHED" or px <= stop:
        call = "SELL: stop reached"
    elif action == "TARGET TOUCHED" or px >= tp:
        call = "SELL: target reached"
    elif len(since) >= hold:
        call = "SELL: time limit"
    elif stop > sl:
        call = f"HOLD: raise stop to {stop:.3f}"
    else:
        call = "HOLD"
    if action == "REVIEW / CUT":
        why = why + ["trend is weak"]
    return dict(code=r.sym, action=call, sell_at=stop, break_even=be, tick_pct=round(tk / px * 100, 1), lots=int(r.lots), entry=e, last=round(px, 3), stop=sl, target=tp,
                open_pnl=round(px*q - fees(px*q) - e*q - fees(e*q), 2), risk_to_stop=round(max(px-sl, 0)*q, 2),
                value=round(px*q, 2), sessions=len(since), days_left=left, notes=", ".join(why))

port = port.astype(object)
opened = port[port.status == "OPEN"]
book = pd.DataFrame([review(r) for r in opened.itertuples()])
closed = port[port.status == "CLOSED"].copy()
closed["pnl_rm"] = pd.to_numeric(closed.pnl_rm, errors="coerce")
done = closed.dropna(subset=["pnl_rm"]).sort_values("exit_date")

def show_calls():
    for x in book.to_dict("records"):
        if x["action"] == "NO DATA":
            st.warning(f"{x['code']}: no price data, check it with your broker.")
            continue
        box = st.error if x["action"].startswith("SELL") else st.warning if "raise" in x["action"] else st.success
        text = (f"**{x['code']}: {x['action']}**. Last {x['last']:.3f}. Sell at or below {x['sell_at']:.3f}, "
                f"take profit at {x['target']:.3f}, break-even {x['break_even']:.3f}. {x['notes']}")
        if x["tick_pct"] > 3:
            text += f". One price step is {x['tick_pct']:.0f}%, so a stop may not fill"
        box(text)

with t_desk:
    for x in book.to_dict("records"):
        if x["action"].startswith("SELL"):
            st.toast(f"{x['code']}: {x['action']}")
    show_calls()
    total = lambda col: book[col].sum() if col in book else 0
    k = st.columns(5)
    k[0].metric("Buy signals", sum(p["verdict"] == "BUY" for p in picks))
    k[1].metric("Open positions", len(opened))
    k[2].metric("Market value", f"RM {total('value'):,.0f}")
    k[3].metric("Risk to stops", f"RM {total('risk_to_stop'):,.0f}")
    k[4].metric("Realised P&L", f"RM {done.pnl_rm.sum():,.2f}")
    st.subheader("Needs action")
    todo = book[book.action != "HOLD"] if len(book) else book
    if len(todo):
        st.dataframe(todo, hide_index=True, use_container_width=True)
    else:
        st.info("Nothing needs action on your open positions.")
    st.subheader("Signals for next session")
    if picks:
        st.dataframe(pd.DataFrame(picks), hide_index=True, use_container_width=True)
    else:
        st.info("No setup today. Holding cash is a valid position.")

with t_pos:
    st.subheader("Open positions")
    show_calls()
    st.dataframe(book, hide_index=True, use_container_width=True)
    if len(opened):
        with st.form("close"):
            f = st.columns(4)
            pid = f[0].selectbox("Position", opened.id.tolist())
            xp = f[1].number_input("Exit price (RM)", 0.0, 500.0, 0.0, 0.005, format="%.3f")
            xd = f[2].date_input("Exit date")
            note = f[3].text_input("Lesson or reason")
            if st.form_submit_button("Close position"):
                i = port.index[port.id == pid][0]
                q, e = int(port.at[i, "lots"]) * 100, float(port.at[i, "entry_px"])
                if xp <= 0 or xd < pd.to_datetime(port.at[i, "entry_date"]).date():
                    st.error("Enter an exit price above zero and a date on or after entry.")
                else:
                    pnl = round(xp*q - fees(xp*q) - e*q - fees(e*q), 2)
                    port.loc[i, ["status", "exit_date", "exit_px", "pnl_rm", "note"]] = ["CLOSED", str(xd), xp, pnl, note]
                    save(port, PORT); st.rerun()
    with st.expander("Add a position"):
        with st.form("add"):
            f = st.columns(6)
            s = f[0].text_input("Code").strip().upper()
            dt = f[1].date_input("Entry date")
            n = f[2].number_input("Lots", 1, 100000, 10)
            e, sl, tp = [f[j].number_input(t, 0.0, 500.0, 0.0, 0.005, format="%.3f") for j, t in ((3, "Entry"), (4, "Stop"), (5, "Target"))]
            if st.form_submit_button("Save position"):
                s = f"{s}.KL" if re.fullmatch(r"\d{4}", s) else s
                if not (s and 0 < sl < e < tp):
                    st.error("Need a code, and stop below entry below target.")
                else:
                    row = dict(id=f"{s}_{pd.Timestamp.now():%Y%m%d%H%M%S}", entry_date=str(dt), sym=s, name=names.get(s, s),
                               lots=n, entry_px=e, sl_px=sl, tp_px=tp, strat="Manual", status="OPEN")
                    save(pd.concat([port, pd.DataFrame([row])]), PORT); st.rerun()
    st.subheader("Trade journal")
    if len(done):
        r = done.pnl_rm / ((done.entry_px.astype(float) - done.sl_px.astype(float)) * done.lots.astype(int) * 100)
        k = st.columns(3)
        k[0].metric("Closed trades", len(done))
        k[1].metric("Win rate", f"{(done.pnl_rm > 0).mean():.0%}")
        k[2].metric("Average R", f"{r.mean():+.2f}")
        st.line_chart(done.pnl_rm.cumsum().reset_index(drop=True))
    st.dataframe(closed, hide_index=True, use_container_width=True)
    st.download_button("Back up positions", port.to_csv(index=False), "portfolio_log.csv")
    up_file = st.file_uploader("Restore positions", type="csv")
    if up_file and st.button("Merge positions file"):
        save(pd.concat([pd.read_csv(up_file), port]).drop_duplicates("id"), PORT); st.rerun()

with t3:
    res = []
    for r in log.itertuples():
        d = data.get(r.sym)
        if d is None or r.date not in d.index:
            continue
        i = d.index.get_loc(r.date)
        t = trade(d, i, analyse(d)[0].iat[i], r.sm, r.rr, int(r.hold))
        net = None if not t else t["ret"] - (2 * pct_fee if t["how"] == "OPEN" else 0)
        res.append(dict(date=r.date.date(), code=r.sym, setup=r.strat, verdict=r.verdict, why=r.why,
                        status=t["how"] if t else "WAITING" if i + 1 >= len(d) else "NOT FILLED",
                        net_pct=None if net is None else round(net * 100, 2)))
    res = pd.DataFrame(res)
    if len(res):
        fin = res[res.status.isin(["TP", "SL", "TIME"])]
        if len(fin):
            st.caption("Finished signals by verdict. BUY should beat WATCH, or the filters are not helping.")
            st.dataframe(fin.groupby("verdict").net_pct.agg(trades="count", average_net_pct="mean", win_rate=lambda x: (x > 0).mean() * 100).round(2))
    st.dataframe(res, hide_index=True, use_container_width=True)
    st.download_button("Back up signal record", log.to_csv(index=False), "signals_log.csv")
    old = st.file_uploader("Restore signal record", type="csv")
    if old and st.button("Merge signal file"):
        save(pd.concat([pd.read_csv(old, parse_dates=["date"]), log]).drop_duplicates(["date", "sym", "strat"]), LOG); st.rerun()
