import math, re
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
RED = r"pn17|gn3|suspen|fraud|macc|probe|raid|default|winding|placement|rights issue|unusual market|\buma\b|net loss|lawsuit|freez"
GOOD = r"contract|award|secures|profit (up|rise|jump)|dividend|acqui|partnership|buyback"

LABELS = {
    "0138.KL": "MyEG Services",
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

port_cols = ["id", "entry_date", "sym", "name", "lots", "entry_px", "sl_px", "tp_px", "strat", "status"]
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

cols = ["date", "sym", "strat", "verdict", "sm", "rr", "hold"]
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
    dict(date=end, sym=p["code"], strat=p["setup"], verdict=p["verdict"], sm=sm, rr=rr, hold=hold)
    for p in picks
], columns=cols)
log = pd.concat([log, new_rows]).drop_duplicates(["date", "sym", "strat"])
log.to_csv(LOG, index=False)

categories = {
    "Screened Sub-RM1 (Live)": sorted(names.keys()),
    "Watchlist (watchlist.txt)": sorted(watch_list) if watch_list else sorted(names.keys()),
    "Curated Starter List": sorted(LABELS.keys()),
    "Logged Signals": sorted(set(log["sym"].dropna())) if not log.empty else sorted(names.keys()),
}

t0, t_pos, t1, t2, t3, t4 = st.tabs([
    "Stock Analyzer (Sifu)", "My Positions (Bought)", "Today's picks", "Backtest", "Forward test", "Market news"
])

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
            key=f"unlock_{sym_in}",
        )

        levels = None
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
                port.to_csv(PORT, index=False)
                st.success(f"Logged {lots} lots of {sym_in} at RM {entry:.3f}.")
                st.rerun()

with t_pos:
    st.caption("Tick Bought on any plan or add manually below. Re-checked daily on price, trend, ATR runway, and news.")
    with st.expander("Add bought position manually"):
        m1, m2, m3, m4, m5 = st.columns(5)
        m_sym = m1.text_input("Code", value="0138.KL", key="m_sym").strip().upper()
        m_date = m2.text_input("Entry date (YYYY-MM-DD)", value=end.strftime("%Y-%m-%d"), key="m_date")
        m_lots = m3.number_input("Lots", 1, 100000, 10, key="m_lots")
        m_entry = m4.number_input("Entry RM", 0.005, 500.0, 0.500, 0.005, format="%.3f", key="m_entry")
        m_sl = m5.number_input("SL RM", 0.005, 500.0, 0.450, 0.005, format="%.3f", key="m_sl")
        m_tp = st.number_input("TP RM", 0.005, 500.0, 0.600, 0.005, format="%.3f", key="m_tp")
        if st.button("Save manual position"):
            sym_m = f"{m_sym}.KL" if re.fullmatch(r"\d{4}", m_sym) else m_sym
            new_pos = pd.DataFrame([dict(
                id=f"{sym_m}_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}",
                entry_date=m_date, sym=sym_m, name=LABELS.get(sym_m, sym_m),
                lots=int(m_lots), entry_px=float(m_entry), sl_px=float(m_sl), tp_px=float(m_tp),
                strat="Manual", status="OPEN",
            )])
            port = pd.concat([port, new_pos], ignore_index=True)
            port.to_csv(PORT, index=False)
            st.rerun()

    open_port = port[port["status"] == "OPEN"] if not port.empty else pd.DataFrame(columns=port_cols)
    if open_port.empty:
        st.info("No open bought positions yet. Use **Bought — Log to My Positions** in Stock Analyzer or add one above.")
    else:
        rows = []
        now_my = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").normalize()
        for r in open_port.itertuples():
            d = data.get(r.sym)
            if d is None or len(d) < 60:
                try:
                    d, _ = fetch_single(r.sym)
                except Exception:
                    d = pd.DataFrame()
            if d.empty or len(d) < 60:
                rows.append(dict(id=r.id, code=r.sym, action="NO DATA", est_days_left=None, pnl_rm=None, notes="Fetch failed"))
                continue
            c = d.Close
            e20_v = float(c.ewm(span=20).mean().iat[-1])
            e50_v = float(c.ewm(span=50).mean().iat[-1])
            atr_v = float(pd.concat([d.High - d.Low, (d.High - c.shift()).abs(), (d.Low - c.shift()).abs()], axis=1).max(axis=1).rolling(14).mean().iat[-1])
            g = c.diff()
            rsi_v = float((100 - 100 / (1 + g.clip(lower=0).ewm(alpha=1/14).mean() / (-g.clip(upper=0)).ewm(alpha=1/14).mean())).iat[-1])
            px = float(c.iat[-1])
            entry_dt = pd.to_datetime(r.entry_date).tz_localize("Asia/Kuala_Lumpur") if pd.to_datetime(r.entry_date).tzinfo is None else pd.to_datetime(r.entry_date)
            days_held = max(0, len(pd.bdate_range(entry_dt.normalize(), now_my)) - 1)
            clean = re.sub(r"\b(Berhad|Bhd)\b\.?", "", str(r.name or r.sym)).strip()
            red_hit = any(tag(x) == "RED" for x, _ in news(f'"{clean}" Malaysia'))
            action, est_left, notes = position_advice(px, float(r.entry_px), float(r.sl_px), float(r.tp_px), e20_v, e50_v, rsi_v, days_held, hold, red_hit, atr_v)
            q = int(r.lots) * 100
            pnl_rm = (px * q - fees(px * q)) - (float(r.entry_px) * q + fees(float(r.entry_px) * q))
            rows.append(dict(
                id=r.id, code=r.sym, lots=int(r.lots), entry=round(float(r.entry_px), 3),
                now=round(px, 3), pnl_rm=round(pnl_rm, 2), days_held=days_held,
                est_days_left=est_left, action=action, notes=", ".join(notes),
            ))
        pos_df = pd.DataFrame(rows)
        st.dataframe(pos_df.drop(columns=["id"]), hide_index=True, use_container_width=True)

        close_id = st.selectbox("Mark position as closed", open_port["id"].tolist(), format_func=lambda x: x)
        if st.button("Close selected position"):
            port.loc[port["id"] == close_id, "status"] = "CLOSED"
            port.to_csv(PORT, index=False)
            st.rerun()

    st.download_button("Backup positions CSV", port.to_csv(index=False), "portfolio_log.csv")
    up_port = st.file_uploader("Restore positions CSV", type="csv", key="up_port")
    if up_port:
        restored = pd.read_csv(up_port)
        pd.concat([restored, port], ignore_index=True).drop_duplicates(["id"]).to_csv(PORT, index=False)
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

with t3:
    res = []
    for r in log.itertuples():
        d = data.get(r.sym)
        if d is None or r.date not in d.index:
            continue
        i = d.index.get_loc(r.date)
        t = trade(d, i, analyse(d)[0].iat[i], r.sm, r.rr, int(r.hold))
        res.append(dict(
            date=r.date.date(), code=r.sym, setup=r.strat, verdict=r.verdict,
            status=t["how"] if t else "WAITING" if i + 1 >= len(d) else "NOT FILLED",
            net_pct=round(t["ret"] * 100, 2) if t else None,
        ))
    st.write("Every signal is logged and scored on later prices. This record builds up from today.")
    st.dataframe(pd.DataFrame(res), hide_index=True)
    st.download_button("Save my record", log.to_csv(index=False), "signals_log.csv")
    saved = st.file_uploader("Restore a saved record", type="csv")
    if saved:
        old_log = pd.read_csv(saved, parse_dates=["date"])
        pd.concat([old_log, log]).drop_duplicates(["date", "sym", "strat"]).to_csv(LOG, index=False)
        st.cache_data.clear()
        st.rerun()

with t4:
    for heading, q in (("Malaysia", "Bursa Malaysia OR Bank Negara OPR OR Malaysia economy"),
                       ("Global", "global markets OR US Federal Reserve OR tariffs OR oil prices")):
        st.subheader(heading)
        show_news(news(q))
