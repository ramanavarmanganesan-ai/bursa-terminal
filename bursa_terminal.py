import math, re
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd, streamlit as st, yfinance as yf, feedparser

T = 0.005  # Bursa tick size below RM1
LOG = Path(__file__).with_name("signals_log.csv")
RED = r"pn17|gn3|suspen|fraud|macc|probe|raid|default|winding|placement|rights issue|unusual market|\buma\b|net loss|lawsuit|freez"
GOOD = r"contract|award|secures|profit (up|rise|jump)|dividend|acqui|partnership|buyback"
st.set_page_config("Bursa Terminal", layout="wide")
down = lambda p: round(math.floor(p / T + 1e-9) * T, 3)
up = lambda p: round(math.ceil(p / T - 1e-9) * T, 3)

s = st.sidebar
if s.button("Refresh data", type="primary"):
    st.cache_data.clear()
min_px = s.number_input("Lowest price (RM)", .05, .90, .15, .05)
min_val = s.number_input("Min daily value traded (RM)", 50000, 10000000, 300000, 50000)
sm = s.slider("Stop loss (x ATR)", 1.0, 3.0, 1.5, .1)
rr = s.slider("Reward : risk", 1.0, 4.0, 2.0, .5)
hold = s.slider("Max holding days", 3, 30, 10)
brok = s.number_input("Brokerage %", 0.0, 1.0, .10, .01)
min_brok = s.number_input("Minimum brokerage (RM)", 0.0, 50.0, 8.0, 1.0)
risk_rm = s.number_input("Max loss per trade (RM)", 50, 100000, 200, 50)
pct_fee = (brok * 1.08 + .0324 + .1) / 100  # brokerage+SST, clearing+SST, stamp

def fees(v):
    return (max(v * brok / 100, min_brok) + min(v * .0003, 1000)) * 1.08 + min(math.ceil(v / 1000), 1000)

@st.cache_data(ttl=3600, show_spinner="Finding stocks below RM1...")
def universe(lo):
    Q = yf.EquityQuery
    q = Q("and", [Q("eq", ["region", "my"]), Q("btwn", ["intradayprice", lo, .995]),
                  Q("gt", ["avgdailyvol3m", 300000])])
    out = {}
    for off in range(0, 1500, 250):
        rows = yf.screen(q, offset=off, size=250).get("quotes", [])
        for r in rows:
            if re.fullmatch(r"\d{4}\.KL", r["symbol"]):  # ordinary shares, no warrants
                out[r["symbol"]] = r.get("longName") or r.get("shortName") or r["symbol"]
        if len(rows) < 250:
            break
    return out

@st.cache_data(ttl=900, show_spinner="Downloading 5 years of prices...")
def prices(syms):
    raw = yf.download(list(syms), period="5y", group_by="ticker", auto_adjust=False, progress=False)
    now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur")
    out = {}
    for x in syms:
        if x not in raw.columns.get_level_values(0):
            continue
        d = raw[x].dropna()
        if now.hour * 60 + now.minute < 1035:  # ignore today's unfinished candle before 5.15pm
            d = d[d.index.date < now.date()]
        if len(d) > 60:
            out[x] = d
    return out

def analyse(d):
    h, l, c, v = d.High, d.Low, d.Close, d.Volume
    e20, e50 = c.ewm(span=20).mean(), c.ewm(span=50).mean()
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
    g = c.diff()
    rsi = 100 - 100 / (1 + g.clip(lower=0).ewm(alpha=1/14).mean() / (-g.clip(upper=0)).ewm(alpha=1/14).mean())
    vr = v / v.shift().rolling(20).mean()
    base = (((c * v).rolling(20).median() >= min_val) & c.between(min_px, .995) & (e20 > e50)
            & (c > e50) & (c.pct_change() < .15) & (rsi < 75))
    base.iloc[:60] = False
    return atr, vr, {
        "Breakout": base & (c > h.shift().rolling(20).max()) & (vr >= 2),
        "Pullback": base & (l.rolling(3).min() <= e20 * 1.01) & (c > h.shift()) & rsi.between(45, 65) & (vr >= 1.2)}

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
    return dict(trades=len(t), win_pct=round((t.ret > 0).mean() * 100, 1),
                avg_net_pct=round(t.ret.mean() * 100, 2),
                profit_factor=round(t.ret[t.ret > 0].sum() / loss, 2) if loss else 0.0)

@st.cache_data(ttl=900)
def macro():
    tickers = {"FBM KLCI": "^KLSE", "S&P 500": "^GSPC", "Hang Seng": "^HSI", "VIX": "^VIX",
               "Brent oil": "BZ=F", "Gold": "GC=F", "USD/MYR": "MYR=X"}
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

st.title("Bursa terminal")
m = macro()
score = sum(m[k][2] for k in ("FBM KLCI", "S&P 500", "Hang Seng") if k in m)
score += ("VIX" in m and m["VIX"][0] < 20) + ("USD/MYR" in m and not m["USD/MYR"][2])
mood = "Risk-on" if score >= 4 else "Neutral" if score >= 2 else "Risk-off"
{"Risk-on": st.success, "Neutral": st.warning, "Risk-off": st.error}[mood](f"Market mood: {mood} ({score}/5)")
for col, (n, (p, ch, _)) in zip(st.columns(max(len(m), 1)), m.items()):
    col.metric(n, f"{p:,.2f}", f"{ch:+.2f}%")

try:
    names = universe(min_px)
except Exception as ex:
    st.warning(f"Stock screener failed: {ex}")
    names = {}
watch = Path(__file__).with_name("watchlist.txt")
if not names and watch.exists():
    names = {x.strip(): x.strip() for x in watch.read_text().splitlines() if x.strip()}
if not names:
    st.error("No stocks loaded. Add watchlist.txt with codes such as 0138.KL, one per line, then refresh.")
    st.stop()

cols = ["date", "sym", "strat", "verdict", "sm", "rr", "hold"]
log = pd.read_csv(LOG, parse_dates=["date"]) if LOG.exists() else pd.DataFrame(columns=cols)
data = prices(tuple(sorted(set(names) | set(log.sym))))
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
        picks.append(dict(verdict="WATCH" if why else "BUY", code=sym, name=names[sym], setup=name,
                          entry=e, max_buy=max(down(c * 1.03), e), sl=sl, tp=up(e + rr * (e - sl)),
                          typical_days_to_tp=int(wins.median()) if len(wins) else None, max_days=hold,
                          volume_x=round(float(vr.iat[-1]), 1),
                          own_history=f"{(own.ret > 0).sum()}/{len(own)} won", why=", ".join(why)))

new_rows = pd.DataFrame([dict(date=end, sym=p["code"], strat=p["setup"], verdict=p["verdict"],
                              sm=sm, rr=rr, hold=hold) for p in picks], columns=cols)
log = pd.concat([log, new_rows]).drop_duplicates(["date", "sym", "strat"])
log.to_csv(LOG, index=False)

t1, t2, t3, t4 = st.tabs(["Today's picks", "Backtest", "Forward test", "Market news"])
with t1:
    st.caption(f"Based on candles up to {end:%d %b %Y}. Orders are for the next trading session.")
    if not picks:
        st.info("No setup today. Holding cash is a valid result.")
    else:
        df = pd.DataFrame(picks).sort_values(["verdict", "volume_x"], ascending=[True, False])
        st.dataframe(df, hide_index=True)
        code = st.selectbox("Stock to plan", df.code.unique(), format_func=lambda x: f"{x} {names[x]}")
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
        d4.metric("Sell by", f"Trading day {hold}")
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
        res.append(dict(date=r.date.date(), code=r.sym, setup=r.strat, verdict=r.verdict,
                        status=t["how"] if t else "WAITING" if i + 1 >= len(d) else "NOT FILLED",
                        net_pct=round(t["ret"] * 100, 2) if t else None))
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
