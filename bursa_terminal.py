"""Run: streamlit run terminal.py  (keep your current app.py in the same folder)."""
import os, shutil
from pathlib import Path

SRC = Path(__file__).with_name("app.py")
code = SRC.read_text(encoding="utf-8")

def swap(text, old, new):
    if old not in text:
        raise RuntimeError(f"app.py differs from the expected version near: {old}")
    return text.replace(old, new)

def run(text):
    exec(compile(text, str(SRC), "exec"), globals())

def save(df, path):
    """Atomic write that keeps the previous file as .bak."""
    if path.exists():
        shutil.copy(path, f"{path}.bak")
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

head, rest = swap(code, '"strat", "status"]', '"strat", "status", "exit_date", "exit_px", "pnl_rm", "note"]').split("port_cols = [", 1)
run(head)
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

mid, tabs_src = ("port_cols = [" + rest).split("t0, t_pos, t1, t2, t3, t4 = st.tabs([", 1)
mid = swap(mid, '"rr", "hold"]', '"rr", "hold", "entry", "sl", "tp", "why", "mood"]')
mid = swap(mid, "rr=rr, hold=hold)", 'rr=rr, hold=hold, entry=p["entry"], sl=p["sl"], tp=p["tp"], why=p["why"], mood=mood)')
run(swap(mid, "log.to_csv(LOG, index=False)", "save(log, LOG)"))

def block(a, b=None):
    part = "with " + a + ":" + tabs_src.split("\nwith " + a + ":", 1)[1]
    return part.split("\nwith " + b + ":", 1)[0] if b else part

def review(r):
    d = data.get(r.sym)
    if d is None:
        d = fetch_single(r.sym)[0]
    if len(d) < 60:
        return dict(code=r.sym, action="NO DATA")
    c, px = d.Close, float(d.Close.iat[-1])
    since = d[d.index.date > pd.to_datetime(r.entry_date).date()]
    q, e, sl, tp = int(r.lots) * 100, float(r.entry_px), float(r.sl_px), float(r.tp_px)
    clean = re.sub(r"\b(Berhad|Bhd)\b\.?", "", str(r.name)).strip()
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
    return dict(code=r.sym, action=action, lots=int(r.lots), entry=e, last=round(px, 3), stop=sl, target=tp,
                open_pnl=round(px*q - fees(px*q) - e*q - fees(e*q), 2), risk_to_stop=round(max(px-sl, 0)*q, 2),
                value=round(px*q, 2), sessions=len(since), days_left=left, notes=", ".join(why))

t_desk, t0, t1, t_pos, t2, t3, t4 = st.tabs(["Desk", "Analyzer", "Today's signals", "Positions and journal", "Backtest", "Signal record", "News"])

# Analyzer first: its Buy button must save before the desk reads positions
a = block("t0", "t_pos")
a = swap(a, 'key=f"unlock_{sym_in}",', 'key=f"unlock_{sym_in}_{all_clear}", disabled=red_hit,')
a = swap(a, "levels = None", "levels = None; allow_plan = allow_plan and not red_hit")
run(swap(a, "port.to_csv(PORT, index=False)", "save(port, PORT)"))
run(swap(block("t1", "t2"), "* 100))\n", '* 100)); fit or st.warning("Even 1 lot exceeds your max loss per trade.")\n'))
run(block("t2", "t3"))
run(block("t4"))

port = port.astype(object)
opened = port[port.status == "OPEN"]
book = pd.DataFrame([review(r) for r in opened.itertuples()])
closed = port[port.status == "CLOSED"].copy()
closed["pnl_rm"] = pd.to_numeric(closed.pnl_rm, errors="coerce")
done = closed.dropna(subset=["pnl_rm"]).sort_values("exit_date")

with t_desk:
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
