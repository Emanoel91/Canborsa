"""Canborsa analytics dashboard (read-only: this file only ever sends GET requests)."""
import hashlib
import hmac
import json
import time
from urllib.parse import parse_qsl, quote, urlencode

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

HOST = "https://app.canborsa.com"
API = "/api/open/v1"
BLUE, ORANGE, UP, DOWN = "#338ced", "#e76624", "#0aac23", "#eb6263"

st.set_page_config(page_title="Canborsa Analytics", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
.block-container {padding-top:3rem; max-width:1440px;}
.hero {border:1px solid #2a2f37; border-radius:16px; padding:22px 26px; margin-bottom:18px;
       background:linear-gradient(120deg,#171a1f 0%,#13233a 100%);}
.hero h1 {margin:0; padding:0; font-size:30px;}
.hero p {margin:6px 0 0; color:#a7adb8;}
.kpi {background:#171a1f; border:1px solid #2a2f37; border-radius:14px; padding:14px 16px;
      min-height:112px; margin-bottom:14px;}
.kpi .l {color:#9c9c9c; font-size:13px;}
.kpi .v {font-size:27px; font-weight:700; line-height:1.35; word-break:break-word;}
.kpi .s {color:#9c9c9c; font-size:12px;}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────── API client ─────────────────────────────
def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets.toml at all
        return default


KEY, SECRET = secret("CANBORSA_API_KEY"), secret("CANBORSA_API_SECRET")
HAS_KEY = bool(KEY and SECRET)
SHOW_ACCOUNT = str(secret("SHOW_ACCOUNT", False)).lower() == "true"


def signature(secret_key, ts, method, request_path, body="", recv_window=""):
    """HMAC-SHA256 over: timestamp, METHOD, path+query, recvWindow, body (one per line)."""
    payload = "\n".join([ts, method, request_path, recv_window, body])
    return hmac.new(secret_key.encode(), payload.encode(), hashlib.sha256).hexdigest()


@st.cache_resource
def cooldown():
    return {"until": 0.0}  # shared by all sessions, so a 429 stops everybody


@st.cache_data(ttl=300, show_spinner=False)
def clock_offset():
    try:
        t0 = time.time() * 1000
        server = requests.get(HOST + API + "/server/time", timeout=10).json()["serverTime"]
        return int(server - (t0 + time.time() * 1000) / 2)
    except Exception:
        return 0


def _request(path, query, signed):
    wait = cooldown()["until"] - time.time()
    if wait > 0:
        return 429, {"_error": f"Rate limited. Retry in {wait:.0f}s."}
    request_path = API + path + (f"?{query}" if query else "")
    headers = {"Accept": "application/json"}
    if signed:
        ts = str(int(time.time() * 1000) + clock_offset())
        headers.update({"X-API-KEY": KEY, "X-API-TIMESTAMP": ts,
                        "X-API-SIGN": signature(SECRET, ts, "GET", request_path)})
    try:
        r = requests.get(HOST + request_path, headers=headers, timeout=20)
    except requests.RequestException as e:
        return 0, {"_error": f"Network error: {type(e).__name__}"}
    if r.status_code in (429, 503):
        try:
            cooldown()["until"] = time.time() + float(r.headers.get("Retry-After", 30))
        except ValueError:
            cooldown()["until"] = time.time() + 30
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, {"_error": "Response was not JSON"}


# Errors are cached too, so a failing endpoint is not hammered on every rerun.
@st.cache_data(ttl=60, show_spinner=False)
def _public(path, query):
    return _request(path, query, signed=False)


@st.cache_data(ttl=30, show_spinner=False)
def _signed(path, query):
    return _request(path, query, signed=True)


def shape(x, depth=0):
    """Field names and types only (no values): safe to share."""
    if isinstance(x, dict):
        return {k: shape(v, depth + 1) for k, v in x.items()} if depth < 4 else "object"
    if isinstance(x, list):
        return [shape(x[0], depth + 1)] if x and depth < 4 else []
    return type(x).__name__


SCHEMA = {}


def get(path, signed=False, query="", label=None, quiet=False):
    """Return the parsed body, or None after showing why it failed."""
    name = label or path
    if signed and not HAS_KEY:
        if not quiet:
            st.info(f"`{name}` needs an API key in `.streamlit/secrets.toml`.")
        return None
    query = urlencode(parse_qsl(query.lstrip("?"), keep_blank_values=True))
    status, data = (_signed if signed else _public)(path, query)
    # Endpoints documented as public are retried with a signature if the server insists.
    if status == 401 and not signed and HAS_KEY:
        status, data = _signed(path, query)
    if status != 200:
        err = data.get("_error", data) if isinstance(data, dict) else data
        SCHEMA[name] = {"status": status, "error": err}
        if not quiet:
            st.warning(f"`GET {name}` → {status or 'no response'}: {json.dumps(err, ensure_ascii=False)[:600]}")
        return None
    SCHEMA[name] = {"status": 200, "shape": shape(data)}
    return data


# ───────────────────────────── Data helpers ───────────────────────────
def to_frame(data):
    if data is None:
        return pd.DataFrame()
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if len(lists) == 1:
            data = lists[0]
        elif data and all(isinstance(v, dict) for v in data.values()):
            data = [{"key": k, **v} for k, v in data.items()]
        else:
            data = [data]
    if not data:
        return pd.DataFrame()
    if not isinstance(data[0], dict):
        return pd.DataFrame(data)
    df = pd.json_normalize(data)
    for c in df.columns:  # amounts arrive as decimal strings
        low = str(c).lower()
        if low == "id" or low.endswith(("id", "ticker", "address")):
            continue
        if df[c].map(lambda v: isinstance(v, str)).any():
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() == df[c].notna().sum():
                df[c] = num
    return df


def to_time(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="ms" if s.max() > 1e11 else "s", utc=True, errors="coerce")
    return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")


def first_col(df, names):
    lower = {str(c).lower(): c for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def money(x, unit="$"):
    if x is None or pd.isna(x):
        return "—"
    sign, a = ("-" if x < 0 else ""), abs(float(x))
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{sign}{unit}{a / div:,.2f}{suf}"
    return f"{sign}{unit}{a:,.2f}"


# ───────────────────────────── UI helpers ─────────────────────────────
def kpis(items):
    for col, (label, value, sub) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                     f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def show(fig, key, height=380):
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title_text=""))
    st.plotly_chart(fig, use_container_width=True, key=key, theme=None)


def table(df, key):
    if df.empty:
        st.caption("No records.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False).encode(), f"{key}.csv", "text/csv", key=f"dl_{key}")


def auto_view(data, key):
    """For endpoints whose fields are not documented: chart what is recognisably there, then the table."""
    df = to_frame(data)
    if df.empty:
        st.caption("No records.")
        return
    nums = [c for c in df.select_dtypes("number").columns]
    time_col = first_col(df, ["time", "timestamp", "date", "createdat", "finishedat", "t"])
    label_col = first_col(df, ["symbol", "market", "ticker", "baseticker", "name", "key"])
    if nums and len(df) > 1:
        metric = st.selectbox("Measure", nums, key=f"m_{key}")
        if time_col is not None and metric != time_col:
            d = df.assign(_t=to_time(df[time_col])).dropna(subset=["_t"]).sort_values("_t")
            fig = px.line(d, x="_t", y=metric, color=None, title=f"{metric} over time",
                          color_discrete_sequence=[BLUE])
            fig.update_layout(xaxis_title=None)
            show(fig, f"f_{key}")
        elif label_col is not None:
            d = df.nlargest(20, metric)
            fig = px.bar(d, x=label_col, y=metric, title=f"{metric} (top 20)", color_discrete_sequence=[BLUE])
            fig.update_layout(xaxis_title=None)
            show(fig, f"f_{key}")
    table(df, key)


# ───────────────────────────── Header ─────────────────────────────────
st.markdown('<div class="hero"><h1>Canborsa Analytics</h1><p>Perpetual, swap and Earn markets on Canborsa, '
            'read live from the Open API. All times are UTC.</p></div>', unsafe_allow_html=True)
if st.button("↻ Refresh data"):
    st.cache_data.clear()
    st.rerun()

markets = to_frame(get("/perpetuals/markets", quiet=True))
vaults = to_frame(get("/earn/vaults", quiet=True))

names = ["Overview", "Markets & rates", "Price chart", "Swap", "Earn"]
if SHOW_ACCOUNT:
    names += ["Account", "Partner"]
tabs = dict(zip(names, st.tabs(names)))

# ───────────────────────────── Overview ───────────────────────────────
with tabs["Overview"]:
    has = not vaults.empty and {"TVL", "currentAPR", "users", "availableCapacity"} <= set(vaults.columns)
    tvl = vaults["TVL"].sum() if has else None
    apr = (vaults["TVL"] * vaults["currentAPR"]).sum() / tvl * 100 if has and tvl else None
    max_lev = markets["maxLeverage"].max() if "maxLeverage" in markets else None
    kpis([("Perpetual markets", len(markets) if not markets.empty else "—", "listed now"),
          ("Max leverage", f"{max_lev:g}×" if max_lev is not None else "—", "across markets"),
          ("Earn TVL", money(tvl), f"{len(vaults)} pools" if has else ""),
          ("Weighted APR", f"{apr:.2f}%" if apr is not None else "—", "base APR, weighted by TVL")])
    kpis([("Open Earn capacity", money(vaults["availableCapacity"].sum() if has else None), "left for deposits"),
          ("Pool positions", f"{vaults['users'].sum():,.0f}" if has else "—",
           "sum per pool (one account can count twice)")])
    if markets.empty:
        get("/perpetuals/markets")  # show the reason
    if vaults.empty:
        get("/earn/vaults")

# ───────────────────────────── Markets ────────────────────────────────
with tabs["Markets & rates"]:
    st.subheader("Perpetual markets")
    auto_view(markets.to_dict("records") if not markets.empty else None, "markets")
    st.subheader("Rates")
    rates = get("/rates")
    if rates is not None:
        auto_view(rates, "rates")

# ───────────────────────────── Candles ────────────────────────────────
with tabs["Price chart"]:
    st.caption("Enter the query parameters shown on the /candles documentation page. If something is missing, "
               "the server's error message below says what it needs.")
    q = st.text_input("Query string for /candles", placeholder="name=value&name=value", key="cq")
    if q:
        data = get("/candles", query=q)
        df = to_frame(data)
        cols = [first_col(df, [a, b]) for a, b in (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"))]
        tc = first_col(df, ["time", "timestamp", "date", "t", "opentime"])
        if tc is not None and all(c is not None for c in cols):
            d = df.assign(_t=to_time(df[tc])).sort_values("_t")
            o, h, l, c = cols
            fig = go.Figure(go.Candlestick(x=d["_t"], open=d[o], high=d[h], low=d[l], close=d[c],
                                           increasing_line_color=UP, decreasing_line_color=DOWN))
            fig.update_layout(title="Price", xaxis_rangeslider_visible=False)
            show(fig, "candles", 520)
            vol = first_col(d, ["volume", "v"])
            if vol is not None:
                bar = px.bar(d, x="_t", y=vol, title="Volume", color_discrete_sequence=[BLUE])
                bar.update_layout(xaxis_title=None)
                show(bar, "volume", 240)
            table(df, "candles")
        elif data is not None:
            auto_view(data, "candles_raw")

# ───────────────────────────── Swap ───────────────────────────────────
with tabs["Swap"]:
    st.subheader("Live quote")
    if not HAS_KEY:
        st.info("A read key is needed for quotes.")
    else:
        with st.form("quote"):
            a, b, c = st.columns(3)
            f_from = a.text_input("Sell", "usdt")
            f_to = b.text_input("Receive", "aaplx")
            f_amt = c.text_input("Amount", "100")
            go_quote = st.form_submit_button("Get quote")
        if go_quote:
            quote_data = get("/swap/quote", signed=True,
                             query=urlencode({"fromTicker": f_from.strip().lower(),
                                              "toTicker": f_to.strip().lower(), "amount": f_amt.strip()}))
            if quote_data:
                out, price = quote_data.get("toAmount"), quote_data.get("price")
                impact = quote_data.get("priceImpactPercent")
                kpis([("You receive", out or "—", f_to), ("Price", price or "—", f"{f_to} per {f_from}"),
                      ("Price impact", f"{float(impact):.3f}%" if impact else "—", "vs. mid"),
                      ("Platform fee", f"{quote_data.get('userFeeBps', '—')} bps",
                       f"source: {quote_data.get('source')}")])
                if quote_data.get("depthExceeded"):
                    st.warning("The order book is too thin for this amount.")

# ───────────────────────────── Earn ───────────────────────────────────
with tabs["Earn"]:
    need = {"name", "TVL", "currentAPR", "bonusAPR", "totalSupplyUSD"}
    if vaults.empty or not need <= set(vaults.columns):
        st.info("No pool data.")
    else:
        v = vaults.assign(apr_pct=vaults["currentAPR"] * 100, bonus_pct=vaults["bonusAPR"] * 100,
                          filled=vaults["TVL"] / vaults["totalSupplyUSD"].where(vaults["totalSupplyUSD"] > 0) * 100)
        a, b = st.columns(2)
        with a:
            fig = px.bar(v.sort_values("TVL"), x="TVL", y="name", orientation="h", title="TVL by pool (USD)",
                         color_discrete_sequence=[BLUE])
            fig.update_layout(yaxis_title=None)
            show(fig, "vault_tvl")
        with b:
            fig = px.bar(v.sort_values("apr_pct"), x=["apr_pct", "bonus_pct"], y="name", orientation="h",
                         title="APR: base and first-deposit bonus (%)", color_discrete_sequence=[BLUE, ORANGE])
            fig.for_each_trace(lambda t: t.update(name={"apr_pct": "Base", "bonus_pct": "Bonus"}.get(t.name, t.name)))
            fig.update_layout(yaxis_title=None, xaxis_title=None)
            show(fig, "vault_apr")
        fig = px.bar(v.sort_values("filled", ascending=False), x="name", y="filled", title="Capacity filled (%)",
                     color_discrete_sequence=[BLUE], range_y=[0, 100])
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        show(fig, "vault_fill", 300)
        table(v.drop(columns=["apr_pct", "bonus_pct"]), "earn_pools")

# ───────────────────────────── Account (private) ──────────────────────
if SHOW_ACCOUNT:
    with tabs["Account"]:
        info = get("/account/api-key", signed=True)
        if info:
            perms = info.get("permissions", [])
            if set(perms) - {"read"}:
                st.warning("This key can trade or move funds. The dashboard only needs a read-only key.")
            usage = info.get("usage") or {}
            kpis([("Key permissions", ", ".join(perms) or "—", ""),
                  ("Volume today", money(pd.to_numeric(usage.get("volumeUsd"), errors="coerce")), usage.get("day", "")),
                  ("Loss today", money(pd.to_numeric(usage.get("lossUsd"), errors="coerce")), "")])

        st.subheader("Open positions")
        pos = to_frame(get("/perpetuals/opened", signed=True))
        need = {"baseTicker", "quoteTicker", "notional", "unrealizedPnl", "totalPnl", "userFees", "fundingPnl",
                "isShort"}
        if not pos.empty and need <= set(pos.columns):
            pos["market"] = pos["baseTicker"] + "/" + pos["quoteTicker"]
            pos["side"] = pos["isShort"].map({True: "Short", False: "Long"})
            for quote_ccy, g in pos.groupby("quoteTicker"):  # never add up different quote assets
                q_ = quote_ccy.upper()
                kpis([(f"Notional ({q_})", money(g["notional"].sum(), ""), f"{len(g)} positions"),
                      (f"Unrealized PnL ({q_})", money(g["unrealizedPnl"].sum(), ""), ""),
                      (f"Total PnL ({q_})", money(g["totalPnl"].sum(), ""), "incl. fees and funding"),
                      (f"Funding ({q_})", money(g["fundingPnl"].sum(), ""), "negative = paid"),
                      (f"Fees ({q_})", money(g["userFees"].sum(), ""), "")])
                a, b = st.columns(2)
                with a:
                    fig = px.bar(g, x="market", y="notional", color="side", title=f"Notional by market ({q_})",
                                 color_discrete_map={"Long": BLUE, "Short": ORANGE})
                    fig.update_layout(xaxis_title=None)
                    show(fig, f"pos_n_{quote_ccy}")
                with b:
                    d = g.groupby("market", as_index=False)["totalPnl"].sum()
                    fig = go.Figure(go.Bar(x=d["market"], y=d["totalPnl"],
                                           marker_color=[UP if x >= 0 else DOWN for x in d["totalPnl"]]))
                    fig.update_layout(title=f"Total PnL by market ({q_})")
                    show(fig, f"pos_p_{quote_ccy}")
        table(pos, "open_positions")

        others = {
            "Balances": "/balances",
            "Transaction history": "/history",
            "Closed positions": "/perpetuals/closed",
            "Close history": "/perpetuals/close-history",
            "Funding payments": "/perpetuals/funding-history",
            "Perpetual settings": "/perpetuals/settings",
        }
        for title, path in others.items():
            st.subheader(title)
            data = get(path, signed=True)
            if data is not None:
                auto_view(data, path.strip("/").replace("/", "_"))

        st.subheader("Look up")
        ticker = st.text_input("History of one asset (ticker)", placeholder="btc").strip().lower()
        if ticker:
            auto_view(get(f"/history/{quote(ticker, safe='')}", signed=True, label="/history/:ticker"), "h_ticker")
        tx = st.text_input("Swap status (transaction id)").strip()
        if tx:
            auto_view(get(f"/swap/{quote(tx, safe='')}", signed=True, label="/swap/:transactionId"), "swap_tx")
        if not vaults.empty and "id" in vaults:
            pool_names = dict(zip(vaults["id"], vaults.get("name", vaults["id"])))
            vid = st.selectbox("Pool history", list(pool_names), format_func=pool_names.get)
            data = get(f"/earn/vaults/{quote(str(vid), safe='')}/history", signed=True,
                       label="/earn/vaults/:id/history")
            if data is not None:
                auto_view(data, "vault_history")

    with tabs["Partner"]:
        ref = get("/referral/summary", signed=True)
        if ref:
            def num(*path):
                x = ref
                for p in path:
                    x = (x or {}).get(p)
                return pd.to_numeric(x, errors="coerce") if x is not None else None

            people = num("totalReferrals", "count")
            kpis([("Referrals", f"{people:,.0f}" if people is not None else "—", "all time"),
                  ("Referral volume", money(num("totalReferralVolume", "allTimeUsd")), "all time"),
                  ("Fees earned", money(num("totalFeesEarned", "allTimeUsd")), "all time"),
                  ("Current rate", f"{(ref.get('status') or {}).get('currentRatePercent', '—')}%",
                   (ref.get("status") or {}).get("status", ""))])
            st.json(ref, expanded=False)
            st.subheader("Referred accounts")
            data = get("/referral/referrals", signed=True)
            if data is not None:
                auto_view(data, "referrals")

# ───────────────────────────── Footer ─────────────────────────────────
st.divider()
with st.expander("API status and response structure"):
    st.caption("Field names, types and error messages only, no values.")
    st.json(SCHEMA, expanded=False)
    st.download_button("Download structure report", json.dumps(SCHEMA, indent=2, default=str).encode(),
                       "canborsa_structure.json", "application/json")
st.caption(f"Source: Canborsa Open API · {HOST}{API}")
