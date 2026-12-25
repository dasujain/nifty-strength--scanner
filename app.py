import os
import io
import gzip
import json
import time
from datetime import date, timedelta
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Nifty 500 Multi-Timeframe Strength Scanner", page_icon="📈", layout="wide")

API_BASE = "https://api.upstox.com/v3"
NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

TIMEFRAMES = {
    "Daily": {"unit": "days", "interval": "1", "history_days": 180, "return_bars": 20},
    "Weekly": {"unit": "weeks", "interval": "1", "history_days": 1100, "return_bars": 20},
    "4-Hour": {"unit": "hours", "interval": "4", "history_days": 88, "return_bars": 20},
}

def auth_headers(token):
    return {"Authorization": f"Bearer {token}", "Accept": "application/json"}

@st.cache_data(ttl=86400, show_spinner=False)
def load_nifty500():
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
    response = requests.get(NIFTY500_URL, headers=headers, timeout=30)
    response.raise_for_status()
    source = pd.read_csv(io.BytesIO(response.content))
    source.columns = [str(c).strip() for c in source.columns]
    symbol_col = next((c for c in source.columns if c.lower() in ("symbol", "ticker")), None)
    sector_col = next((c for c in source.columns if "industry" in c.lower() or "sector" in c.lower()), None)
    if not symbol_col:
        raise ValueError("Could not identify the Symbol column in the Nifty 500 constituent file.")
    result = pd.DataFrame()
    result["symbol"] = source[symbol_col].astype(str).str.strip().str.upper()
    result["sector"] = source[sector_col].astype(str).str.strip() if sector_col else "Unclassified"
    return result.drop_duplicates("symbol").reset_index(drop=True)

@st.cache_data(ttl=86400, show_spinner=False)
def load_upstox_equity_master():
    response = requests.get(NSE_MASTER_URL, timeout=45)
    response.raise_for_status()
    items = json.loads(gzip.decompress(response.content).decode("utf-8"))
    master = pd.DataFrame(items)
    master = master[(master.get("segment") == "NSE_EQ") & (master.get("instrument_type") == "EQ")].copy()
    master["trading_symbol"] = master["trading_symbol"].astype(str).str.upper()
    return master[["trading_symbol", "instrument_key"]].drop_duplicates("trading_symbol")

def fetch_candles(instrument_key, token, timeframe):
    settings = TIMEFRAMES[timeframe]
    end_day = date.today()
    start_day = end_day - timedelta(days=settings["history_days"])
    url = (
        f"{API_BASE}/historical-candle/"
        f"{quote(instrument_key, safe='')}/{settings['unit']}/{settings['interval']}/"
        f"{end_day.isoformat()}/{start_day.isoformat()}"
    )
    response = requests.get(url, headers=auth_headers(token), timeout=25)
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}: {response.text[:160]}"
    payload = response.json()
    candles = (payload.get("data") or {}).get("candles") or []
    if not candles:
        return None, "No candles returned"
    # Upstox candle layout: timestamp, open, high, low, close, volume, OI.
    candles = sorted(candles, key=lambda candle: candle[0])
    frame = pd.DataFrame(candles, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume", "OI"])
    frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
    frame = frame.dropna(subset=["Close"]).reset_index(drop=True)
    if len(frame) < 55:
        return None, f"Only {len(frame)} candles; at least 55 needed for EMA50/RSI"
    return frame, None

def rsi(series, period=14):
    change = series.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0, pd.NA)
    value = 100 - (100 / (1 + relative_strength))
    value = value.mask((avg_loss == 0) & (avg_gain > 0), 100)
    value = value.mask((avg_loss == 0) & (avg_gain == 0), 50)
    return value

def technical_snapshot(frame, return_bars):
    close = frame["Close"].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi14 = rsi(close, 14)
    if len(close) <= return_bars:
        raise ValueError("Not enough candles for selected return period")
    last = float(close.iloc[-1])
    prior = float(close.iloc[-1 - return_bars])
    period_return = (last / prior - 1) * 100 if prior else 0.0
    latest_ema20 = float(ema20.iloc[-1])
    latest_ema50 = float(ema50.iloc[-1])
    latest_rsi = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0
    trend = "Bullish" if last > latest_ema20 > latest_ema50 else ("Bearish" if last < latest_ema20 < latest_ema50 else "Mixed")
    # Transparent 0-100 score: trend alignment + RSI zone + positive/negative return.
    score = 0
    score += 40 if last > latest_ema20 else 0
    score += 25 if latest_ema20 > latest_ema50 else 0
    score += 20 if latest_rsi >= 55 else (10 if latest_rsi >= 50 else 0)
    score += 15 if period_return > 0 else 0
    return {
        "Price": last,
        "Return %": period_return,
        "RSI (14)": latest_rsi,
        "EMA 20": latest_ema20,
        "EMA 50": latest_ema50,
        "Trend": trend,
        "Technical Score": score,
    }

def pivot_points(series, order=3):
    """Return positional swing highs and lows using a simple fractal window."""
    values = pd.to_numeric(series, errors="coerce").reset_index(drop=True)
    highs, lows = [], []
    for i in range(order, len(values) - order):
        window = values.iloc[i-order:i+order+1]
        if values.iloc[i] == window.max() and (window == values.iloc[i]).sum() == 1:
            highs.append(i)
        if values.iloc[i] == window.min() and (window == values.iloc[i]).sum() == 1:
            lows.append(i)
    return highs, lows


def advanced_snapshot(frame):
    """Rule-based technical levels/pattern candidates; not predictive guarantees."""
    data = frame.tail(120).copy().reset_index(drop=True)
    close = data["Close"].astype(float)
    highs, lows = pivot_points(data["High"], 3)
    recent_highs = [float(data.loc[i, "High"]) for i in highs[-5:]]
    recent_lows = [float(data.loc[i, "Low"]) for i in lows[-5:]]
    last = float(close.iloc[-1])

    # Nearest recent pivot levels, with rolling extrema as a fallback.
    resistance = min((x for x in recent_highs if x >= last), default=float(data["High"].tail(20).max()))
    support = max((x for x in recent_lows if x <= last), default=float(data["Low"].tail(20).min()))

    # Fit a line to recent swing lows/highs; the chart draws these same fitted lines.
    def slope_of(points, column):
        points = points[-4:]
        if len(points) < 2:
            return None
        xs = pd.Series(points, dtype=float)
        ys = data.loc[points, column].astype(float).reset_index(drop=True)
        return float(__import__("numpy").polyfit(xs, ys, 1)[0])

    low_slope = slope_of(lows, "Low")
    high_slope = slope_of(highs, "High")
    if low_slope is not None and low_slope > 0 and (high_slope is None or high_slope >= -0.001 * last):
        trendline = "Rising support"
    elif high_slope is not None and high_slope < 0 and (low_slope is None or low_slope <= 0.001 * last):
        trendline = "Falling resistance"
    else:
        trendline = "Sideways / unclear"

    # Candidate pattern checks on the latest swing points.
    pattern = "No clear pattern"
    def close_pct(a, b):
        return abs(a-b) / max(abs(a), abs(b), 1e-9) * 100
    if len(recent_highs) >= 3:
        a, b, c = recent_highs[-3:]
        if b > a * 1.015 and b > c * 1.015 and close_pct(a, c) <= 4:
            pattern = "Head & shoulders candidate"
        elif close_pct(a, b) <= 2.5 and close_pct(b, c) <= 2.5:
            pattern = "Possible triple top"
        elif close_pct(a, c) <= 2.0:
            pattern = "Possible double top"
    if pattern == "No clear pattern" and len(recent_lows) >= 3:
        a, b, c = recent_lows[-3:]
        if b < a * 0.985 and b < c * 0.985 and close_pct(a, c) <= 4:
            pattern = "Inverse head & shoulders candidate"
        elif close_pct(a, b) <= 2.5 and close_pct(b, c) <= 2.5:
            pattern = "Possible triple bottom"
        elif close_pct(a, c) <= 2.0:
            pattern = "Possible double bottom"
    if pattern == "No clear pattern" and len(highs) >= 3 and len(lows) >= 3:
        hs = [data.loc[i, "High"] for i in highs[-3:]]
        ls = [data.loc[i, "Low"] for i in lows[-3:]]
        if hs[-1] > hs[0] * 1.005 and abs(hs[-1]-hs[0]) / hs[0] < 0.03 and ls[-1] > ls[0] * 1.01:
            pattern = "Ascending triangle candidate"
        elif ls[-1] < ls[0] * 0.995 and abs(ls[-1]-ls[0]) / ls[0] < 0.03 and hs[-1] < hs[0] * 0.99:
            pattern = "Descending triangle candidate"

    # Conservative, transparent signal rules using completed candle values.
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    momentum = float(rsi(close, 14).iloc[-1]) if pd.notna(rsi(close, 14).iloc[-1]) else 50.0
    prior_high = float(data["High"].iloc[-21:-1].max()) if len(data) > 21 else resistance
    prior_low = float(data["Low"].iloc[-21:-1].min()) if len(data) > 21 else support
    if last > ema20.iloc[-1] > ema50.iloc[-1] and momentum >= 55 and last > prior_high:
        signal = "BUY breakout"
    elif last < ema20.iloc[-1] < ema50.iloc[-1] and momentum <= 45 and last < prior_low:
        signal = "SELL breakdown"
    elif last > ema20.iloc[-1] > ema50.iloc[-1] and momentum >= 55:
        signal = "Bullish setup"
    elif last < ema20.iloc[-1] < ema50.iloc[-1] and momentum <= 45:
        signal = "Bearish setup"
    else:
        signal = "WAIT / mixed"

    return {
        "Support": support,
        "Resistance": resistance,
        "Trendline": trendline,
        "Pattern Candidate": pattern,
        "Signal": signal,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_futures_master():
    response = requests.get(NSE_MASTER_URL, timeout=45)
    response.raise_for_status()
    items = json.loads(gzip.decompress(response.content).decode("utf-8"))
    master = pd.DataFrame(items)
    required = {"segment", "instrument_type", "underlying_symbol", "instrument_key", "expiry"}
    if not required.issubset(master.columns):
        raise ValueError("Upstox instrument master does not contain the expected futures fields.")
    futures = master[(master["segment"] == "NSE_FO") &
                     (master["instrument_type"] == "FUT") &
                     (master.get("underlying_type", "EQUITY") == "EQUITY")].copy()
    futures["expiry_date"] = pd.to_datetime(futures["expiry"], errors="coerce", unit="ms")
    # Some instrument-master versions provide expiry as a date string.
    if futures["expiry_date"].isna().all():
        futures["expiry_date"] = pd.to_datetime(futures["expiry"], errors="coerce")
    futures = futures.dropna(subset=["expiry_date"])
    futures["underlying_symbol"] = futures["underlying_symbol"].astype(str).str.upper()
    return futures


def fetch_future_oi(symbol, token):
    futures = load_stock_futures_master()
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    eligible = futures[(futures["underlying_symbol"] == symbol.upper()) & (futures["expiry_date"] >= today)]
    if eligible.empty:
        return None, "No current NSE stock-futures contract found for this symbol."
    contract = eligible.sort_values("expiry_date").iloc[0]
    end_day = date.today()
    start_day = end_day - timedelta(days=20)
    url = (f"{API_BASE}/historical-candle/{quote(str(contract['instrument_key']), safe='')}/days/1/"
           f"{end_day.isoformat()}/{start_day.isoformat()}")
    response = requests.get(url, headers=auth_headers(token), timeout=25)
    if response.status_code != 200:
        return None, f"Futures OI request failed: HTTP {response.status_code} — {response.text[:120]}"
    candles = (response.json().get("data") or {}).get("candles") or []
    if len(candles) < 2:
        return None, "Not enough futures candles/OI history returned."
    rows = sorted(candles, key=lambda x: x[0])
    df = pd.DataFrame(rows, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume", "OI"])
    for col in ["Close", "OI", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close", "OI"])
    if len(df) < 2:
        return None, "Upstox did not return usable OI values for this contract."
    prev, curr = df.iloc[-2], df.iloc[-1]
    price_change = (curr["Close"] / prev["Close"] - 1) * 100 if prev["Close"] else 0
    oi_change = (curr["OI"] / prev["OI"] - 1) * 100 if prev["OI"] else 0
    if price_change > 0 and oi_change > 0:
        interpretation = "Long buildup"
    elif price_change < 0 and oi_change > 0:
        interpretation = "Short buildup"
    elif price_change > 0 and oi_change < 0:
        interpretation = "Short covering"
    elif price_change < 0 and oi_change < 0:
        interpretation = "Long unwinding"
    else:
        interpretation = "Mixed / unchanged"
    return {
        "Contract": str(contract.get("trading_symbol", contract["instrument_key"])),
        "Expiry": contract["expiry_date"].date().isoformat(),
        "Latest OI": int(curr["OI"]),
        "Previous OI": int(prev["OI"]),
        "OI Change %": oi_change,
        "Futures Price Change %": price_change,
        "Interpretation": interpretation,
        "history": df,
    }, None


def render_stock_chart(frame, symbol, timeframe):
    data = frame.tail(100).copy().reset_index(drop=True)
    fig = go.Figure(data=[go.Candlestick(x=data["Timestamp"], open=data["Open"], high=data["High"],
                                         low=data["Low"], close=data["Close"], name=symbol)])
    stats = advanced_snapshot(data)
    fig.add_hline(y=stats["Support"], line_dash="dash", annotation_text="Support")
    fig.add_hline(y=stats["Resistance"], line_dash="dash", annotation_text="Resistance")
    hi, lo = pivot_points(data["High"], 3)[0], pivot_points(data["Low"], 3)[1]
    import numpy as np
    for points, col, label in [(lo[-4:], "Low", "Rising support trendline"),
                               (hi[-4:], "High", "Falling resistance trendline")]:
        if len(points) >= 2:
            x = np.array(points, dtype=float)
            y = data.loc[points, col].astype(float).to_numpy()
            slope, intercept = np.polyfit(x, y, 1)
            xx = np.array([x.min(), len(data)-1])
            fig.add_trace(go.Scatter(x=data.loc[xx.astype(int), "Timestamp"], y=slope*xx+intercept,
                                     mode="lines", name=label))
    fig.update_layout(title=f"{symbol} — {timeframe} technical chart", xaxis_rangeslider_visible=False,
                      height=560, margin=dict(l=20, r=20, t=55, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Support ₹{stats['Support']:,.2f} · Resistance ₹{stats['Resistance']:,.2f} · "
               f"{stats['Trendline']} · {stats['Pattern Candidate']} · {stats['Signal']}")


def scan_timeframe(token, universe, timeframe, progress, status, overall_start, total_jobs):
    settings = TIMEFRAMES[timeframe]
    benchmark_frame, error = fetch_candles("NSE_INDEX|Nifty 50", token, timeframe)
    if error:
        raise RuntimeError(f"{timeframe}: could not fetch Nifty 50 candles: {error}")
    benchmark_stats = technical_snapshot(benchmark_frame, settings["return_bars"])
    benchmark_return = benchmark_stats["Return %"]

    records, errors = [], []
    for position, row in enumerate(universe.itertuples(index=False), start=1):
        symbol = row.symbol
        frame, fetch_error = fetch_candles(row.instrument_key, token, timeframe)
        if fetch_error:
            errors.append((timeframe, symbol, fetch_error))
        else:
            try:
                stats = technical_snapshot(frame, settings["return_bars"])
                stats.update(advanced_snapshot(frame))
                stats["Symbol"] = symbol
                stats["Sector"] = row.sector
                stats["Nifty 50 Return %"] = benchmark_return
                stats["Relative Strength %"] = stats["Return %"] - benchmark_return
                # Combined score weights technical setup 60%, relative outperformance 40%.
                rs_component = max(0, min(100, 50 + stats["Relative Strength %"] * 2))
                stats["Combined Score"] = round(0.60 * stats["Technical Score"] + 0.40 * rs_component, 1)
                records.append(stats)
            except Exception as exc:
                errors.append((timeframe, symbol, str(exc)))
        completed = overall_start + position
        progress.progress(min(completed / total_jobs, 1.0), text=f"{timeframe}: scanned {position}/{len(universe)} stocks")
        status.caption(f"{timeframe} timeframe · {position}/{len(universe)} · {symbol}")
        # 3 timeframes x ~500 stocks: remain below Upstox historical-candle rate limits.
        time.sleep(0.13)

    result = pd.DataFrame(records)
    if result.empty:
        raise RuntimeError(f"No usable stock data returned for {timeframe}.")
    result = result.sort_values(["Combined Score", "Relative Strength %"], ascending=False).reset_index(drop=True)
    result.insert(0, "Rank", range(1, len(result) + 1))
    return result, benchmark_return, errors

def show_timeframe_panel(label, payload):
    df = payload["data"]
    benchmark = payload["benchmark"]
    left, mid, right = st.columns(3)
    left.metric("Stocks scanned", len(df))
    mid.metric("Nifty 50 return", f"{benchmark:+.2f}%")
    right.metric("Stocks outperforming Nifty 50", int((df["Relative Strength %"] > 0).sum()))

    st.caption(
        "Return is measured over the latest 20 completed candles for this timeframe. "
        "Relative strength = stock return minus Nifty 50 return. Technical Score uses EMA20, EMA50, RSI(14), and return. "
        "Combined Score weights technical strength 60% and relative strength 40%."
    )
    search = st.text_input(f"Search stock or sector — {label}", key=f"search_{label}")
    view = df.copy()
    if search:
        mask = view["Symbol"].str.contains(search, case=False, na=False) | view["Sector"].str.contains(search, case=False, na=False)
        view = view[mask]

    display_cols = ["Rank", "Symbol", "Sector", "Price", "Return %", "Nifty 50 Return %",
                    "Relative Strength %", "RSI (14)", "EMA 20", "EMA 50", "Trend",
                    "Technical Score", "Combined Score", "Signal", "Support", "Resistance",
                    "Trendline", "Pattern Candidate"]
    st.subheader(f"{label} — complete ranking")
    st.dataframe(
        view[display_cols].style.format({
            "Price": "₹{:,.2f}", "Return %": "{:+.2f}%", "Nifty 50 Return %": "{:+.2f}%",
            "Relative Strength %": "{:+.2f}%", "RSI (14)": "{:.1f}",
            "EMA 20": "₹{:,.2f}", "EMA 50": "₹{:,.2f}",
            "Technical Score": "{:.0f}", "Combined Score": "{:.1f}",
            "Support": "₹{:,.2f}", "Resistance": "₹{:,.2f}"
        }).background_gradient(subset=["Combined Score"], cmap="RdYlGn"),
        use_container_width=True, hide_index=True, height=480
    )

    strongest, weakest = st.columns(2)
    with strongest:
        st.subheader("Top 20 strongest")
        st.dataframe(df.head(20)[["Rank", "Symbol", "Relative Strength %", "RSI (14)", "Trend", "Combined Score"]]
                     .style.format({"Relative Strength %": "{:+.2f}%", "RSI (14)": "{:.1f}", "Combined Score": "{:.1f}"}),
                     use_container_width=True, hide_index=True)
    with weakest:
        st.subheader("Bottom 20 weakest")
        weak = df.sort_values(["Combined Score", "Relative Strength %"], ascending=True).head(20)
        st.dataframe(weak[["Rank", "Symbol", "Relative Strength %", "RSI (14)", "Trend", "Combined Score"]]
                     .style.format({"Relative Strength %": "{:+.2f}%", "RSI (14)": "{:.1f}", "Combined Score": "{:.1f}"}),
                     use_container_width=True, hide_index=True)

    st.subheader("Sector-wise strength")
    sector = (df.groupby("Sector", dropna=False)
              .agg(Stocks=("Symbol", "count"),
                   Avg_Relative_Strength=("Relative Strength %", "mean"),
                   Avg_Technical_Score=("Technical Score", "mean"),
                   Avg_Combined_Score=("Combined Score", "mean"),
                   Bullish_Stocks=("Trend", lambda values: int((values == "Bullish").sum())))
              .reset_index()
              .sort_values("Avg_Combined_Score", ascending=False))
    st.dataframe(sector.style.format({
        "Avg_Relative_Strength": "{:+.2f}%", "Avg_Technical_Score": "{:.1f}",
        "Avg_Combined_Score": "{:.1f}"
    }), use_container_width=True, hide_index=True)

    st.download_button(
        f"Download {label} ranking CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"nifty500_{label.lower().replace('-', '_')}_strength_{date.today().isoformat()}.csv",
        mime="text/csv",
        key=f"download_{label}"
    )
    if payload["errors"]:
        with st.expander(f"{label}: unavailable stock data ({len(payload['errors'])})"):
            st.dataframe(pd.DataFrame(payload["errors"], columns=["Timeframe", "Symbol", "Reason"]),
                         use_container_width=True, hide_index=True)

st.title("📈 NIFTY 500 MULTI-TIMEFRAME STRENGTH SCANNER")
st.caption("Upstox historical market data · Daily, Weekly and 4-Hour · Technical levels, pattern candidates and screening signals")

with st.sidebar:
    st.header("Scanner Settings")
    token_from_env = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token_from_env:
        try:
            token_from_env = str(st.secrets.get("UPSTOX_ACCESS_TOKEN", "")).strip()
        except Exception:
            token_from_env = ""
    token = st.text_input("Upstox Analytics Access Token", value=token_from_env, type="password",
                          help="Loaded from your local .env file. Never share this token.")
    run_scan = st.button("Run / Refresh all 3 timeframes", type="primary", use_container_width=True)
    st.caption("A full refresh makes about 1,500 historical-data requests and may take several minutes.")

if not token:
    st.warning("Upstox token not found. Add UPSTOX_ACCESS_TOKEN in Streamlit app Secrets.")
    st.stop()

if "multi_scan_data" not in st.session_state:
    st.session_state.multi_scan_data = None

if run_scan or st.session_state.multi_scan_data is None:
    try:
        with st.spinner("Loading Nifty 500 constituents and Upstox instrument list..."):
            constituents = load_nifty500()
            master = load_upstox_equity_master()
            universe = constituents.merge(master, left_on="symbol", right_on="trading_symbol", how="inner")
            universe = universe[["symbol", "sector", "instrument_key"]].drop_duplicates("symbol")
            st.session_state["scanner_universe"] = universe
        if len(universe) < 400:
            st.warning(f"Only {len(universe)} Nifty 500 constituents matched Upstox instruments ({len(universe)}).")
        if universe.empty:
            st.error("No Nifty 500 stocks matched the Upstox instrument master.")
            st.stop()

        total_jobs = len(universe) * len(TIMEFRAMES)
        progress = st.progress(0, text="Starting multi-timeframe scan...")
        status = st.empty()
        all_results = {}
        completed_before = 0
        for timeframe in TIMEFRAMES:
            data, benchmark, errors = scan_timeframe(
                token, universe, timeframe, progress, status, completed_before, total_jobs
            )
            all_results[timeframe] = {"data": data, "benchmark": benchmark, "errors": errors}
            completed_before += len(universe)
        progress.empty()
        status.empty()
        st.session_state.multi_scan_data = all_results
    except Exception as exc:
        st.error(f"Scanner could not complete: {exc}")
        st.info("Check the Upstox token, internet connection, and API response. A timeframe-level API error will be shown here.")
        st.stop()

results = st.session_state.multi_scan_data
tabs = st.tabs(["Daily (1D)", "Weekly (1W)", "4-Hour (4H)", "Combined overview"])
for tab, timeframe in zip(tabs[:3], TIMEFRAMES.keys()):
    with tab:
        show_timeframe_panel(timeframe, results[timeframe])

with tabs[3]:
    st.subheader("Cross-timeframe agreement")
    combined = None
    for timeframe, payload in results.items():
        subset = payload["data"][["Symbol", "Sector", "Combined Score", "Relative Strength %", "Trend"]].copy()
        subset = subset.rename(columns={
            "Combined Score": f"{timeframe} Score",
            "Relative Strength %": f"{timeframe} RS %",
            "Trend": f"{timeframe} Trend"
        })
        combined = subset if combined is None else combined.merge(subset, on=["Symbol", "Sector"], how="inner")
    score_cols = [f"{name} Score" for name in TIMEFRAMES]
    combined["Average Score"] = combined[score_cols].mean(axis=1)
    combined["Bullish Timeframes"] = sum((combined[f"{name} Trend"] == "Bullish").astype(int) for name in TIMEFRAMES)
    combined = combined.sort_values(["Average Score", "Bullish Timeframes"], ascending=False).reset_index(drop=True)
    combined.insert(0, "Rank", range(1, len(combined) + 1))
    st.caption("Stocks with higher average scores and more bullish timeframes appear first. This is a screening measure, not a trade signal.")
    st.dataframe(combined, use_container_width=True, hide_index=True, height=520)
    st.download_button("Download cross-timeframe overview CSV",
                       data=combined.to_csv(index=False).encode("utf-8"),
                       file_name=f"nifty500_multi_timeframe_{date.today().isoformat()}.csv",
                       mime="text/csv")


with st.expander("🔎 Advanced chart & pattern explorer", expanded=False):
    st.caption("Choose a stock and timeframe to view automatically detected support/resistance, fitted swing trendlines and pattern candidates. Patterns are heuristic candidates, not confirmed formations.")
    universe_for_chart = st.session_state.get("scanner_universe")
    if universe_for_chart is None:
        st.info("Run the scanner first to load the stock universe.")
    else:
        c1, c2 = st.columns(2)
        chart_symbol = c1.selectbox("Stock", universe_for_chart["symbol"].tolist(), key="chart_symbol")
        chart_tf = c2.selectbox("Chart timeframe", list(TIMEFRAMES.keys()), key="chart_tf")
        if st.button("Load technical chart", key="load_advanced_chart"):
            key = universe_for_chart.loc[universe_for_chart["symbol"] == chart_symbol, "instrument_key"].iloc[0]
            with st.spinner(f"Loading {chart_symbol} chart..."):
                chart_frame, chart_error = fetch_candles(key, token, chart_tf)
            if chart_error:
                st.error(chart_error)
            else:
                st.session_state["advanced_chart_payload"] = (chart_frame, chart_symbol, chart_tf)
        if st.session_state.get("advanced_chart_payload"):
            cached_frame, cached_symbol, cached_tf = st.session_state["advanced_chart_payload"]
            render_stock_chart(cached_frame, cached_symbol, cached_tf)

with st.expander("📊 Futures Open Interest (OI) analysis", expanded=False):
    st.caption("OI is fetched on demand from the nearest unexpired NSE stock-futures contract. It is available only for F&O stocks; it is not inferred from cash-equity candles.")
    oi_symbol = st.text_input("F&O stock symbol (e.g. RELIANCE, SBIN, INFY)", key="oi_symbol").strip().upper()
    if st.button("Fetch futures OI", key="fetch_oi"):
        if not oi_symbol:
            st.warning("Enter a stock symbol first.")
        else:
            with st.spinner(f"Fetching nearest futures contract and OI for {oi_symbol}..."):
                oi_result, oi_error = fetch_future_oi(oi_symbol, token)
            if oi_error:
                st.error(oi_error)
                st.session_state.pop("oi_payload", None)
            else:
                st.session_state["oi_payload"] = oi_result
    if st.session_state.get("oi_payload"):
        oi = st.session_state["oi_payload"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("OI change", f"{oi['OI Change %']:+.2f}%")
        m2.metric("Futures price change", f"{oi['Futures Price Change %']:+.2f}%")
        m3.metric("Latest OI", f"{oi['Latest OI']:,}")
        m4.metric("Market interpretation", oi["Interpretation"])
        st.write(f"**Contract:** {oi['Contract']}  ·  **Expiry:** {oi['Expiry']}")
        st.dataframe(oi["history"].tail(10), use_container_width=True, hide_index=True)


st.caption("Signals are rule-based technical screening flags, not personalised recommendations or guaranteed predictions. Confirm price action, liquidity, risk and position sizing independently. Historical data may be delayed or reflect the last completed candle.")
