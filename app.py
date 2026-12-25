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
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Nifty 500 Multi-Timeframe Strength Scanner", page_icon="📈", layout="wide")

API_BASE = "https://api.upstox.com/v3"
NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

TIMEFRAMES = {
    "Daily": {"unit": "days", "interval": "1", "history_days": 420, "return_bars": 20},
    "Weekly": {"unit": "weeks", "interval": "1", "history_days": 2200, "return_bars": 20},
    "4-Hour": {"unit": "hours", "interval": "4", "history_days": 30, "return_bars": 20},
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
    # Intraday/hour-based historical data has a shorter permitted date range.
    # Daily and weekly scans retain the 200-bar requirement for EMA200.
    minimum_bars = 21 if timeframe == "4-Hour" else 200
    if len(frame) < minimum_bars:
        return None, f"Only {len(frame)} candles; at least {minimum_bars} needed for this timeframe"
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
    ema10 = close.ewm(span=10, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema55 = close.ewm(span=55, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    rsi14 = rsi(close, 14)
    if len(close) <= return_bars:
        raise ValueError("Not enough candles for selected return period")
    last = float(close.iloc[-1])
    prior = float(close.iloc[-1 - return_bars])
    period_return = (last / prior - 1) * 100 if prior else 0.0
    latest_ema10 = float(ema10.iloc[-1])
    latest_ema21 = float(ema21.iloc[-1])
    latest_ema20 = float(ema20.iloc[-1])
    latest_ema50 = float(ema50.iloc[-1])
    latest_ema55 = float(ema55.iloc[-1])
    # Only display EMA200 when 200 candles are actually available.
    latest_ema200 = float(ema200.iloc[-1]) if len(close) >= 200 else None
    latest_rsi = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0

    # Fresh bullish crosses; require enough history for the slower EMA.
    ema10_21_cross = (
        "Insufficient data" if len(close) < 22 else
        ("Bullish Cross" if ema10.iloc[-2] <= ema21.iloc[-2]
         and ema10.iloc[-1] > ema21.iloc[-1] else "—")
    )
    ema21_55_cross = (
        "Insufficient data" if len(close) < 56 else
        ("Bullish Cross" if ema21.iloc[-2] <= ema55.iloc[-2]
         and ema21.iloc[-1] > ema55.iloc[-1] else "—")
    )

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
        "EMA 200": latest_ema200,
        "Price vs EMA 20": "Above" if last > latest_ema20 else "Below",
        "Price vs EMA 50": "Above" if last > latest_ema50 else "Below",
        "Price vs EMA 200": (
            "Above" if latest_ema200 is not None and last > latest_ema200 else
            "Below" if latest_ema200 is not None else "Insufficient data"
        ),
        "EMA 10/21 Crossover": ema10_21_cross,
        "EMA 21/55 Crossover": ema21_55_cross,
        "Trend": trend,
        "Technical Score": score,
    }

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
        "The 4-Hour scan uses a 30-day intraday window; EMA200 and the EMA21/55 crossover show Insufficient data until enough candles exist. "
        "Combined Score weights technical strength 60% and relative strength 40%."
    )
    search = st.text_input(f"Search stock or sector — {label}", key=f"search_{label}")
    view = df.copy()
    if search:
        mask = view["Symbol"].str.contains(search, case=False, na=False) | view["Sector"].str.contains(search, case=False, na=False)
        view = view[mask]

    display_cols = ["Rank", "Symbol", "Sector", "Price", "Return %", "Nifty 50 Return %",
                    "Relative Strength %", "RSI (14)", "EMA 20", "EMA 50", "EMA 200",
                    "Price vs EMA 20", "Price vs EMA 50", "Price vs EMA 200",
                    "EMA 10/21 Crossover", "EMA 21/55 Crossover", "Trend",
                    "Technical Score", "Combined Score"]
    st.subheader(f"{label} — complete ranking")
    st.dataframe(
        view[display_cols].style.format({
            "Price": "₹{:,.2f}", "Return %": "{:+.2f}%", "Nifty 50 Return %": "{:+.2f}%",
            "Relative Strength %": "{:+.2f}%", "RSI (14)": "{:.1f}",
            "EMA 20": "₹{:,.2f}", "EMA 50": "₹{:,.2f}", "EMA 200": "₹{:,.2f}",
            "Technical Score": "{:.0f}", "Combined Score": "{:.1f}"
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
st.caption("Upstox historical market data · Daily, Weekly and 4-Hour · Read-only screening tool")

with st.sidebar:
    st.header("Scanner Settings")
    token_from_env = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    token = st.text_input("Upstox Analytics Access Token", value=token_from_env, type="password",
                          help="Loaded from your local .env file. Never share this token.")
    run_scan = st.button("Run / Refresh all 3 timeframes", type="primary", use_container_width=True)
    st.caption("A full refresh makes about 1,500 historical-data requests and may take several minutes.")

if not token:
    st.warning("Upstox token not found. Check .env contains UPSTOX_ACCESS_TOKEN=your_token")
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

st.caption("Historical data may be delayed or reflect the last completed candle. Technical scores are screening metrics, not buy/sell recommendations.")
