"""Data layer: pulls monthly prices and the risk-free rate from Alpha Vantage.

Free-tier endpoints used:
  * TIME_SERIES_MONTHLY_ADJUSTED  -> dividend/split-adjusted monthly closes
  * TREASURY_YIELD (3-month)      -> risk-free rate proxy

The free tier allows ~25 requests/day, so every response is cached to disk.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://www.alphavantage.co/query"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"


class AlphaVantageError(RuntimeError):
    pass


def _get_api_key(api_key: str | None) -> str:
    key = api_key or os.getenv("ALPHAVANTAGE_API_KEY")
    if not key:
        raise AlphaVantageError(
            "No API key. Set ALPHAVANTAGE_API_KEY or pass --api-key "
            "(free key: https://www.alphavantage.co/support/#api-key)."
        )
    return key


def _request(params: dict, api_key: str, retries: int = 3) -> dict:
    params = {**params, "apikey": api_key}
    for attempt in range(retries):
        resp = requests.get(BASE_URL, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        # Alpha Vantage returns HTTP 200 with a "Note"/"Information" key when throttled
        msg = payload.get("Note") or payload.get("Information")
        if msg and attempt < retries - 1:
            time.sleep(15)
            continue
        if msg or "Error Message" in payload:
            raise AlphaVantageError(msg or payload["Error Message"])
        return payload
    raise AlphaVantageError("Request failed after retries")


def _cached(name: str, fetch) -> pd.Series:
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}.csv"
    if path.exists():
        s = pd.read_csv(path, index_col=0).iloc[:, 0]
        s.index = pd.PeriodIndex(s.index, freq="M")
        return s
    s = fetch()
    s.to_csv(path)
    return s


def get_monthly_prices(symbol: str, api_key: str | None = None) -> pd.Series:
    """Adjusted month-end close, indexed by monthly Period."""
    key = _get_api_key(api_key)

    def fetch():
        data = _request({"function": "TIME_SERIES_MONTHLY_ADJUSTED", "symbol": symbol}, key)
        series = data["Monthly Adjusted Time Series"]
        s = pd.Series({d: float(v["5. adjusted close"]) for d, v in series.items()}, name=symbol)
        s.index = pd.to_datetime(s.index).to_period("M")
        return s.sort_index()

    return _cached(f"prices_{symbol.upper()}", fetch)


def get_risk_free_monthly(api_key: str | None = None, maturity: str = "3month") -> pd.Series:
    """Monthly risk-free return (decimal) from the annualized T-bill yield."""
    key = _get_api_key(api_key)

    def fetch():
        data = _request({"function": "TREASURY_YIELD", "interval": "monthly",
                         "maturity": maturity}, key)
        df = pd.DataFrame(data["data"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")  # "." = missing
        s = pd.Series(df["value"].values, index=pd.to_datetime(df["date"]).dt.to_period("M"),
                      name="rf_annual_pct").dropna().sort_index()
        return s

    annual_pct = _cached(f"treasury_{maturity}", fetch)
    return ((1 + annual_pct / 100) ** (1 / 12) - 1).rename("rf")


def to_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def load_dataset(tickers: list[str], market: str = "SPY", years: int = 5,
                 api_key: str | None = None) -> pd.DataFrame:
    """Aligned monthly returns: one column per ticker plus 'market' and 'rf'."""
    cols = {t: to_returns(get_monthly_prices(t, api_key)) for t in tickers}
    cols["market"] = to_returns(get_monthly_prices(market, api_key))
    cols["rf"] = get_risk_free_monthly(api_key)
    df = pd.DataFrame(cols).dropna()
    # Drop the current, still-incomplete month
    df = df[df.index < pd.Timestamp.today().to_period("M")]
    return df.tail(years * 12)


def synthetic_dataset(betas: dict[str, float] | None = None, months: int = 60,
                      seed: int = 42) -> pd.DataFrame:
    """Simulated data with known betas, for demos/tests without an API key."""
    betas = betas or {"SIM_A": 0.55, "SIM_B": 0.90, "SIM_C": 1.25, "SIM_D": 1.80}
    rng = np.random.default_rng(seed)
    idx = pd.period_range(end=pd.Timestamp.today().to_period("M") - 1, periods=months, freq="M")
    rf = np.full(months, 0.04 / 12)
    mkt_ex = rng.normal(0.006, 0.045, months)
    df = pd.DataFrame({"market": rf + mkt_ex, "rf": rf}, index=idx)
    for t, b in betas.items():
        df[t] = rf + b * mkt_ex + rng.normal(0, 0.03, months)
    return df[[*betas, "market", "rf"]]
