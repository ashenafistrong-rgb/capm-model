"""CAPM estimation.

Regression (the "characteristic line"):
    R_i - R_f = alpha + beta * (R_m - R_f) + e

CAPM expected return:
    E[R_i] = R_f + beta * (E[R_m] - R_f)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class CAPMResult:
    ticker: str
    n_months: int
    beta: float
    beta_se: float
    beta_t: float
    beta_ci_low: float
    beta_ci_high: float
    alpha_annual: float          # Jensen's alpha, annualized
    alpha_t: float
    alpha_p: float
    r_squared: float
    rf_annual: float
    market_premium_annual: float
    capm_expected_return: float  # what CAPM says the stock *should* earn
    realized_return: float       # what it actually earned (annualized mean)
    volatility: float
    systematic_share: float      # share of variance explained by the market
    sharpe: float
    treynor: float

    def to_dict(self) -> dict:
        return asdict(self)


def ols(y: np.ndarray, x: np.ndarray) -> dict:
    """OLS of y on [1, x] with classic standard errors."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n, k = X.shape
    dof = n - k
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    t = coef / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    r2 = 1 - (resid @ resid) / np.sum((y - y.mean()) ** 2)
    return {"coef": coef, "se": se, "t": t, "p": p, "r2": r2, "dof": dof, "resid": resid}


def estimate_capm(df: pd.DataFrame, ticker: str, market_premium: float | None = None,
                  conf: float = 0.95) -> CAPMResult:
    """Fit CAPM for one ticker.

    df: monthly returns with columns [ticker, 'market', 'rf'].
    market_premium: annual equity risk premium to use for the expected return.
        None -> use the sample's historical average market excess return.
    """
    stock_ex = (df[ticker] - df["rf"]).to_numpy()
    mkt_ex = (df["market"] - df["rf"]).to_numpy()
    fit = ols(stock_ex, mkt_ex)
    alpha, beta = fit["coef"]
    t_crit = stats.t.ppf(0.5 + conf / 2, fit["dof"])

    rf_annual = df["rf"].mean() * 12
    mrp = market_premium if market_premium is not None else mkt_ex.mean() * 12
    vol = df[ticker].std() * np.sqrt(12)

    return CAPMResult(
        ticker=ticker,
        n_months=len(df),
        beta=beta,
        beta_se=fit["se"][1],
        beta_t=fit["t"][1],
        beta_ci_low=beta - t_crit * fit["se"][1],
        beta_ci_high=beta + t_crit * fit["se"][1],
        alpha_annual=alpha * 12,
        alpha_t=fit["t"][0],
        alpha_p=fit["p"][0],
        r_squared=fit["r2"],
        rf_annual=rf_annual,
        market_premium_annual=mrp,
        capm_expected_return=rf_annual + beta * mrp,
        realized_return=df[ticker].mean() * 12,
        volatility=vol,
        systematic_share=fit["r2"],
        sharpe=stock_ex.mean() * 12 / (stock_ex.std(ddof=1) * np.sqrt(12)),
        treynor=stock_ex.mean() * 12 / beta,
    )


def rolling_beta(df: pd.DataFrame, ticker: str, window: int = 24) -> pd.Series:
    stock_ex = df[ticker] - df["rf"]
    mkt_ex = df["market"] - df["rf"]
    return (stock_ex.rolling(window).cov(mkt_ex) / mkt_ex.rolling(window).var()).dropna()


def summary_table(results: list[CAPMResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Ticker": r.ticker,
            "Beta": round(r.beta, 2),
            "Beta 95% CI": f"[{r.beta_ci_low:.2f}, {r.beta_ci_high:.2f}]",
            "R²": round(r.r_squared, 2),
            "CAPM E[R]": f"{r.capm_expected_return:.1%}",
            "Realized": f"{r.realized_return:.1%}",
            "Alpha (ann.)": f"{r.alpha_annual:+.1%}",
            "Alpha p-val": round(r.alpha_p, 3),
            "Sharpe": round(r.sharpe, 2),
            "Treynor": f"{r.treynor:.1%}",
        })
    return pd.DataFrame(rows).set_index("Ticker")
