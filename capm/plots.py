"""Charts: characteristic lines, the Security Market Line, and rolling betas."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .model import CAPMResult, rolling_beta

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
COLORS = ["#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#7d5ba6", "#3d405b"]


def plot_characteristic_lines(df: pd.DataFrame, results: list[CAPMResult], out: Path) -> Path:
    n = len(results)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    mkt_ex = (df["market"] - df["rf"]) * 100
    for ax, r, c in zip(axes.flat, results, COLORS * 5):
        y = (df[r.ticker] - df["rf"]) * 100
        ax.scatter(mkt_ex, y, s=14, alpha=0.6, color=c)
        xs = np.linspace(mkt_ex.min(), mkt_ex.max(), 50)
        ax.plot(xs, r.alpha_annual / 12 * 100 + r.beta * xs, color="black", lw=1.5)
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_title(f"{r.ticker}  β = {r.beta:.2f}   R² = {r.r_squared:.2f}")
        ax.set_xlabel("Market excess return (%)")
        ax.set_ylabel("Stock excess return (%)")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("CAPM characteristic lines (monthly)", fontweight="bold")
    fig.tight_layout()
    path = out / "characteristic_lines.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sml(results: list[CAPMResult], out: Path) -> Path:
    rf = results[0].rf_annual
    mrp = results[0].market_premium_annual
    max_b = max(2.0, max(r.beta for r in results) * 1.15)
    betas = np.linspace(0, max_b, 50)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(betas, (rf + betas * mrp) * 100, color="black", lw=2, label="Security Market Line")
    ax.scatter([1.0], [(rf + mrp) * 100], marker="D", color="grey", zorder=3, label="Market (β = 1)")
    for r, c in zip(results, COLORS * 5):
        ax.scatter(r.beta, r.realized_return * 100, s=70, color=c, zorder=3)
        ax.vlines(r.beta, r.capm_expected_return * 100, r.realized_return * 100,
                  color=c, ls=":", lw=1)
        # label above if the stock beat the SML, below if it lagged -> fewer collisions
        dy = 6 if r.alpha_annual >= 0 else -12
        ax.annotate(f"{r.ticker} (α {r.alpha_annual:+.1%})", (r.beta, r.realized_return * 100),
                    xytext=(8, dy), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Beta (systematic risk)")
    ax.set_ylabel("Annual return (%)")
    ax.set_title("Security Market Line vs realized returns\n"
                 "above the line = outperformed its risk, below = underperformed", fontsize=10)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    path = out / "security_market_line.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_rolling_betas(df: pd.DataFrame, tickers: list[str], out: Path, window: int = 24) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for t, c in zip(tickers, COLORS * 5):
        rb = rolling_beta(df, t, window)
        ax.plot(rb.index.to_timestamp(), rb.values, color=c, lw=1.8, label=t)
    ax.axhline(1, color="grey", ls="--", lw=1)
    ax.set_ylabel("Beta")
    ax.set_title(f"Rolling {window}-month beta", fontweight="bold")
    ax.legend(frameon=False, ncol=min(len(tickers), 5))
    fig.tight_layout()
    path = out / "rolling_beta.png"
    fig.savefig(path)
    plt.close(fig)
    return path
