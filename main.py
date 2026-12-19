"""Run the CAPM analysis from the command line.

Examples
--------
    python main.py --demo
    python main.py --tickers AAPL MSFT KO NVDA --years 5
    python main.py --tickers JPM XOM --market SPY --mrp 0.055
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from capm.data import load_dataset, synthetic_dataset
from capm.model import estimate_capm, summary_table
from capm.plots import plot_characteristic_lines, plot_rolling_betas, plot_sml


def parse_args():
    p = argparse.ArgumentParser(description="Estimate CAPM betas, alphas and expected returns.")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "KO", "NVDA"])
    p.add_argument("--market", default="SPY", help="Market proxy ticker (default SPY)")
    p.add_argument("--years", type=int, default=5, help="Lookback in years (default 5)")
    p.add_argument("--mrp", type=float, default=None,
                   help="Annual market risk premium, e.g. 0.055. Default: historical sample average")
    p.add_argument("--window", type=int, default=24, help="Rolling-beta window in months")
    p.add_argument("--api-key", default=None, help="Alpha Vantage key (or env ALPHAVANTAGE_API_KEY)")
    p.add_argument("--demo", action="store_true", help="Use simulated data (no API key needed)")
    p.add_argument("--out", default="output")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.demo:
        df = synthetic_dataset()
        tickers = [c for c in df.columns if c not in ("market", "rf")]
        print("Running on SIMULATED data (true betas: SIM_A 0.55, SIM_B 0.90, "
              "SIM_C 1.25, SIM_D 1.80)\n")
    else:
        tickers = [t.upper() for t in args.tickers]
        df = load_dataset(tickers, args.market.upper(), args.years, args.api_key)

    print(f"Sample: {df.index[0]} to {df.index[-1]}  ({len(df)} monthly observations)")
    results = [estimate_capm(df, t, args.mrp) for t in tickers]
    r0 = results[0]
    print(f"Risk-free rate: {r0.rf_annual:.2%}   Market risk premium: {r0.market_premium_annual:.2%}\n")

    table = summary_table(results)
    with pd.option_context("display.width", 140):
        print(table.to_string())

    pd.DataFrame([r.to_dict() for r in results]).to_csv(out / "capm_results.csv", index=False)
    plot_characteristic_lines(df, results, out)
    plot_sml(results, out)
    plot_rolling_betas(df, tickers, out, args.window)
    print(f"\nSaved results and charts to ./{out}/")


if __name__ == "__main__":
    main()
