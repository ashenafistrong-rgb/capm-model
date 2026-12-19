# Capital Asset Pricing Model (CAPM) in Python

A quantitative tool that estimates **beta, Jensen's alpha, and CAPM expected returns** for any set of US stocks. It uses real market data from the Alpha Vantage API and tests whether each stock earned more or less than its risk justified.

Built by **Asher (AJ) Strong**. Industrial Engineering (Finance minor), University of Missouri.

---

## What it does

| Step | Detail |
|---|---|
| **Data** | Pulls dividend- and split-adjusted monthly prices (`TIME_SERIES_MONTHLY_ADJUSTED`) and the 3-month T-bill yield (`TREASURY_YIELD`) as the risk-free rate. Responses are cached to stay within the free API limit. |
| **Regression** | Runs OLS on the CAPM characteristic line: `Rᵢ − R_f = α + β(R_m − R_f) + ε`. The regression is written from scratch in NumPy, with standard errors, t-stats, p-values and 95% confidence intervals. |
| **Pricing** | Computes the expected return: `E[Rᵢ] = R_f + β · (E[R_m] − R_f)`. The market risk premium is either the historical average or a value you set (e.g. 5.5%). |
| **Performance** | Reports Jensen's alpha, Sharpe ratio, Treynor ratio, and R², which is the share of each stock's risk explained by the market. |
| **Stability** | Tracks how beta changes over time with a rolling 24-month beta. |
| **Charts** | Draws the characteristic lines, the Security Market Line (SML) with each stock's realized return plotted against it, and the rolling betas. |
| **Tests** | Unit tests check that the model recovers known betas from simulated data and that the market's own beta comes out as exactly 1. |

## Quick start

```bash
pip3 install -r requirements.txt

# 1) Try it with simulated data (no API key needed)
python3 main.py --demo

# 2) Real data — free key at https://www.alphavantage.co/support/#api-key
export ALPHAVANTAGE_API_KEY=your_key        # Windows: set ALPHAVANTAGE_API_KEY=your_key
python3 main.py --tickers AAPL MSFT KO NVDA --years 5

# Options
python3 main.py --tickers JPM XOM PG --market SPY --mrp 0.055 --window 36

# Run tests
python3 -m pytest -q
```

Results are saved to `output/` as `capm_results.csv`, `characteristic_lines.png`, `security_market_line.png` and `rolling_beta.png`.

> The free API tier allows about 25 requests per day. Each ticker uses 1 request, the market proxy uses 1, and the risk-free rate uses 1. Cached data in `data_cache/` is reused on later runs. Delete that folder to refresh the data.

## How to read the output

- **Beta > 1**: the stock tends to move more than the market. **Beta < 1**: it is more defensive.
- **Alpha** is the return left over after adjusting for market risk. A positive alpha means the stock beat what CAPM predicted. Check the **p-value**: with only 60 months of data, most alphas are not statistically different from zero, which is what CAPM itself predicts.
- On the **SML chart**, a stock above the line outperformed for its level of risk, and a stock below the line underperformed.
- **R²** is the share of a stock's variance that comes from market moves. The rest is company-specific risk, which can be diversified away.

## Project structure

```
capm/
  data.py    # Alpha Vantage client, caching, return construction, simulated data
  model.py   # OLS from scratch, CAPM estimation, rolling beta, summary table
  plots.py   # characteristic lines, SML, rolling beta
main.py      # command-line interface
tests/       # pytest unit tests
```

## Limitations and next steps

- CAPM uses a single factor (the market). A natural extension is the **Fama-French 3- and 5-factor models**.
- Betas estimated from history are noisy. Possible improvements are the **Blume adjustment** (`0.67β + 0.33`), Newey-West standard errors, or using weekly data.
- S&P 500 (SPY) is used as the market proxy, but the true market portfolio is broader than that (Roll's critique).
- The model could also be applied to portfolio construction, for example by building a minimum-variance portfolio and calculating its beta.
