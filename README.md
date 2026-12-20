# portfolio-lab

[![CI](https://github.com/AndreiCiubara/portfolio-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreiCiubara/portfolio-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-0B1B3F)
![License](https://img.shields.io/badge/license-MIT-0B1B3F)

Portfolio construction built from the equations up: **Markowitz**, **Ledoit-Wolf shrinkage**,
**Black-Litterman** and **risk parity**, each checked against a closed form or the original
paper. The repo also has a **walk-forward backtester** that tests them out of sample on
58 years of US industry returns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Growth of one dollar for 1/N, minimum variance, risk parity, maximum Sharpe, Black-Litterman and the market, drawn out of sample from 1959 to 2017; beside it the long-only efficient frontier of the twelve industries with the strategies' portfolios placed on it" src="docs/assets/hero-light.svg" width="100%">
</picture>

## Results

Twelve Fama-French industry portfolios, January 1959 to March 2017 (699 months). Every month
each strategy is re-estimated on the previous 120 months only. Weights are long-only and
fully invested, and returns are net of 10 bps per unit of turnover.

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | CVaR 95% (1m) | Turnover / yr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal weight (1/N) | 10.9% | 14.6% | 0.47 | 0.70 | -49.7% | -9.2% | 25% |
| Min variance (sample) | 11.0% | 12.3% | 0.55 | 0.85 | -35.6% | -7.2% | 68% |
| Min variance (Ledoit-Wolf) | 10.9% | 12.3% | 0.54 | 0.84 | -35.9% | -7.1% | 62% |
| Max Sharpe (historical means) | 9.8% | 16.2% | 0.38 | 0.57 | -47.7% | -10.4% | 198% |
| Risk parity (ERC) | 11.1% | 14.0% | 0.50 | 0.74 | -47.1% | -8.8% | 26% |
| Black-Litterman + momentum view | 12.1% | 15.5% | 0.52 | 0.77 | -41.5% | -9.5% | 518% |
| Market (cap-weighted) | 10.0% | 15.1% | 0.41 | 0.60 | -50.4% | -9.6% | |

| vs 1/N | Sharpe difference | Return correlation | p-value (Jobson-Korkie-Memmel) |
|---|---:|---:|---:|
| Min variance (sample) | +0.07 | 0.848 | 0.304 |
| Min variance (Ledoit-Wolf) | +0.07 | 0.832 | 0.377 |
| Max Sharpe (historical means) | -0.09 | 0.828 | 0.248 |
| Risk parity (ERC) | +0.03 | 0.998 | 0.004 |
| Black-Litterman + momentum view | +0.05 | 0.935 | 0.281 |

**What the numbers say**

- **Minimum variance gives the most reliable gain.** It runs 2.3 points less volatility than
  1/N and cuts the worst drawdown from -50% to -36%, for the same return. Over 58 years the
  Sharpe improvement is still not statistically significant (p = 0.38). Beating 1/N
  significantly is hard, which is DeMiguel, Garlappi & Uppal's (2009) result.
- **Feeding historical means into the optimiser loses money.** Max Sharpe is the worst
  strategy, below even the market, while trading 8x more than 1/N. Expected returns are far
  noisier than covariances, and the optimiser bets hardest on the noisiest estimates.
- **Risk parity is 1/N with balanced risk.** Its Sharpe edge is small (+0.03) but
  significant, because its returns correlate 0.998 with 1/N. When two strategies are almost
  the same, even a small difference stands out against the noise.
- **Black-Litterman with a momentum view has the highest return** (12.1% a year). It also
  trades five times its book every year, which costs about 0.5% a year here (already
  deducted) and would cost more with real market impact. Its Sharpe gain over 1/N is not
  significant (p = 0.28).
- **Shrinkage matters less than expected here.** The average Ledoit-Wolf intensity is 0.35,
  yet minimum variance barely changes: with 12 assets and 120 months the sample covariance is
  already well conditioned. Shrinkage does cut turnover from 68% to 62%. It would matter more
  in a universe with many assets per observation, such as single stocks.

## What's inside

| Module | What it does | How it is tested |
|---|---|---|
| [`estimators.py`](src/portfolio_lab/estimators.py) | Sample, EWMA and **Ledoit-Wolf** covariance (constant-correlation and identity targets) | Identity target matches scikit-learn to 1e-10; constant correlation matches an element-by-element implementation of the 2003 paper's formulas |
| [`optimize.py`](src/portfolio_lab/optimize.py) | **Minimum variance**, mean-variance, target return, **efficient frontier**, **max Sharpe**: convex QPs in cvxpy | Unconstrained cases match the closed forms; KKT conditions hold; max Sharpe beats 2,000 random portfolios |
| [`risk_parity.py`](src/portfolio_lab/risk_parity.py) | **Equal risk contribution** and general risk budgets: Spinu's convex formulation, solved by cyclical coordinate descent | Risk contributions equal the budgets to 1e-9; matches the closed form for uncorrelated assets |
| [`black_litterman.py`](src/portfolio_lab/black_litterman.py) | **Black-Litterman** posterior (mean and covariance), implied returns, He-Litterman or confidence-based view uncertainty | Equals the textbook precision-weighted formula; 100%-confidence views hold exactly; spill-over is proportional to covariance |
| [`style.py`](src/portfolio_lab/style.py) | **Returns-based style analysis** (Sharpe 1992): recovers the market's industry weights from returns | Recovers known weights; explains the market with R² > 0.99 over the last decade |
| [`backtest.py`](src/portfolio_lab/backtest.py) | **Walk-forward** engine: rolling or expanding windows, weight drift between rebalances, turnover costs | A strategy can only ever see data before the month it trades; costs and drift checked by hand |
| [`metrics.py`](src/portfolio_lab/metrics.py) | CAGR, volatility, Sharpe, Sortino, max drawdown, CVaR, **Sharpe-difference test** | Hand-computed cases |
| [`strategies.py`](src/portfolio_lab/strategies.py) | The six strategies in the study | Run end to end in CI |

There are 52 tests. CI runs them with ruff on Python 3.10, 3.12 and 3.13, then reruns the
whole study.

### The efficient frontier

![Efficient frontier](docs/frontier.png)

The frontier uses the last ten years of data and is computed in sample. Max Sharpe looks
best here because it is fitted to the same means it is judged on. Out of sample it was the
worst strategy.

### Where the risk comes from

![Weights and risk contributions](docs/risk_contributions.png)

1/N gives every industry the same weight but not the same risk: consumer durables carries
almost three times the risk share of utilities (14% against 5%). Minimum variance puts 80% of its weight into the two
calmest industries. Risk parity tilts the weights so that each industry contributes exactly
1/12 of the variance.

### Black-Litterman, step by step

![Black-Litterman prior and posterior](docs/black_litterman.png)

1. **Prior.** Style analysis estimates the market's industry weights. Reverse optimisation
   turns them into the returns that would make the market portfolio optimal:
   `pi = delta * Sigma * w_mkt`, with `delta = 2.5`.
2. **View.** Rank industries by 12-1 momentum. The top three are expected to beat the bottom
   three by 3% a year more than equilibrium implies, with He-Litterman uncertainty
   `Omega = P (tau Sigma) P'` and `tau = 0.05`.
3. **Posterior.** `mu_BL = pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P pi)`.
   Each industry moves in proportion to its covariance with the view portfolio. Here every
   industry rises, because the winners are cyclical and the view carries market exposure. The
   moves range from +0.3% a year for utilities to +2.8% for consumer durables, an industry
   the view never mentions but which moves with the winners.
4. **Weights.** Long-only mean-variance on the posterior mean and covariance.

The parameters are textbook defaults and a round 3% view. None of them were tuned on the
backtest.

## Quickstart

```bash
git clone https://github.com/AndreiCiubara/portfolio-lab.git
cd portfolio-lab
pip install -e ".[dev]"
pytest
python scripts/run_study.py        # rewrites docs/results.md and the figures
python scripts/render_hero.py      # rewrites the animated figure at the top of this page
```

```python
from portfolio_lab import (
    equal_risk_contribution, ledoit_wolf, load_industries, min_variance,
    risk_contributions, walk_forward,
)
from portfolio_lab.data import INDUSTRIES
from portfolio_lab.metrics import summary

df = load_industries()                       # monthly returns, 1949-2017
returns = df[INDUSTRIES].iloc[-120:]         # last ten years

cov, shrinkage = ledoit_wolf(returns)        # constant-correlation target
w_mv = min_variance(cov)                     # long-only by default
w_rp = equal_risk_contribution(cov)
print(risk_contributions(w_rp, cov))         # 1/12 each

# Walk-forward: every month, re-estimate on the previous 120 months.
res = walk_forward(
    df[INDUSTRIES],
    lambda window: min_variance(ledoit_wolf(window.assets)[0]),
    window=120,
    cost_bps=10,
)
print(summary(res.returns, df["RF"].loc[res.returns.index], res.turnover))
```

## Data

The bundled file is the value-weighted **12-industry portfolios** from
[Kenneth R. French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
January 1949 to March 2017, with the market return and the one-month T-bill rate. The
snapshot comes from the copy distributed with the `linearmodels` package. Industry
portfolios hold every listed stock, so there is no survivorship or ticker-selection bias.

To rerun the study on current data:

```bash
python scripts/refresh_data.py data/ff12_latest.csv
python scripts/run_study.py --data data/ff12_latest.csv --out docs/latest
```

## Limitations

- **One asset class.** These are US equity industries, so the risk parity here is not the
  usual stocks-bonds-commodities version.
- **Simple costs.** A flat 10 bps per unit of turnover, with no market impact, borrowing or
  taxes.
- **The Sharpe test assumes normal, independent returns.** A HAC or bootstrap test
  (Ledoit & Wolf 2008) would be more robust.
- **Approximate market weights.** The Black-Litterman prior uses style-analysis weights in
  place of true market capitalisations.

## References

- Markowitz (1952). Portfolio Selection. *Journal of Finance*.
- Black & Litterman (1992). Global Portfolio Optimization. *Financial Analysts Journal*.
- He & Litterman (1999). The Intuition Behind Black-Litterman Model Portfolios. Goldman Sachs.
- Sharpe (1992). Asset Allocation: Management Style and Performance Measurement. *Journal of Portfolio Management*.
- Ledoit & Wolf (2003). Honey, I Shrunk the Sample Covariance Matrix. *Journal of Portfolio Management*.
- Ledoit & Wolf (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. *Journal of Multivariate Analysis*.
- Maillard, Roncalli & Teiletche (2010). The Properties of Equally Weighted Risk Contribution Portfolios. *Journal of Portfolio Management*.
- Spinu (2013). An Algorithm for Computing Risk Parity Weights. SSRN.
- Griveau-Billion, Richard & Roncalli (2013). A Fast Algorithm for Computing High-Dimensional Risk Parity Portfolios. SSRN.
- Cornuejols & Tutuncu (2007). *Optimization Methods in Finance*. Cambridge University Press.
- Moskowitz & Grinblatt (1999). Do Industries Explain Momentum? *Journal of Finance*.
- DeMiguel, Garlappi & Uppal (2009). Optimal Versus Naive Diversification. *Review of Financial Studies*.
- Jobson & Korkie (1981); Memmel (2003). Tests of Sharpe ratio differences.

## License

MIT
