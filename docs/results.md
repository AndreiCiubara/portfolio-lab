Out of sample, Jan 1959 to Mar 2017 (699 months). Net of 10 bps per unit of turnover; 120-month rolling estimation window; monthly rebalancing.

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | CVaR 95% (1m) | Turnover / yr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal weight (1/N) | 10.9% | 14.6% | 0.47 | 0.70 | -49.7% | -9.2% | 25% |
| Min variance (sample) | 11.0% | 12.3% | 0.55 | 0.85 | -35.6% | -7.2% | 68% |
| Min variance (Ledoit-Wolf) | 10.9% | 12.3% | 0.54 | 0.84 | -35.9% | -7.1% | 62% |
| Max Sharpe (historical means) | 9.8% | 16.2% | 0.38 | 0.57 | -47.7% | -10.4% | 198% |
| Risk parity (ERC) | 11.1% | 14.0% | 0.50 | 0.74 | -47.1% | -8.8% | 26% |
| Black-Litterman + momentum view | 12.1% | 15.5% | 0.52 | 0.77 | -41.5% | -9.5% | 518% |
| Market (cap-weighted) | 10.0% | 15.1% | 0.41 | 0.60 | -50.4% | -9.6% |  |

Sharpe ratio versus 1/N (Jobson-Korkie test with Memmel's correction):

| Strategy | Sharpe minus 1/N | Return correlation with 1/N | z | p-value |
|---|---:|---:|---:|---:|
| Min variance (sample) | +0.07 | 0.848 | 1.03 | 0.304 |
| Min variance (Ledoit-Wolf) | +0.07 | 0.832 | 0.88 | 0.377 |
| Max Sharpe (historical means) | -0.09 | 0.828 | -1.15 | 0.248 |
| Risk parity (ERC) | +0.03 | 0.998 | 2.86 | 0.004 |
| Black-Litterman + momentum view | +0.05 | 0.935 | 1.08 | 0.281 |
