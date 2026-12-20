"""Reproduce the study in the README: backtest every strategy, write the results table and
the figures in docs/.

    python scripts/run_study.py                  # bundled 1949-2017 snapshot
    python scripts/run_study.py --data my.csv    # e.g. a file written by refresh_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio_lab import metrics  # noqa: E402
from portfolio_lab.backtest import Window, walk_forward  # noqa: E402
from portfolio_lab.data import INDUSTRIES, INDUSTRY_NAMES, load_industries  # noqa: E402
from portfolio_lab.estimators import ledoit_wolf  # noqa: E402
from portfolio_lab.optimize import efficient_frontier, risk_contributions  # noqa: E402
from portfolio_lab.strategies import STRATEGIES, BlackLittermanMomentum  # noqa: E402

WINDOW = 120  # months of history used for each estimate
COST_BPS = 10.0
DOCS = Path(__file__).resolve().parents[1] / "docs"

# Chart styling: categorical slots in fixed order; a strategy keeps its colour in every figure.
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {
    "Equal weight (1/N)": "#257de0",
    "Min variance (Ledoit-Wolf)": "#f47230",
    "Risk parity (ERC)": "#00b894",
    "Max Sharpe (historical means)": "#f2a600",
    "Black-Litterman + momentum view": "#ee7fac",
    "Market (cap-weighted)": INK_2,
}
SHORT = {
    "Equal weight (1/N)": "1/N",
    "Min variance (sample)": "Min var (sample)",
    "Min variance (Ledoit-Wolf)": "Min variance",
    "Risk parity (ERC)": "Risk parity",
    "Max Sharpe (historical means)": "Max Sharpe",
    "Black-Litterman + momentum view": "Black-Litterman",
    "Market (cap-weighted)": "Market",
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK,
        "font.size": 10,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    }
)


def subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def run_backtests(df: pd.DataFrame) -> dict[str, object]:
    assets, rf, mkt = df[INDUSTRIES], df["RF"], df["Mkt"]
    results = {}
    for name, strategy in STRATEGIES.items():
        results[name] = walk_forward(
            assets, strategy, WINDOW, risk_free=rf, market=mkt, cost_bps=COST_BPS
        )
    return results


def results_table(df: pd.DataFrame, results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rf = df["RF"]
    oos = next(iter(results.values())).returns.index
    rows = {
        name: metrics.summary(r.returns, rf.loc[oos], r.turnover) for name, r in results.items()
    }
    rows["Market (cap-weighted)"] = metrics.summary(df["Mkt"].loc[oos], rf.loc[oos])
    table = pd.DataFrame(rows).T

    base = results["Equal weight (1/N)"].returns
    tests = {}
    for name, r in results.items():
        if name == "Equal weight (1/N)":
            continue
        t = metrics.sharpe_difference_test(r.returns, base, rf.loc[oos])
        corr = np.corrcoef(r.returns, base)[0, 1]
        tests[name] = {
            "Sharpe minus 1/N": t.sharpe_a - t.sharpe_b,
            "corr": corr,
            "z": t.z,
            "p-value": t.p_value,
        }
    return table, pd.DataFrame(tests).T


def to_markdown(table: pd.DataFrame, tests: pd.DataFrame, period: str) -> str:
    pct = ["CAGR", "Volatility", "Max drawdown", "CVaR 95% (monthly)"]
    lines = [
        f"Out of sample, {period}. Net of {COST_BPS:.0f} bps per unit of turnover; "
        f"{WINDOW}-month rolling estimation window; monthly rebalancing.",
        "",
        "| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | CVaR 95% (1m) "
        "| Turnover / yr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in table.iterrows():
        cells = [f"{row[c] * 100:.1f}%" for c in pct[:2]]
        cells += [f"{row['Sharpe']:.2f}", f"{row['Sortino']:.2f}"]
        cells += [f"{row[c] * 100:.1f}%" for c in pct[2:]]
        turnover = row.get("Turnover / yr")
        cells.append("" if pd.isna(turnover) else f"{turnover * 100:.0f}%")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Sharpe ratio versus 1/N (Jobson-Korkie test with Memmel's correction):",
        "",
        "| Strategy | Sharpe minus 1/N | Return correlation with 1/N | z | p-value |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in tests.iterrows():
        lines.append(
            f"| {name} | {row['Sharpe minus 1/N']:+.2f} | {row['corr']:.3f} | {row['z']:.2f} "
            f"| {row['p-value']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def plot_growth(df: pd.DataFrame, results: dict, path: Path) -> None:
    oos = next(iter(results.values())).returns.index
    series = {name: results[name].returns for name in COLORS if name in results}
    series["Market (cap-weighted)"] = df["Mkt"].loc[oos]
    wealth = {name: (1 + r).cumprod() for name, r in series.items()}
    order = sorted(wealth, key=lambda n: wealth[n].iloc[-1], reverse=True)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = oos.to_timestamp()
    for name in order:
        ax.plot(
            x,
            wealth[name].to_numpy(),
            color=COLORS[name],
            linewidth=2 if name != "Market (cap-weighted)" else 1.6,
            label=f"{SHORT[name]}  (${wealth[name].iloc[-1]:,.0f})",
            solid_capstyle="round",
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_title("Growth of $1, out of sample", pad=22)
    subtitle(
        ax,
        f"{x[0]:%b %Y} to {x[-1]:%b %Y}, net of {COST_BPS:.0f} bps trading costs. "
        "Log scale. Legend sorted by final value.",
    )
    ax.set_xlim(x[0], x[-1])
    ax.legend(loc="upper left", handlelength=1.6)
    fig.savefig(path)
    plt.close(fig)


def plot_frontier(df: pd.DataFrame, path: Path) -> None:
    hist = df.iloc[-WINDOW:]
    assets = hist[INDUSTRIES]
    excess = assets.sub(hist["RF"], axis=0)
    mu = excess.mean().to_numpy() * 12
    cov, _ = ledoit_wolf(assets)
    cov = cov * 12
    frontier = efficient_frontier(mu, cov, n_points=60)
    window = Window(assets=assets, risk_free=hist["RF"], market=hist["Mkt"])

    fig, ax = plt.subplots(figsize=(9, 5.6))
    vols = np.sqrt(np.diag(cov))
    ax.scatter(vols * 100, mu * 100, s=34, color=SURFACE, edgecolor=INK_2, linewidth=1.2, zorder=3)
    label_offsets = {"NoDur": (6, -12, "left"), "Chems": (-7, -3, "right")}
    for code, v, m in zip(INDUSTRIES, vols, mu, strict=True):
        dx, dy, ha = label_offsets.get(code, (6, -3, "left"))
        ax.annotate(
            code,
            (v * 100, m * 100),
            xytext=(dx, dy),
            ha=ha,
            textcoords="offset points",
            color=INK_2,
            fontsize=8.5,
        )
    ax.plot(
        frontier.volatilities * 100,
        frontier.returns * 100,
        color=INK,
        linewidth=2,
        solid_capstyle="round",
        zorder=2,
    )
    ax.annotate(
        "Efficient frontier (long-only)",
        (frontier.volatilities[-1] * 100, frontier.returns[-1] * 100),
        xytext=(-14, 14),
        textcoords="offset points",
        color=INK,
        fontsize=9,
        ha="right",
    )
    ax.set_ylim(top=frontier.returns.max() * 100 + 0.8)

    picks = [
        "Equal weight (1/N)",
        "Min variance (Ledoit-Wolf)",
        "Risk parity (ERC)",
        "Max Sharpe (historical means)",
    ]
    offsets = {
        "Equal weight (1/N)": (8, -12),
        "Min variance (Ledoit-Wolf)": (-8, 8),
        "Risk parity (ERC)": (-8, -4),
        "Max Sharpe (historical means)": (-8, 8),
    }
    for name in picks:
        w = STRATEGIES[name](window)
        v, m = np.sqrt(w @ cov @ w) * 100, w @ mu * 100
        ax.scatter(v, m, s=90, color=COLORS[name], edgecolor=SURFACE, linewidth=2, zorder=4)
        dx, dy = offsets[name]
        ax.annotate(
            SHORT[name],
            (v, m),
            xytext=(dx, dy),
            textcoords="offset points",
            color=INK,
            fontsize=9.5,
            fontweight="bold",
            ha="left" if dx > 0 else "right",
        )
    ax.set_xlim(left=frontier.volatilities.min() * 100 - 3.5)
    ax.set_xlabel("Expected volatility (annualised, %)")
    ax.set_ylabel("Expected excess return (annualised, %)")
    start, end = hist.index[0].strftime("%b %Y"), hist.index[-1].strftime("%b %Y")
    ax.set_title("Efficient frontier of the 12 industries", pad=22)
    subtitle(
        ax,
        f"Estimated on {start} to {end}: historical means, Ledoit-Wolf covariance. "
        "In-sample, so it flatters Max Sharpe.",
    )
    fig.savefig(path)
    plt.close(fig)


def plot_risk_contributions(df: pd.DataFrame, path: Path) -> None:
    hist = df.iloc[-WINDOW:]
    window = Window(assets=hist[INDUSTRIES], risk_free=hist["RF"], market=hist["Mkt"])
    cov, _ = ledoit_wolf(hist[INDUSTRIES])
    picks = ["Equal weight (1/N)", "Min variance (Ledoit-Wolf)", "Risk parity (ERC)"]
    markers = {
        "Equal weight (1/N)": "o",
        "Min variance (Ledoit-Wolf)": "s",
        "Risk parity (ERC)": "D",
    }
    weights = {n: STRATEGIES[n](window) for n in picks}
    rcs = {n: risk_contributions(w, cov) for n, w in weights.items()}

    order = np.argsort(np.sqrt(np.diag(cov)))  # least volatile industry at the top
    labels = [INDUSTRY_NAMES[INDUSTRIES[i]] for i in order]
    y = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    panels = [(axes[0], weights, "Portfolio weight"), (axes[1], rcs, "Share of portfolio risk")]
    for ax, data, title in panels:
        for n in picks:
            ax.scatter(
                data[n][order] * 100,
                y,
                s=56,
                marker=markers[n],
                color=COLORS[n],
                edgecolor=SURFACE,
                linewidth=1.5,
                label=SHORT[n],
                zorder=3,
            )
        ax.set_title(title, fontsize=11.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlim(left=-2)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    axes[1].axvline(100 / len(order), color=AXIS, linewidth=1, zorder=1)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.78, bottom=0.08, wspace=0.08)
    start, end = hist.index[0].strftime("%b %Y"), hist.index[-1].strftime("%b %Y")
    fig.text(
        0.01,
        0.975,
        "Where the risk comes from",
        fontsize=13,
        fontweight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.01,
        0.925,
        f"Covariance estimated on {start} to {end}. Industries sorted from least to most "
        "volatile; the grey line marks an equal 1/12 share.",
        color=INK_2,
        fontsize=9.5,
        va="top",
    )
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", ncol=3, bbox_to_anchor=(0.0, 0.9))
    fig.savefig(path)
    plt.close(fig)


def plot_black_litterman(df: pd.DataFrame, path: Path) -> None:
    hist = df.iloc[-WINDOW:]
    window = Window(assets=hist[INDUSTRIES], risk_free=hist["RF"], market=hist["Mkt"])
    model = BlackLittermanMomentum()
    cov, _ = ledoit_wolf(window.assets)
    prior = model.prior(window, cov)
    P, _ = model.view(window, prior)
    post = model.posterior(window).mean * 12
    prior = prior * 12
    order = np.argsort(prior)[::-1]
    y = np.arange(len(order))[::-1]
    color = COLORS["Black-Litterman + momentum view"]

    fig, ax = plt.subplots(figsize=(9, 5.6))
    for yi, i in zip(y, order, strict=True):
        ax.annotate(
            "",
            xy=(post[i] * 100, yi),
            xytext=(prior[i] * 100, yi),
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK_2,
                "linewidth": 1.2,
                "shrinkA": 5,
                "shrinkB": 5,
            },
        )
        tag = {1: "momentum winner", -1: "momentum loser"}.get(int(np.sign(P[0, i])))
        if tag:
            ax.annotate(
                tag,
                (max(prior[i], post[i]) * 100, yi),
                xytext=(10, -3),
                textcoords="offset points",
                color=INK_2,
                fontsize=8.5,
            )
    ax.scatter(
        prior[order] * 100,
        y,
        s=56,
        color=SURFACE,
        edgecolor=INK_2,
        linewidth=1.5,
        label="Prior: market-implied equilibrium",
        zorder=3,
    )
    ax.scatter(
        post[order] * 100,
        y,
        s=56,
        color=color,
        edgecolor=SURFACE,
        linewidth=1.5,
        label="Posterior: prior + momentum view",
        zorder=4,
    )
    ax.set_yticks(y, [INDUSTRY_NAMES[INDUSTRIES[i]] for i in order])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Expected excess return (annualised)")
    ax.legend(loc="lower right")
    end = hist.index[-1].strftime("%b %Y")
    ax.set_title("Black-Litterman: one view moves all twelve expected returns", pad=22)
    subtitle(
        ax,
        f"As of {end}. View: the top-3 momentum industries beat the bottom-3 by "
        f"{model.alpha:.0%} a year more than equilibrium implies.",
    )
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="dataset CSV (default: bundled snapshot)")
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_industries(args.data)
    results = run_backtests(df)
    table, tests = results_table(df, results)
    oos = next(iter(results.values())).returns.index
    period = f"{oos[0].strftime('%b %Y')} to {oos[-1].strftime('%b %Y')} ({len(oos)} months)"
    md = to_markdown(table, tests, period)
    (args.out / "results.md").write_text(md)
    print(md)

    plot_growth(df, results, args.out / "growth.png")
    plot_frontier(df, args.out / "frontier.png")
    plot_risk_contributions(df, args.out / "risk_contributions.png")
    plot_black_litterman(df, args.out / "black_litterman.png")
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
