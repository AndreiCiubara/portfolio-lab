"""Render the animated README hero, docs/assets/hero-{light,dark}.svg, from the real backtest.

    python scripts/render_hero.py

Left: growth of $1 for each strategy, out of sample from 1959 to 2017 and net of trading
costs, revealed by a sweep through time. Right: the long-only efficient frontier of the twelve
industries on the last ten years of data, with the industries and the strategies' portfolios
placed on it.

Animation is CSS keyframes plus SMIL <animateMotion>, both of which GitHub plays inside
<img>; reduced-motion readers see the final frame.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_study import COST_BPS, SHORT, WINDOW, run_backtests

from portfolio_lab.backtest import Window
from portfolio_lab.data import INDUSTRIES, load_industries
from portfolio_lab.estimators import ledoit_wolf
from portfolio_lab.optimize import efficient_frontier
from portfolio_lab.strategies import STRATEGIES

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
MARKET = "Market (cap-weighted)"
LINES = [
    "Equal weight (1/N)",
    "Min variance (Ledoit-Wolf)",
    "Risk parity (ERC)",
    "Max Sharpe (historical means)",
    "Black-Litterman + momentum view",
    MARKET,
]
PICKS = LINES[:4]
EPISODES = [("1974-09", "1973–74"), ("2002-09", "2000–02"), ("2009-02", "2008–09")]


@dataclass(frozen=True)
class Theme:
    surface: str
    border: str
    ink: str
    ink2: str
    grid: str
    colors: dict[str, str]


THEMES = {
    "light": Theme(
        surface="#ffffff",
        border="#d1d9e0",
        ink="#1f2328",
        ink2="#59636e",
        grid="#e6eaef",
        colors=dict(
            zip(
                LINES,
                ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#59636e"],
                strict=True,
            )
        ),
    ),
    "dark": Theme(
        surface="#0d1117",
        border="#3d444d",
        ink="#f0f6fc",
        ink2="#9198a1",
        grid="#21262d",
        colors=dict(
            zip(
                LINES,
                ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9198a1"],
                strict=True,
            )
        ),
    ),
}


def s(t: float) -> str:
    return f"{t:.2f}s"


# --- Data ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Study:
    months: pd.PeriodIndex
    wealth: dict[str, np.ndarray]
    vols: np.ndarray  # industries, annualised
    mus: np.ndarray  # industries, annualised excess return
    frontier_vol: np.ndarray
    frontier_mu: np.ndarray
    picks: dict[str, tuple[float, float]]  # strategy -> (vol, mu) on the last window
    window: str


def run() -> Study:
    df = load_industries(None)
    results = run_backtests(df)
    oos = results[LINES[0]].returns.index
    series = {name: results[name].returns for name in LINES if name in results}
    series[MARKET] = df["Mkt"].loc[oos]
    wealth = {name: (1 + r).cumprod().to_numpy() for name, r in series.items()}

    hist = df.iloc[-WINDOW:]
    assets = hist[INDUSTRIES]
    mu = assets.sub(hist["RF"], axis=0).mean().to_numpy() * 12
    cov, _ = ledoit_wolf(assets)
    cov = cov * 12
    frontier = efficient_frontier(mu, cov, n_points=60)
    window = Window(assets=assets, risk_free=hist["RF"], market=hist["Mkt"])
    picks = {}
    for name in PICKS:
        w = STRATEGIES[name](window)
        picks[name] = (float(np.sqrt(w @ cov @ w)), float(w @ mu))
    return Study(
        months=oos,
        wealth=wealth,
        vols=np.sqrt(np.diag(cov)),
        mus=mu,
        frontier_vol=frontier.volatilities,
        frontier_mu=frontier.returns,
        picks=picks,
        window=f"{hist.index[0]:%b %Y} to {hist.index[-1]:%b %Y}",
    )


# --- Layout --------------------------------------------------------------------------------------

W, H = 1040, 532
X0, X1, Y0, Y1 = 78, 530, 84, 470  # growth chart
W_LO, W_HI = 0.7, 1400.0
FX0, FX1, FY0, FY1 = 716, 1004, 84, 470  # frontier chart
VOL_LO, MU_LO, MU_HI = 0.07, 0.03, 0.125
SWEEP_START, SWEEP = 0.6, 6.0
DONE = SWEEP_START + SWEEP


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Move label positions apart, in order, so neighbours are at least ``gap`` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [ys[i] for i in order]
    for _ in range(50):
        moved = False
        for k in range(1, len(placed)):
            if placed[k] - placed[k - 1] < gap:
                mid = (placed[k] + placed[k - 1]) / 2
                placed[k - 1], placed[k] = mid - gap / 2, mid + gap / 2
                moved = True
        placed = [min(max(p, lo), hi) for p in placed]
        if not moved:
            break
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = placed[k]
    return out


def place_labels(
    items: list[tuple[str, float, float, float]],
    dots: list[tuple[float, float, float]],
    path: list[tuple[float, float]],
    bounds: tuple[float, float, float, float],
) -> list[tuple[float, float, str]]:
    """Greedy label placement: for each (text, x, y, char width), take the first offset whose
    box clears every other dot, the curve and the labels already placed."""
    candidates = [
        (8, 4, "start"),
        (-8, 4, "end"),
        (0, -9, "middle"),
        (0, 17, "middle"),
        (8, -6, "start"),
        (-8, -6, "end"),
        (8, 14, "start"),
        (-8, 14, "end"),
    ]
    boxes: list[tuple[float, float, float, float]] = []
    out = []
    for text, x, y, cw in items:
        width = cw * len(text)
        best = None
        for dx, dy, anchor in candidates:
            left = x + dx - {"start": 0, "middle": width / 2, "end": width}[anchor]
            box = (left - 2, y + dy - 10, left + width + 2, y + dy + 3)
            if box[0] < bounds[0] or box[2] > bounds[2] or box[1] < bounds[1] or box[3] > bounds[3]:
                continue
            hit = any(
                box[0] - r < cx < box[2] + r and box[1] - r < cy < box[3] + r
                for cx, cy, r in dots
                if (cx, cy) != (x, y)
            )
            hit = hit or any(box[0] < px < box[2] and box[1] < py < box[3] for px, py in path)
            hit = hit or any(
                box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes
            )
            if not hit:
                best = (x + dx, y + dy, anchor, box)
                break
        if best is None:
            dx, dy, anchor = candidates[0]
            best = (x + dx, y + dy, anchor, (x, y, x, y))
        boxes.append(best[3])
        out.append(best[:3])
    return out


def build(study: Study, theme: Theme) -> str:
    n = len(study.months)

    def xm(i: float) -> float:
        return X0 + i / (n - 1) * (X1 - X0)

    def yw(v: float) -> float:
        frac = (math.log(v) - math.log(W_LO)) / (math.log(W_HI) - math.log(W_LO))
        return Y1 - frac * (Y1 - Y0)

    def at(x: float) -> float:
        return SWEEP_START + SWEEP * (x - X0) / (X1 - X0)

    vol_lo, vol_hi = VOL_LO, max(study.vols.max(), study.frontier_vol.max()) + 0.02
    mu_lo, mu_hi = MU_LO, MU_HI

    def fx(v: float) -> float:
        return FX0 + (v - vol_lo) / (vol_hi - vol_lo) * (FX1 - FX0)

    def fy(m: float) -> float:
        return FY1 - (m - mu_lo) / (mu_hi - mu_lo) * (FY1 - FY0)

    out: list[str] = []
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="title desc">'
        f'<title id="title">portfolio-lab: growth of $1 out of sample, {study.months[0]:%Y} to '
        f"{study.months[-1]:%Y}, and the efficient frontier of twelve US industries</title>"
        f'<desc id="desc">A sweep through {n} months draws the growth of one dollar for five '
        f"portfolio strategies and the market, net of trading costs. Beside it, the long-only "
        f"efficient frontier of twelve industries is traced, and the 1/N, minimum-variance, risk-"
        f"parity and maximum-Sharpe portfolios are placed on it.</desc>"
    )
    out.append(f"""<style>
svg{{font-family:system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}}
.mono{{font-family:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}}
.fx{{transform-box:fill-box;transform-origin:center}}
.on{{animation:on .5s ease both}}
.pop{{animation:pop .45s cubic-bezier(.2,.9,.3,1.4) both}}
.draw{{stroke-dasharray:1 1;animation:draw 1.6s ease-in-out both}}
.curtain{{transform-box:fill-box;transform-origin:right center;transform:scaleX(0);animation:sweep {s(SWEEP)} linear {s(SWEEP_START)} both}}
.head{{opacity:0;animation:head {s(SWEEP)} linear {s(SWEEP_START)} both}}
@keyframes on{{from{{opacity:0}}}}
@keyframes pop{{from{{opacity:0;transform:scale(0)}}}}
@keyframes draw{{from{{stroke-dashoffset:1}}}}
@keyframes sweep{{from{{transform:scaleX(1)}}to{{transform:scaleX(0)}}}}
@keyframes head{{0%{{opacity:1;transform:translateX(0)}}98%{{opacity:1}}100%{{opacity:0;transform:translateX({X1 - X0}px)}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.flow{{display:none}}}}
</style>""")
    out.append(
        f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="12" fill="{theme.surface}" '
        f'stroke="{theme.border}"/>'
    )
    out.append(
        f'<g class="mono" font-size="12" fill="{theme.ink2}">'
        f'<text x="{X0 - 50}" y="36">12 US industries · {n} months out of sample · rebalanced '
        f"monthly · net of {COST_BPS:.0f} bps</text>"
        f'<text x="{FX0 - 40}" y="36">last {WINDOW // 12} years, {study.window}</text></g>'
    )

    # Growth chart: grid and labels first, data under a sweeping curtain.
    grid, labels = [], []
    for v in (1, 10, 100, 1000):
        y = yw(v)
        grid.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}"/>')
        labels.append(f'<text x="{X0 - 8}" y="{y + 4:.1f}" text-anchor="end">${v:,}</text>')
    years = study.months.year
    for year in range(1960, 2021, 10):
        i = int(np.searchsorted(years, year))
        if i >= n:
            continue
        x = xm(i)
        grid.append(f'<line x1="{x:.1f}" y1="{Y1}" x2="{x:.1f}" y2="{Y1 + 5}"/>')
        labels.append(f'<text x="{x:.1f}" y="{Y1 + 22}" text-anchor="middle">{year}</text>')
    out.append(f'<g stroke="{theme.grid}" stroke-width="1">{"".join(grid)}</g>')

    order = sorted(LINES, key=lambda m: study.wealth[m][-1])
    for name in order:
        w = study.wealth[name]
        d = "M" + " L".join(f"{xm(i):.1f} {yw(v):.1f}" for i, v in enumerate(w))
        width = 1.6 if name == MARKET else 2
        dash = ' stroke-dasharray="4 3"' if name == MARKET else ""
        out.append(
            f'<path d="{d}" fill="none" stroke="{theme.colors[name]}" stroke-width="{width}" '
            f'stroke-linejoin="round"{dash}/>'
        )
    out.append(
        f'<rect class="curtain" x="{X0 - 2}" y="{Y0 - 10}" width="{X1 - X0 + 6}" '
        f'height="{Y1 - Y0 + 12}" fill="{theme.surface}"/>'
    )
    for month, label in EPISODES:
        i = int(study.months.searchsorted(pd.Period(month, "M")))
        x = xm(i)
        low = min(float(study.wealth[m][i]) for m in LINES)
        out.append(
            f'<text class="on" x="{x:.1f}" y="{yw(low) + 22:.1f}" font-size="11" fill="{theme.ink2}" '
            f'text-anchor="middle" style="animation-delay:{s(at(x))}">{label}</text>'
        )
    out.append(
        f'<line class="head" x1="{X0}" y1="{Y0 - 10}" x2="{X0}" y2="{Y1}" stroke="{theme.ink2}" '
        f'stroke-width="1" stroke-dasharray="2 3"/>'
    )
    out.append(f'<g font-size="11.5" fill="{theme.ink2}">{"".join(labels)}</g>')

    # End labels, spread apart and tied to their lines.
    ends = [yw(float(study.wealth[m][-1])) for m in LINES]
    placed = spread(ends, 19, Y0, Y1)
    for k, name in enumerate(LINES):
        c = theme.colors[name]
        t = DONE + 0.1 + 0.08 * k
        y0, y1 = ends[k], placed[k]
        out.append(
            f'<g class="on" style="animation-delay:{s(t)}">'
            f'<circle cx="{X1}" cy="{y0:.1f}" r="3" fill="{c}"/>'
            f'<path d="M{X1 + 4} {y0:.1f} C{X1 + 12} {y0:.1f} {X1 + 10} {y1:.1f} {X1 + 18} {y1:.1f}" '
            f'fill="none" stroke="{c}" stroke-width="1.2"/>'
            f'<text x="{X1 + 24}" y="{y1 + 4:.1f}" font-size="12.5" fill="{theme.ink}">'
            f"{SHORT[name]} "
            f'<tspan class="mono" font-size="11.5" fill="{theme.ink2}">'
            f"${study.wealth[name][-1]:,.0f}</tspan></text></g>"
        )
    out.append(
        f'<text x="{X0}" y="{Y0 - 22}" font-size="13" font-weight="600" fill="{theme.ink}">'
        f"Growth of $1</text>"
        f'<text x="{X0 + 96}" y="{Y0 - 22}" font-size="12" fill="{theme.ink2}">'
        f"log scale; each month the weights are re-estimated on the previous {WINDOW} only</text>"
    )

    # Frontier chart.
    fgrid, flabels = [], []
    for v in np.arange(0.10, vol_hi, 0.05):
        x = fx(v)
        fgrid.append(f'<line x1="{x:.1f}" y1="{FY0}" x2="{x:.1f}" y2="{FY1}"/>')
        flabels.append(f'<text x="{x:.1f}" y="{FY1 + 22}" text-anchor="middle">{v:.0%}</text>')
    for m in np.arange(0.0, mu_hi, 0.05):
        if m < mu_lo:
            continue
        y = fy(m)
        fgrid.append(f'<line x1="{FX0}" y1="{y:.1f}" x2="{FX1}" y2="{y:.1f}"/>')
        flabels.append(f'<text x="{FX0 - 8}" y="{y + 4:.1f}" text-anchor="end">{m:.0%}</text>')
    out.append(f'<g stroke="{theme.grid}" stroke-width="1">{"".join(fgrid)}</g>')
    out.append(
        f'<g font-size="11.5" fill="{theme.ink2}">{"".join(flabels)}'
        f'<text x="{FX1}" y="{FY1 - 8}" text-anchor="end">volatility →</text>'
        f'<text x="{FX0 + 6}" y="{FY0 + 14}">excess return ↑</text></g>'
    )
    out.append(
        f'<text x="{FX0 - 40}" y="{Y0 - 22}" font-size="13" font-weight="600" fill="{theme.ink}">'
        f"Efficient frontier</text>"
    )

    # Labels: the strategies' portfolios first, then the industries, kept clear of each other.
    ind_xy = [(fx(float(v)), fy(float(m))) for v, m in zip(study.vols, study.mus, strict=True)]
    pick_xy = {name: (fx(v), fy(m)) for name, (v, m) in study.picks.items()}
    curve = [
        (fx(float(v)), fy(float(m)))
        for v, m in zip(study.frontier_vol, study.frontier_mu, strict=True)
    ]
    dots = [(x, y, 5.0) for x, y in ind_xy] + [(x, y, 8.0) for x, y in pick_xy.values()]
    items = [(SHORT[name], *pick_xy[name], 7.0) for name in PICKS]
    items += [(code, *ind_xy[k], 6.3) for k, code in enumerate(INDUSTRIES)]
    placed = place_labels(items, dots, curve, (FX0 - 60, FY0 + 20, FX1 + 6, FY1 - 14))

    for k, code in enumerate(INDUSTRIES):
        x, y = ind_xy[k]
        lx, ly, anchor = placed[len(PICKS) + k]
        t = 0.8 + 0.07 * k
        out.append(
            f'<circle class="pop fx" cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{theme.surface}" '
            f'stroke="{theme.ink2}" stroke-width="1.3" style="animation-delay:{s(t)}"/>'
            f'<text class="on" x="{lx:.1f}" y="{ly:.1f}" font-size="11" fill="{theme.ink2}" '
            f'text-anchor="{anchor}" style="animation-delay:{s(t)}">{code}</text>'
        )
    frontier = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in curve)
    out.append(
        f'<path class="draw" d="{frontier}" pathLength="1" fill="none" stroke="{theme.ink}" '
        f'stroke-width="2.2" stroke-linecap="round" style="animation-delay:{s(2.0)}"/>'
    )
    out.append(
        f'<g class="flow"><circle r="4" fill="{theme.ink}" opacity="0">'
        f'<animateMotion path="{frontier}" dur="7s" begin="{s(4.6)}" repeatCount="indefinite" '
        f'keyPoints="0;1;0" keyTimes="0;.5;1" calcMode="spline" keySplines=".45 0 .55 1;.45 0 .55 1"/>'
        f'<animate attributeName="opacity" to=".55" dur=".4s" begin="{s(4.6)}" fill="freeze"/>'
        f"</circle></g>"
    )
    for k, name in enumerate(PICKS):
        x, y = pick_xy[name]
        lx, ly, anchor = placed[k]
        t = 3.7 + 0.2 * k
        out.append(
            f'<circle class="pop fx" cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{theme.colors[name]}" '
            f'stroke="{theme.surface}" stroke-width="2" style="animation-delay:{s(t)}"/>'
            f'<text class="on" x="{lx:.1f}" y="{ly:.1f}" font-size="12" font-weight="600" '
            f'fill="{theme.ink}" text-anchor="{anchor}" style="animation-delay:{s(t + 0.1)}">'
            f"{SHORT[name]}</text>"
        )

    out.append(
        f'<text x="{W - 28}" y="{H - 16}" font-size="11" fill="{theme.ink2}" text-anchor="end">'
        f"data: Kenneth French, 12 industry portfolios, monthly</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    study = run()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        svg = build(study, theme)
        (OUT / f"hero-{name}.svg").write_text(svg)
        print(f"docs/assets/hero-{name}.svg  {len(svg) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
