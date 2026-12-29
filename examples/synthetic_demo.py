"""Run a deterministic, synthetic train/holdout comparison and render its chart."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from etf_optimiser_core import optimise_best_sharpe, pca_denoised_covariance


TRAIN_DAYS = 378
HOLDOUT_DAYS = 126
TICKERS = ("Equity", "Bonds", "Gold", "Cash")
CORRELATION = np.array(
    [
        [1.0, 0.20, 0.10, 0.05],
        [0.20, 1.0, 0.25, 0.05],
        [0.10, 0.25, 1.0, 0.00],
        [0.05, 0.05, 0.00, 1.0],
    ]
)
DAILY_VOLATILITY = np.array([0.012, 0.004, 0.008, 0.0003])
COVARIANCE = np.diag(DAILY_VOLATILITY) @ CORRELATION @ np.diag(DAILY_VOLATILITY)
TRAIN_MEAN = np.array([0.00055, 0.00018, 0.00025, 0.00008])
HOLDOUT_MEAN = np.array([0.00020, 0.00016, 0.00028, 0.00008])


def _sample_log_returns(seed: int, mean: np.ndarray, days: int) -> np.ndarray:
    return np.random.default_rng(seed).multivariate_normal(mean, COVARIANCE, size=days)


def _performance(portfolio_log_returns: np.ndarray) -> dict[str, float]:
    annual_return = float(portfolio_log_returns.mean() * 252)
    volatility = float(portfolio_log_returns.std(ddof=1) * np.sqrt(252))
    sharpe = annual_return / volatility if volatility > 0 else float("nan")
    cumulative_return = float(np.expm1(portfolio_log_returns.sum()))
    return {
        "annual_return": annual_return,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "cumulative_return": cumulative_return,
    }


def run_demo(max_weight: float = 0.30) -> dict:
    """Fit on 378 synthetic days and compare with equal weights on 126 later days."""
    train = _sample_log_returns(2026, TRAIN_MEAN, TRAIN_DAYS)
    holdout = _sample_log_returns(2027, HOLDOUT_MEAN, HOLDOUT_DAYS)
    train_frame = pd.DataFrame(train, columns=TICKERS)
    covariance, _, _ = pca_denoised_covariance(train_frame, n_components=3)
    weights_frame, train_stats = optimise_best_sharpe(train_frame, covariance, max_weight=max_weight)
    weights = weights_frame.set_index("ticker")["weight"].reindex(TICKERS).to_numpy()
    equal_weights = np.full(len(TICKERS), 1 / len(TICKERS))
    # Rebalance at the start of each day. Combine simple asset returns before
    # converting back to log units for compounding and annualisation.
    simple = np.expm1(holdout)
    optimized_daily = np.log1p(simple @ weights)
    equal_daily = np.log1p(simple @ equal_weights)
    optimized_curve = np.expm1(np.cumsum(optimized_daily))
    equal_curve = np.expm1(np.cumsum(equal_daily))

    return {
        "train_days": TRAIN_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "max_weight": max_weight,
        "weights": dict(zip(TICKERS, map(float, weights))),
        "train": {
            "annual_return": float(train_stats["annual_return"]),
            "volatility": float(train_stats["volatility"]),
            "sharpe_ratio": float(train_stats["sharpe_ratio"]),
        },
        "holdout": {
            "max_sharpe": _performance(optimized_daily),
            "equal_weight": _performance(equal_daily),
        },
        "curves": {
            "max_sharpe": optimized_curve.tolist(),
            "equal_weight": equal_curve.tolist(),
        },
        "holdout_log_returns": holdout,
    }


def _polyline_points(values: np.ndarray, x0: float, y0: float, width: float, height: float, low: float, high: float) -> str:
    points = []
    for index, value in enumerate(values):
        x = x0 + width * index / max(len(values) - 1, 1)
        y = y0 + height * (high - value) / (high - low)
        points.append(f"{x:.1f},{y:.1f}")
    return " ".join(points)


def render_svg(path: str | Path, summary: dict | None = None) -> Path:
    """Write a compact, dependency-free SVG from the synthetic holdout results."""
    summary = summary or run_demo()
    optimized_curve = summary["curves"]["max_sharpe"]
    equal_curve = summary["curves"]["equal_weight"]
    curve_values = np.concatenate((summary["curves"]["max_sharpe"], summary["curves"]["equal_weight"]))
    low = min(float(curve_values.min()), 0.0)
    high = max(float(curve_values.max()), 0.0)
    padding = max((high - low) * 0.12, 0.015)
    low -= padding
    high += padding

    x0, y0, width, height = 68, 88, 610, 210
    zero_y = y0 + height * high / (high - low)
    optimized_result = summary["holdout"]["max_sharpe"]["cumulative_return"]
    equal_result = summary["holdout"]["equal_weight"]["cumulative_return"]
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="720" height="392" viewBox="0 0 720 392" role="img" aria-labelledby="title desc">
<title id="title">Synthetic holdout returns</title>
<desc id="desc">Two portfolios fitted and compared on deterministic synthetic daily returns over {summary['holdout_days']} holdout days. The max-Sharpe portfolio returned {optimized_result:.1%}; equal weights returned {equal_result:.1%}.</desc>
<rect width="720" height="392" fill="#FBF1E7"/>
<g fill="#181724" font-family="Arial Narrow, Trebuchet MS, Arial, sans-serif">
  <text x="32" y="44" font-size="28" font-weight="700">Synthetic holdout</text>
  <text x="32" y="68" font-size="14">{summary['holdout_days']} later days • fitted on {summary['train_days']} earlier days</text>
  <text x="32" y="340" font-size="14">Cumulative return</text>
  <text x="32" y="366" font-size="14">Synthetic log returns, fixed seeds • no market data</text>
  <text x="{x0}" y="324" font-size="14">Day 1</text>
  <text x="{x0 + width - 38}" y="324" font-size="14">Day {summary['holdout_days']}</text>
</g>
<line x1="{x0}" y1="{y0 + height}" x2="{x0 + width}" y2="{y0 + height}" stroke="#181724" stroke-width="3"/>
<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + height}" stroke="#181724" stroke-width="3"/>
<line x1="{x0}" y1="{zero_y:.1f}" x2="{x0 + width}" y2="{zero_y:.1f}" stroke="#181724" stroke-width="2"/>
<text x="{x0 - 30}" y="{zero_y + 5:.1f}" fill="#181724" font-family="Arial Narrow, Trebuchet MS, Arial, sans-serif" font-size="14">0%</text>
<polyline fill="none" stroke="#F2A60C" stroke-width="3" points="{_polyline_points(optimized_curve, x0, y0, width, height, low, high)}"/>
<polyline fill="none" stroke="#9DC9D7" stroke-width="3" points="{_polyline_points(equal_curve, x0, y0, width, height, low, high)}"/>
<g fill="#181724" font-family="Arial Narrow, Trebuchet MS, Arial, sans-serif" font-size="15">
  <rect x="438" y="26" width="12" height="12" fill="#F2A60C"/><text x="458" y="38">Max-Sharpe portfolio {optimized_result:+.1%}</text>
  <rect x="438" y="49" width="12" height="12" fill="#9DC9D7"/><text x="458" y="61">Equal weights {equal_result:+.1%}</text>
</g>
</svg>
'''
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, default=Path("docs/synthetic-holdout.svg"))
    args = parser.parse_args()
    summary = run_demo()
    render_svg(args.svg, summary)
    print(f"Training: {summary['train_days']} synthetic days; holdout: {summary['holdout_days']} later days")
    for label, metrics in summary["holdout"].items():
        print(
            f"{label:>12}: cumulative {metrics['cumulative_return']:+.1%}, "
            f"annualised log return {metrics['annual_return']:+.1%}, "
            f"volatility {metrics['volatility']:.1%}, Sharpe {metrics['sharpe_ratio']:.2f}"
        )
    print(f"Wrote {args.svg}")


if __name__ == "__main__":
    main()
