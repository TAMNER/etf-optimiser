"""Small, testable core helpers for the ETF optimiser notebook.

The Colab notebook remains the user-facing entry point. These functions mirror the
math-heavy parts so they can be run repeatedly in local tests without Google Drive,
Yahoo Finance, or InvestEngine network calls.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


TRADING_DAYS = 252
RISK_FREE_RATE = 0.0


def prepare_log_returns(prices_long):
    """Convert long close prices into a clean log-return matrix.

    Duplicate date/ticker rows can occur when an ETF appears more than once in
    the input universe or Yahoo returns overlapping records. Average duplicate
    closes so the reshape step remains deterministic instead of raising.
    """
    prices_wide = prices_long.pivot_table(
        index="date",
        columns="ticker",
        values="close",
        aggfunc="mean",
    ).sort_index()
    prices_wide = prices_wide.dropna(axis=1, thresh=int(len(prices_wide) * 0.8))
    prices_wide = prices_wide.ffill().dropna()
    log_returns = np.log(prices_wide / prices_wide.shift(1)).dropna()
    if log_returns.empty:
        raise ValueError("No returns available after preparing prices.")
    return log_returns


def compute_risk_metrics(returns, names=None, window_name="test", trading_days=TRADING_DAYS, risk_free_rate=RISK_FREE_RATE):
    """Compute annual return, volatility, and Sharpe ratio for each ticker."""
    names = names or {}
    annual_return = returns.mean() * trading_days
    volatility = returns.std() * np.sqrt(trading_days)
    excess_return = annual_return - risk_free_rate
    sharpe_ratio = excess_return.div(volatility.where(volatility > 0))

    return pd.DataFrame({
        "window": window_name,
        "ticker": annual_return.index,
        "name": [names.get(ticker, ticker) for ticker in annual_return.index],
        "annual_return": annual_return.values,
        "volatility": volatility.values,
        "sharpe_ratio": sharpe_ratio.values,
    })


def pca_denoised_covariance(returns, n_components, names=None, trading_days=TRADING_DAYS):
    """Build a PCA-denoised annualised covariance matrix."""
    names = names or {}
    cov = returns.cov().values * trading_days
    tickers = list(returns.columns)
    n_assets = len(tickers)
    n_components = max(1, min(n_components, n_assets))

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    total_variance = float(eigenvalues.sum())
    if not np.isfinite(total_variance) or total_variance <= np.finfo(float).eps:
        raise ValueError("Returns have no measurable covariance.")

    denoised_eigenvalues = eigenvalues.copy()
    if n_components < n_assets:
        denoised_eigenvalues[n_components:] = eigenvalues[n_components:].mean()

    denoised_cov = eigenvectors @ np.diag(denoised_eigenvalues) @ eigenvectors.T
    denoised_cov = (denoised_cov + denoised_cov.T) / 2

    explained = pd.DataFrame({
        "component": np.arange(1, n_assets + 1),
        "explained_variance": eigenvalues,
        "explained_variance_ratio": eigenvalues / total_variance,
        "kept": np.arange(1, n_assets + 1) <= n_components,
    })

    loadings = pd.DataFrame(
        eigenvectors[:, :n_components],
        index=tickers,
        columns=[f"PC{i}" for i in range(1, n_components + 1)],
    ).reset_index().rename(columns={"index": "ticker"})
    loadings["name"] = [names.get(ticker, ticker) for ticker in loadings["ticker"]]

    return denoised_cov, explained, loadings


def portfolio_stats(weights, annual_returns, cov, risk_free_rate=RISK_FREE_RATE):
    """Return annual return, volatility, and Sharpe ratio for a weight vector.

    A zero-volatility portfolio has no defined Sharpe ratio. Return NaN for
    that statistic so callers can report or reject the degenerate case.
    """
    portfolio_return = float(weights @ annual_returns)
    variance = float(weights @ cov @ weights)
    if variance < -1e-12:
        raise ValueError("Portfolio variance cannot be negative.")
    portfolio_volatility = float(np.sqrt(max(variance, 0.0)))
    portfolio_sharpe = (
        (portfolio_return - risk_free_rate) / portfolio_volatility
        if portfolio_volatility > 0
        else float("nan")
    )
    return portfolio_return, portfolio_volatility, portfolio_sharpe


def select_optimisation_universe(
    returns,
    max_assets=150,
    metrics=None,
    low_vol_fraction=0.20,
    window_name="selection",
    trading_days=TRADING_DAYS,
    risk_free_rate=RISK_FREE_RATE,
    max_weight=None,
):
    """Filter stale histories, then reserve room for low-volatility assets."""
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
    if max_assets is not None and max_assets < 1:
        raise ValueError("max_assets must be positive.")
    if max_weight is not None and not 0 < max_weight <= 1:
        raise ValueError("max_weight must be greater than zero and at most one.")
    if not 0 <= low_vol_fraction <= 1:
        raise ValueError("low_vol_fraction must be between 0 and 1.")

    if metrics is None:
        metrics = compute_risk_metrics(
            returns,
            window_name=window_name,
            trading_days=trading_days,
            risk_free_rate=risk_free_rate,
        )
    metrics = metrics[metrics["ticker"].isin(returns.columns)]
    metrics = metrics.replace([np.inf, -np.inf], np.nan).dropna(subset=["sharpe_ratio", "volatility"])

    metrics = metrics[metrics["volatility"] > 0].drop_duplicates("ticker")
    eligible = returns.columns[returns.columns.isin(metrics["ticker"])]
    count = len(eligible) if max_assets is None else min(max_assets, len(eligible))
    if not count:
        raise ValueError("There are no eligible assets. Check for missing or flat price histories.")
    if max_weight is not None and count * max_weight < 1:
        raise ValueError(
            f"Only {count} eligible assets remain. A {max_weight:.1%} cap needs at least "
            f"{int(np.ceil(1 / max_weight))}. Check prices and the universe limit."
        )
    if count == len(eligible):
        return returns[eligible]

    low_vol_count = int(round(max_assets * low_vol_fraction))
    sharpe_count = max_assets - low_vol_count
    sharpe_tickers = metrics.nlargest(sharpe_count, "sharpe_ratio")["ticker"].tolist()
    remaining = metrics[~metrics["ticker"].isin(sharpe_tickers)]
    low_vol_tickers = remaining.nsmallest(low_vol_count, "volatility")["ticker"].tolist()
    return returns[sharpe_tickers + low_vol_tickers]


def _project_capped_weights(weights, max_weight):
    values = np.asarray(weights, dtype=float)
    if not np.isfinite(values).all():
        return None
    low = float(values.min() - max_weight)
    high = float(values.max())
    for _ in range(80):
        threshold = (low + high) / 2
        projected = np.clip(values - threshold, 0, max_weight)
        if projected.sum() > 1:
            low = threshold
        else:
            high = threshold
    projected = np.clip(values - high, 0, max_weight)
    return projected / projected.sum()


def _clean_feasible_weights(weights, max_weight, sum_tolerance=1e-4):
    values = np.asarray(weights, dtype=float)
    if not np.isfinite(values).all():
        return None
    if np.any(values < -sum_tolerance) or np.any(values > max_weight + sum_tolerance):
        return None
    if abs(float(values.sum()) - 1.0) > sum_tolerance:
        return None
    return _project_capped_weights(values, max_weight)


def optimise_best_sharpe(
    returns,
    cov,
    names=None,
    max_weight=0.30,
    target_return_steps=50,
    trading_days=TRADING_DAYS,
    risk_free_rate=RISK_FREE_RATE,
    maxiter=300,
    ftol=1e-9,
    n_random_starts=3,
    seed=0,
):
    """Find a best-Sharpe long-only portfolio with seeded multi-start SLSQP.

    ``target_return_steps`` is kept for backward compatibility with older
    notebook/test calls, but the optimiser no longer runs a slow efficient
    frontier grid.
    """
    _ = target_return_steps
    names = names or {}
    tickers = list(returns.columns)
    n_assets = len(tickers)
    if n_assets == 0:
        raise ValueError("At least one asset is required for optimisation.")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be greater than zero and at most one.")
    if n_assets * max_weight < 1:
        raise ValueError("max_weight is too low for the number of assets.")
    if n_random_starts < 0:
        raise ValueError("n_random_starts cannot be negative.")

    cov = np.asarray(cov, dtype=float)
    if cov.shape != (n_assets, n_assets):
        raise ValueError("Covariance shape must match the return columns.")
    if not np.isfinite(cov).all():
        raise ValueError("Covariance must contain only finite values.")
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Covariance must be symmetric.")
    cov = (cov + cov.T) / 2
    eigenvalues = np.linalg.eigvalsh(cov)
    if eigenvalues.min() < -1e-10:
        raise ValueError("Covariance must be positive semidefinite.")
    if eigenvalues.max() <= np.finfo(float).eps:
        raise ValueError("No finite Sharpe ratio is defined without positive portfolio variance.")

    annual_returns = (returns.mean() * trading_days).values
    bounds = [(0, max_weight)] * n_assets
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]

    def negative_sharpe(weights):
        _, volatility, sharpe = portfolio_stats(weights, annual_returns, cov, risk_free_rate)
        if not np.isfinite(sharpe) or volatility <= 0:
            return 1e6
        return -sharpe

    equal_weights = np.full(n_assets, 1 / n_assets)
    inverse_variance = 1 / np.clip(np.diag(cov), 1e-12, None)
    rng = np.random.default_rng(seed)
    starts = [equal_weights, _project_capped_weights(inverse_variance, max_weight)]
    starts.extend(
        _project_capped_weights(rng.dirichlet(np.ones(n_assets)), max_weight)
        for _ in range(n_random_starts)
    )

    best = None
    for initial_weights in (start for start in starts if start is not None):
        result = minimize(
            negative_sharpe,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": maxiter, "ftol": ftol, "disp": False},
        )
        candidate = _clean_feasible_weights(result.x, max_weight)
        if candidate is None:
            continue
        ret, vol, sharpe = portfolio_stats(candidate, annual_returns, cov, risk_free_rate)
        if vol <= 0 or not np.isfinite(sharpe):
            continue
        if best is None or sharpe > best["sharpe_ratio"]:
            best = {
                "weights": candidate,
                "annual_return": ret,
                "volatility": vol,
                "sharpe_ratio": sharpe,
                "converged": bool(result.success),
                "message": str(result.message),
            }

    if best is None:
        raise ValueError("No feasible portfolio found from any optimiser start.")
    if not best.pop("converged"):
        warnings.warn(
            "SLSQP did not report convergence "
            f"({best.pop('message')}); returning the best feasible weights found.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        best.pop("message")

    weights = pd.DataFrame({
        "ticker": tickers,
        "name": [names.get(ticker, ticker) for ticker in tickers],
        "weight": best["weights"],
    })
    return weights, best
