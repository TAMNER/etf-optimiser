import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

from etf_optimiser_core import (
    compute_risk_metrics,
    optimise_best_sharpe,
    pca_denoised_covariance,
    prepare_log_returns,
    portfolio_stats,
    select_optimisation_universe,
)


def synthetic_prices_long(days=320, tickers=5):
    dates = pd.bdate_range("2020-01-01", periods=days)
    rows = []
    for idx in range(tickers):
        ticker = f"ETF{idx + 1}"
        drift = 0.00015 + idx * 0.00003
        wiggle = np.sin(np.arange(days) / (8 + idx)) * 0.001
        daily_returns = drift + wiggle
        prices = 100 * np.exp(np.cumsum(daily_returns))
        rows.extend(
            {"date": date.date(), "ticker": ticker, "name": f"ETF {idx + 1}", "close": price}
            for date, price in zip(dates, prices)
        )
    return pd.DataFrame(rows)


def test_prepare_log_returns_from_long_prices():
    prices = synthetic_prices_long()
    returns = prepare_log_returns(prices)

    assert returns.shape == (319, 5)
    assert list(returns.columns) == ["ETF1", "ETF2", "ETF3", "ETF4", "ETF5"]
    assert np.isfinite(returns.to_numpy()).all()


def test_prepare_log_returns_aggregates_duplicate_date_ticker_prices():
    prices = synthetic_prices_long(days=20, tickers=2)
    duplicate = prices.iloc[[0]].copy()
    duplicate["close"] = duplicate["close"] * 1.02
    prices = pd.concat([prices, duplicate], ignore_index=True)

    returns = prepare_log_returns(prices)

    assert returns.shape == (19, 2)
    assert np.isfinite(returns.to_numpy()).all()


def test_risk_metrics_have_expected_columns_and_values():
    returns = prepare_log_returns(synthetic_prices_long())
    metrics = compute_risk_metrics(returns, names={"ETF1": "ETF 1"}, window_name="full_5y")

    assert list(metrics.columns) == [
        "window",
        "ticker",
        "name",
        "annual_return",
        "volatility",
        "sharpe_ratio",
    ]
    assert len(metrics) == 5
    assert metrics["window"].eq("full_5y").all()
    assert np.isfinite(metrics[["annual_return", "volatility", "sharpe_ratio"]].to_numpy()).all()


def test_pca_denoised_covariance_is_symmetric_and_reports_outputs():
    returns = prepare_log_returns(synthetic_prices_long())
    cov, explained, loadings = pca_denoised_covariance(returns, n_components=3)

    assert cov.shape == (5, 5)
    assert np.allclose(cov, cov.T)
    assert len(explained) == 5
    assert explained["kept"].sum() == 3
    assert np.isclose(explained["explained_variance_ratio"].sum(), 1.0)
    assert list(loadings.columns) == ["ticker", "PC1", "PC2", "PC3", "name"]


def test_optimiser_respects_long_only_sum_and_max_weight_constraints():
    returns = prepare_log_returns(synthetic_prices_long())
    cov, _, _ = pca_denoised_covariance(returns, n_components=3)
    weights, stats = optimise_best_sharpe(returns, cov, max_weight=0.30, target_return_steps=20)

    assert np.isclose(weights["weight"].sum(), 1.0)
    assert (weights["weight"] >= -1e-8).all()
    assert (weights["weight"] <= 0.3000001).all()
    assert set(stats) == {"weights", "annual_return", "volatility", "sharpe_ratio"}
    assert np.isfinite([stats["annual_return"], stats["volatility"], stats["sharpe_ratio"]]).all()


def test_zero_variance_portfolio_has_undefined_sharpe_without_warning():
    with np.errstate(divide="raise", invalid="raise"):
        annual_return, volatility, sharpe = portfolio_stats(
            np.array([0.5, 0.5]),
            np.array([0.04, 0.02]),
            np.zeros((2, 2)),
        )

    assert annual_return == pytest.approx(0.03)
    assert volatility == 0.0
    assert np.isnan(sharpe)


def test_optimizer_rejects_zero_covariance_as_undefined_sharpe_problem():
    returns = pd.DataFrame({"ETF1": [0.01, 0.02, -0.01], "ETF2": [0.00, 0.01, 0.02]})

    with pytest.raises(ValueError, match="positive portfolio variance"):
        optimise_best_sharpe(returns, np.zeros((2, 2)), max_weight=0.5)


def test_constant_returns_have_undefined_asset_sharpe():
    returns = pd.DataFrame({"ETF1": [0.0, 0.0, 0.0], "ETF2": [0.01, 0.0, -0.01]})

    metrics = compute_risk_metrics(returns)

    assert np.isnan(metrics.loc[metrics["ticker"] == "ETF1", "sharpe_ratio"].iloc[0])
    assert np.isfinite(metrics.loc[metrics["ticker"] == "ETF2", "sharpe_ratio"].iloc[0])


def test_pca_rejects_returns_with_no_measurable_covariance():
    returns = pd.DataFrame({"ETF1": [0.0, 0.0, 0.0], "ETF2": [0.0, 0.0, 0.0]})

    with pytest.raises(ValueError, match="no measurable covariance"):
        pca_denoised_covariance(returns, n_components=1)


def test_universe_selection_keeps_top_sharpe_and_low_volatility_assets():
    returns = pd.DataFrame({ticker: [0.001 * idx, -0.0005 * idx] for idx, ticker in enumerate("ABCDEF", 1)})
    metrics = pd.DataFrame({
        "ticker": list("ABCDEF"),
        "sharpe_ratio": [6, 5, 4, 3, 2, 1],
        "volatility": [0.20, 0.18, 0.16, 0.14, 0.01, 0.12],
    })

    selected = select_optimisation_universe(returns, max_assets=4, metrics=metrics, low_vol_fraction=0.25)

    assert list(selected.columns) == ["A", "B", "C", "E"]


def test_optimizer_keeps_a_feasible_solution_when_iteration_limit_is_reached():
    returns = prepare_log_returns(synthetic_prices_long())
    cov, _, _ = pca_denoised_covariance(returns, n_components=3)

    with pytest.warns(RuntimeWarning, match="did not report convergence"):
        weights, stats = optimise_best_sharpe(returns, cov, max_weight=0.30, maxiter=1)

    assert np.isclose(weights["weight"].sum(), 1.0)
    assert (weights["weight"] >= -1e-8).all()
    assert (weights["weight"] <= 0.3000001).all()
    assert np.isfinite(stats["sharpe_ratio"])

def test_flat_universe_explains_why_it_cannot_be_optimised():
    flat = pd.DataFrame(np.zeros((320, 151)))
    with pytest.raises(ValueError, match="no eligible assets"):
        select_optimisation_universe(flat)


def test_selection_checks_the_holding_cap_after_discarding_flat_prices():
    returns = pd.DataFrame({
        "A": [0.03, -0.02], "B": [0.01, 0.02], "C": [0.04, -0.03],
        "Stale": [0.0, 0.0], "Missing": [0.04, np.nan],
    })
    with pytest.raises(ValueError, match="3 eligible assets.*at least 4"):
        select_optimisation_universe(returns, max_weight=0.30)
    selected = select_optimisation_universe(returns, max_weight=0.40)
    assert selected.columns.tolist() == ["A", "B", "C"]
