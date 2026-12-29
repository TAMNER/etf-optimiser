import pytest
import json
from pathlib import Path

np = pytest.importorskip("numpy")

from examples.synthetic_demo import render_svg, run_demo
from examples.build_static_demo import build_scenarios


def test_synthetic_demo_is_repeatable_and_uses_a_later_holdout():
    first = run_demo()
    second = run_demo()

    assert first["train_days"] == 378
    assert first["holdout_days"] == 126
    assert first["weights"] == second["weights"]
    assert first["holdout"] == second["holdout"]
    assert sum(first["weights"].values()) == pytest.approx(1.0)
    assert max(first["weights"].values()) <= 0.3000001
    assert first["holdout"]["max_sharpe"]["cumulative_return"] == pytest.approx(0.01336624, abs=1e-7)
    assert first["holdout"]["equal_weight"]["cumulative_return"] == pytest.approx(0.01178456, abs=1e-7)


def test_holdout_matches_a_daily_rebalanced_account():
    result = run_demo()
    for name, weights in [("max_sharpe", list(result["weights"].values())), ("equal_weight", [0.25] * 4)]:
        wealth = 1.0
        for day, log_returns in enumerate(result["holdout_log_returns"]):
            holdings = [wealth * weight for weight in weights]
            wealth = sum(size * np.exp(change) for size, change in zip(holdings, log_returns))
            assert result["curves"][name][day] == pytest.approx(wealth - 1)
        assert result["holdout"][name]["cumulative_return"] == pytest.approx(wealth - 1)


def test_demo_svg_contains_the_computed_holdout_results(tmp_path):
    summary = run_demo()
    path = tmp_path / "synthetic-demo.svg"

    render_svg(path, summary)
    svg = path.read_text()

    assert "Synthetic holdout" in svg
    assert "Max-Sharpe portfolio" in svg
    assert "Equal weights" in svg
    assert f"{summary['holdout']['max_sharpe']['cumulative_return']:.1%}" in svg
    assert f"{summary['holdout']['equal_weight']['cumulative_return']:.1%}" in svg


def test_max_weight_scenarios_change_the_fitted_portfolio():
    capped = run_demo(max_weight=0.25)
    wider = run_demo(max_weight=0.40)

    assert max(capped["weights"].values()) <= 0.2500001
    assert max(wider["weights"].values()) <= 0.4000001
    assert len(capped["curves"]["max_sharpe"]) == 126
    assert capped["weights"] != wider["weights"]


def test_static_demo_data_matches_the_python_engine():
    source = (Path(__file__).parents[1] / "demo" / "data.js").read_text()
    stored = json.loads(source.removeprefix("window.SYNTHETIC_DEMO = ").removesuffix(";\n"))
    generated = build_scenarios()

    assert [scenario["max_weight"] for scenario in stored] == [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    for checked_in, computed in zip(stored, generated):
        assert checked_in["train_days"] == computed["train_days"]
        assert checked_in["holdout_days"] == computed["holdout_days"]
        np.testing.assert_allclose(
            list(checked_in["weights"].values()), list(computed["weights"].values()), rtol=1e-7, atol=1e-9
        )
        np.testing.assert_allclose(
            list(checked_in["train"].values()), list(computed["train"].values()), rtol=1e-7, atol=1e-9
        )
        for strategy, computed_metrics in computed["holdout"].items():
            np.testing.assert_allclose(
                list(checked_in["holdout"][strategy].values()),
                list(computed_metrics.values()),
                rtol=1e-7,
                atol=1e-9,
            )
        for strategy in computed["curves"]:
            np.testing.assert_allclose(
                checked_in["curves"][strategy], computed["curves"][strategy], rtol=1e-7, atol=1e-9
            )


def test_checked_in_svg_reports_the_default_engine_output():
    summary = run_demo()
    svg = (Path(__file__).parents[1] / "docs" / "synthetic-holdout.svg").read_text()

    assert f"{summary['holdout']['max_sharpe']['cumulative_return']:+.1%}" in svg
    assert f"{summary['holdout']['equal_weight']['cumulative_return']:+.1%}" in svg
