import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import etf_optimiser_core


NOTEBOOK = Path("etf_portfolio_optimiser_colab.ipynb")


def notebook_text():
    nb = json.loads(NOTEBOOK.read_text())
    return "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])


def test_notebook_is_valid_json_and_code_cells_parse():
    nb = json.loads(NOTEBOOK.read_text())
    assert nb["nbformat"] == 4

    for index, cell in enumerate(nb["cells"], 1):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("%"))
        ast.parse(source or "\n", filename=f"notebook_cell_{index}")


def test_notebook_contains_required_workflow_steps():
    text = notebook_text()

    for required in [
        "drive.mount('/content/drive')",
        "investengine_etfs.csv",
        "scrape_investengine_etfs",
        "SCRAPE_DETAIL_PAGES = False",
        "SCRAPE_REQUEST_TIMEOUT = 10",
        "YAHOO_SUFFIXES = ['.L', '', '.DE', '.MI', '.AS', '.PA', '.SW', '.IR', '.TO', '.AX']",
        "symbol_cache.json",
        "YFINANCE_REQUEST_TIMEOUT = 15",
        "timeout=YFINANCE_REQUEST_TIMEOUT",
        "period='5y'",
        "pca_denoised_covariance",
        "optimise_best_sharpe",
        "'full_5y': log_returns",
        "'last_252d': log_returns.tail(TRADING_DAYS)",
        "risk_metrics.csv",
        "pca_explained_variance.csv",
        "pca_loadings.csv",
        "optimal_portfolio.csv",
        "optimal_portfolio_stats.csv",
    ]:
        assert required in text


def test_notebook_math_matches_the_tested_core():
    nb = json.loads(NOTEBOOK.read_text())
    notebook_functions = {}
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("%"))
        tree = ast.parse(source or "\n")
        notebook_functions.update({
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        })

    for name in [
        "prepare_log_returns",
        "compute_risk_metrics",
        "pca_denoised_covariance",
        "portfolio_stats",
        "select_optimisation_universe",
        "_project_capped_weights",
        "_clean_feasible_weights",
        "optimise_best_sharpe",
    ]:
        core_tree = ast.parse(Path(etf_optimiser_core.__file__).read_text())
        core_function = next(
            node for node in core_tree.body if isinstance(node, ast.FunctionDef) and node.name == name
        )
        assert ast.dump(notebook_functions[name], include_attributes=False) == ast.dump(
            core_function, include_attributes=False
        ), name


def test_notebook_analysis_runs_on_synthetic_prices_without_network():
    nb = json.loads(NOTEBOOK.read_text())
    # Execute only the offline analysis stages. The headings can change wording.
    stages = ("## 9.", "## 10.", "## 11.")
    cells = {}
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        heading = "".join(cell["source"])
        for stage in stages:
            if heading.startswith(stage):
                code = nb["cells"][index + 1]
                assert code["cell_type"] == "code"
                cells[stage] = "".join(code["source"])

    dates = pd.bdate_range("2025-01-01", periods=320)
    price_rows = []
    tickers = [f"ETF{index}" for index in range(1, 6)]
    for index, ticker in enumerate(tickers):
        drift = 0.0001 + index * 0.00004
        returns = drift + np.sin(np.arange(len(dates)) / (7 + index)) * 0.001
        prices = 100 * np.exp(np.cumsum(returns))
        price_rows.extend(
            {"date": date.date(), "ticker": ticker, "name": ticker, "close": price}
            for date, price in zip(dates, prices)
        )
    etfs = pd.DataFrame({"ticker": tickers, "name": [f"ETF {i}" for i in range(1, 6)]})
    namespace = {
        "prices_long": pd.DataFrame(price_rows),
        "etfs": etfs,
        "np": np,
        "pd": pd,
        "minimize": etf_optimiser_core.minimize,
        "warnings": __import__("warnings"),
        "TRADING_DAYS": 252,
        "RISK_FREE_RATE": 0.0,
        "PCA_COMPONENTS": 3,
        "MAX_WEIGHT": 0.25,
        "MAX_OPTIMISATION_ETFS": 4,
        "SLSQP_MAXITER": 300,
        "SLSQP_FTOL": 1e-9,
        "display": lambda _value: None,
    }

    for stage in stages:
        exec(cells[stage], namespace)

    assert namespace["optimal_portfolio"].groupby("window")["weight"].sum().tolist() == pytest.approx([1.0, 1.0])
    assert namespace["optimal_portfolio"]["weight"].max() <= 0.2500001
    assert set(namespace["optimal_portfolio"]["window"]) == {"full_5y", "last_252d"}
    assert namespace["optimal_portfolio_stats"]["optimisation_etfs"].eq(4).all()
