# ETF portfolio optimiser

How much difference does a maximum holding make? With four funds and a
25% limit, the only possible portfolio is equal weights. Raise the limit
and the optimiser has a choice. The [browser example](demo/index.html)
lets you see how those choices worked out on a later period.

![Cumulative returns over 126 synthetic days for the fitted portfolio and equal weights](docs/synthetic-holdout.svg)

## Try the example

[Download the project](https://github.com/TAMNER/etf-optimiser/archive/refs/heads/main.zip),
unzip it and open `demo/index.html`. Move the slider between 25% and 50%.
The Python engine calculated the six examples in advance, so the page works
offline.

I used **invented returns** for 378 training days and 126 later days.
The optimiser saw only the training period when it chose the weights.
With the cap set to 30%, the fitted portfolio held 30% each in equity,
bonds and cash, with 10% in gold.

| Portfolio | Return over the next 126 days | Annualised volatility |
| --- | ---: | ---: |
| Fitted, 30% cap | 1.34% | 7.50% |
| Equal weights | 1.18% | 7.44% |

Each portfolio resets to its target weights daily, with no trading costs.
The chart compounds weighted daily simple returns. The annualised log
return in the browser is the daily mean log return multiplied by 252.
This example checks the calculations. It tells us nothing about which
portfolio will do better in real markets.

## Use the notebook

[Open in Google Colab](https://colab.research.google.com/github/TAMNER/etf-optimiser/blob/main/etf_portfolio_optimiser_colab.ipynb)
and run the cells in order. Colab asks for Google Drive access and writes
the downloaded prices and outputs to `MyDrive/etf-optimiser`.

The notebook reads the InvestEngine ETF list and looks up Yahoo Finance
tickers, trying London listings first. It asks for dividend-adjusted prices
over five years. It reports on the available history and the latest 252
trading days separately.

For a large universe the optimiser ranks funds by estimated Sharpe ratio
and reserves 20% of its 150 places for low-volatility candidates. It
estimates covariance using principal components, then runs SLSQP from
several starting points with long-only weights and a 30% holding cap.
Flat or incomplete return series are excluded from selection. If the cap
leaves no feasible portfolio, the notebook explains why.

## What the results leave out

The live notebook screens and fits on the same data. That tends to flatter
the reported Sharpe ratio. It uses today's fund list and omits closed funds.
Ticker matching can pick a different share class. Returns are in each
listing's quote currency, without conversion to pounds or an allowance for
exchange-rate moves. The risk-free rate is set to zero.

## Reproduce the checks

Use a Python virtual environment and run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m examples.synthetic_demo
python -m examples.build_static_demo
```

The [tests](tests) compare the notebook calculations with the
[Python module](etf_optimiser_core.py), exercise the analysis cells on
synthetic prices and check the value of the example account on every
holdout day. They make no calls to InvestEngine or Yahoo Finance.

This is a research exercise. I used AI coding assistants to help implement
and test it. The code uses the [MIT licence](LICENSE). The
[fonts](demo/fonts/OFL.txt) use the SIL Open Font License.
