# TensorQuantLib

[![PyPI](https://img.shields.io/pypi/v/tensorquantlib.svg)](https://pypi.org/project/tensorquantlib/)
[![CI](https://github.com/raswanthmalai19/TensorQuantLib/actions/workflows/ci.yml/badge.svg)](https://github.com/raswanthmalai19/TensorQuantLib/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An options pricing library in Python. The automatic differentiation engine and the tensor train compression are written from scratch, and the only dependencies are NumPy and SciPy.

It is a student project and still alpha. Read [LIMITATIONS.md](https://github.com/raswanthmalai19/TensorQuantLib/blob/main/LIMITATIONS.md) before you rely on a number from it.

[Docs](https://raswanthmalai19.github.io/TensorQuantLib/) · [Quickstart](https://raswanthmalai19.github.io/TensorQuantLib/quickstart.html) · [API](https://raswanthmalai19.github.io/TensorQuantLib/api.html) · [Theory](https://raswanthmalai19.github.io/TensorQuantLib/theory.html) · [Changelog](https://github.com/raswanthmalai19/TensorQuantLib/blob/main/CHANGELOG.md)

## Install

```bash
pip install tensorquantlib
```

It runs on Linux, macOS and Windows, with Python 3.10 or newer. Plots also need `matplotlib` and Yahoo Finance data needs `yfinance`:

```bash
pip install "tensorquantlib[viz,data]"
```

If you have 0.3.0, please upgrade with `pip install --upgrade tensorquantlib`. Several of its formulas were wrong, Heston among them, and 0.3.1 corrects them. The [changelog](https://github.com/raswanthmalai19/TensorQuantLib/blob/main/CHANGELOG.md) lists each one.

## A first price

Price a call and get its delta from the same graph:

```python
import numpy as np
from tensorquantlib import Tensor, bs_price_tensor

S = Tensor(np.array([100.0]), requires_grad=True)
price = bs_price_tensor(S, K=100, T=1.0, r=0.05, sigma=0.2)
price.backward()

print(f"Price: {price.item():.4f}")   # 10.4506
print(f"Delta: {S.grad[0]:.4f}")      # 0.6368
```

Heston, with the formula and a simulation to check it against:

```python
from tensorquantlib import HestonParams, heston_price, heston_price_mc

params = HestonParams(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)
price = heston_price(S=100, K=100, T=1.0, r=0.05, params=params)
mc_price, mc_error = heston_price_mc(
    S=100, K=100, T=1.0, r=0.05, params=params,
    n_paths=100_000, scheme="qe", return_stderr=True,
)

print(f"Formula:    {price:.4f}")                      # 10.3942
print(f"Simulation: {mc_price:.2f} ± {mc_error:.2f}")  # about 10.39 ± 0.04
```

An American put by Longstaff-Schwartz:

```python
from tensorquantlib import american_option_lsm

price, error = american_option_lsm(
    S=100, K=100, T=1.0, r=0.05, sigma=0.2,
    option_type="put", n_paths=100_000, n_steps=100, return_stderr=True,
)
```

A basket option, compressed once and then priced from the compressed table:

```python
from tensorquantlib import TTSurrogate

surrogate = TTSurrogate.from_basket_analytic(
    S0_ranges=[(80, 120)] * 3,
    K=100, T=1.0, r=0.05,
    sigma=[0.20, 0.25, 0.30],
    weights=[1/3, 1/3, 1/3],
    n_points=30, eps=1e-4,
)
price = surrogate.evaluate([100.0, 105.0, 95.0])
greeks = surrogate.greeks([100.0, 105.0, 95.0])
```

There are more in the [quickstart](https://raswanthmalai19.github.io/TensorQuantLib/quickstart.html), in [examples/](https://github.com/raswanthmalai19/TensorQuantLib/tree/main/examples) and in the [tutorial notebook](https://github.com/raswanthmalai19/TensorQuantLib/blob/main/notebooks/tutorial.ipynb). `python -m tensorquantlib --help` lists the prices you can get from the terminal.

## What the tensor train gives you

It stores a big price table in very little memory, as long as the prices are smooth. A basket table with 15 points per asset:

| Assets | Full table | Compressed | Smaller by |
|---|---|---|---|
| 2 | 1.8 KB | 0.7 KB | 2x |
| 3 | 26 KB | 1.8 KB | 15x |
| 4 | 0.39 MB | 2.8 KB | 141x |
| 5 | 5.79 MB | 3.9 KB | 1534x |

Those tables come from a formula, which is the easy case. When every price in the table is simulated, the noise doesn't compress, and at a tight tolerance the result is larger than the original. It also isn't a way to go faster: if the full table fits in memory, reading it with NumPy is 10 to 20 times quicker.

Above 5 assets the full table soon gets too big to build. `TTSurrogate.from_function` only asks for the prices it needs. For 10 assets it used 1,309 prices out of 577 billion and was off by 0.1% on average, again with a smooth formula.

The easy case, the hard case and the timings are all in [benchmarks/RESULTS.md](https://github.com/raswanthmalai19/TensorQuantLib/blob/main/benchmarks/RESULTS.md).

## What's inside

- **Vanilla options:** Black-Scholes prices and Greeks, implied volatility, volatility surfaces
- **Stochastic and local volatility:** Heston (formula, simulation, calibration), SABR, SVI, Dupire
- **Jumps:** Merton and Kou
- **Early exercise:** Longstaff-Schwartz
- **Exotics:** Asian, digital, barrier, lookback, cliquet and rainbow options
- **Rates, FX and credit:** Vasicek, CIR, Nelson-Siegel, Black-76 caps and swaptions, Garman-Kohlhagen, Merton default model, CDS
- **Simulation:** antithetic paths, control variates, Sobol, importance and stratified sampling
- **Risk and backtesting:** VaR, CVaR, scenarios, hedging strategies with costs
- **Tensor trains:** TT-SVD, TT-cross, rounding and arithmetic, in `tensorquantlib.tt`
- **Autodiff:** the `Tensor` class, in `tensorquantlib.core`

## Working on it

```bash
git clone https://github.com/raswanthmalai19/TensorQuantLib.git
cd TensorQuantLib
pip install -e ".[dev]"
python -m pytest tests/
```

The tests run on Python 3.10 to 3.14, on Linux, macOS and Windows. They check the pricers against published values, closed forms and separate simulations, and they run every example on this page. The [open issues](https://github.com/raswanthmalai19/TensorQuantLib/issues) are a good place to start.

## Papers behind the models

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities*. J. Pol. Econ.
- Merton, R.C. (1974). *On the Pricing of Corporate Debt*. J. Finance.
- Black, F. (1976). *The Pricing of Commodity Contracts*. J. Fin. Econ.
- Goldman, M.B., Sosin, H.B. & Gatto, M.A. (1979). *Path Dependent Options: "Buy at the Low, Sell at the High"*. J. Finance.
- Vasicek, O.A. (1977). *An Equilibrium Characterization of the Term Structure*. J. Fin. Econ.
- Garman, M.B. & Kohlhagen, S.W. (1983). *Foreign Currency Option Values*. J. Int. Money & Finance.
- Cox, J.C., Ingersoll, J.E. & Ross, S.A. (1985). *A Theory of the Term Structure of Interest Rates*. Econometrica.
- Heston, S.L. (1993). *A Closed-Form Solution for Options with Stochastic Volatility*. RFS 6(2).
- Longstaff, F.A. & Schwartz, E.S. (2001). *Valuing American Options by Simulation*. RFS.
- Hagan, P.S. et al. (2002). *Managing Smile Risk*. Wilmott Magazine.
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
- Gatheral, J. (2004). *A Parsimonious Arbitrage-Free Implied Volatility Parameterization*.
- Andersen, L.B.G. (2008). *Efficient Simulation of the Heston Stochastic Volatility Model*. J. Comp. Fin.
- Oseledets, I.V. (2011). *Tensor-Train Decomposition*. SIAM J. Sci. Comput. 33(5).

## License

MIT, see [LICENSE](https://github.com/raswanthmalai19/TensorQuantLib/blob/main/LICENSE).
