"""Check an installed copy of tensorquantlib against known prices.

Usage: python .github/check_install.py [expected version]
"""

import subprocess
import sys
from importlib.metadata import version

import numpy as np

import tensorquantlib as tql


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got:.6f}, expected {want}")
    return ok


assert "site-packages" in tql.__file__, tql.__file__
assert tql.__version__ == version("tensorquantlib")
if len(sys.argv) > 1:
    assert tql.__version__ == sys.argv[1], tql.__version__
print(f"tensorquantlib {tql.__version__}, Python {sys.version.split()[0]}, {sys.platform}")

at_the_money = {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2}
S = tql.Tensor(np.array([100.0]), requires_grad=True)
price = tql.bs_price_tensor(S, K=100, T=1.0, r=0.05, sigma=0.2)
price.backward()

# Alan Lewis's reference case for Heston, and the lookback table in Haug's book
lewis = tql.HestonParams(kappa=4.0, theta=0.25, xi=1.0, rho=-0.5, v0=0.04)
heston = tql.heston_price(S=100, K=100, T=1.0, r=0.01, q=0.02, params=lewis)
lookback = tql.lookback_fixed_analytic(S=100, K=95, T=0.5, r=0.10, sigma=0.2)

# With all the weight on one asset the basket is a plain option, so Black-Scholes is the answer
basket = tql.TTSurrogate.from_basket_analytic(
    S0_ranges=[(80, 120)] * 2,
    K=100,
    T=0.25,
    r=0.05,
    sigma=[0.2, 0.3],
    weights=[1.0, 0.0],
    n_points=41,
    eps=1e-6,
).evaluate([100.0, 100.0])

results = [
    check("Black-Scholes call", price.item(), 10.450584, 1e-5),
    check("delta from autodiff", float(S.grad[0]), 0.636831, 1e-5),
    check("volga", tql.compute_greeks(tql.bs_price_tensor, **at_the_money)["volga"], 9.8501, 0.01),
    check("Heston call", heston, 16.070155, 1e-4),
    check("lookback call", lookback, 18.9263, 1e-3),
    check("basket at three months", float(basket), 4.614997, 1e-2),
]

command = [sys.executable, "-m", "tensorquantlib", "price"]
command += ["--S", "100", "--K", "100", "--T", "1", "--r", "0.05", "--sigma", "0.2"]
output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
results.append("10.45" in output)
print(f"{'ok  ' if results[-1] else 'FAIL'} command line")

sys.exit(0 if all(results) else 1)
