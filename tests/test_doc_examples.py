"""The code examples from the documentation, run as tests."""

import numpy as np
import pytest

from tensorquantlib import (
    HestonParams,
    asian_price_mc,
    barrier_price,
    bs_price_tensor,
    cap_price,
    cds_spread,
    garman_kohlhagen,
    heston_price,
    implied_vol,
    merton_jump_price,
    sabr_implied_vol,
    second_order_greeks,
    svi_implied_vol,
    vasicek_bond_price,
)


def test_heston_pricing_with_hestonparams():
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7)
    price = heston_price(S=100, K=100, T=1.0, r=0.05, params=params)
    assert 0 < price < 100


def test_implied_vol():
    iv = implied_vol(10.45, S=100, K=100, T=1.0, r=0.05)
    assert iv == pytest.approx(0.2, abs=1e-3)


def test_svi_with_log_moneyness():
    k = np.linspace(-0.3, 0.3, 7)
    ivs = svi_implied_vol(k, T=1.0, a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.1)
    assert ivs.shape == k.shape
    assert np.all(ivs > 0)


def test_second_order_greeks():
    greeks = second_order_greeks(price_fn=bs_price_tensor, S=100, K=100, T=1.0, r=0.05, sigma=0.2)
    assert greeks["gamma"] > 0
    assert np.isfinite(greeks["vanna"])


def test_cds_spread():
    spread = cds_spread(hazard_rate=0.02, T=5, recovery=0.4, r=0.03)
    assert 0 < spread < 0.02


def test_asian_option():
    asian = asian_price_mc(S=100, K=100, T=1.0, r=0.05, sigma=0.2, n_paths=50000, n_steps=252)
    assert 0 < asian < 100


def test_sabr_vol():
    vol = sabr_implied_vol(F=100, K=100, T=1.0, alpha=0.3, beta=0.5, rho=-0.2, nu=0.4)
    assert vol > 0


def test_vasicek_bond():
    bp = vasicek_bond_price(r0=0.05, kappa=0.3, theta=0.04, sigma=0.01, T=5)
    assert 0 < bp < 1


def test_fx_option():
    fx = garman_kohlhagen(S=1.10, K=1.12, T=0.5, r_d=0.02, r_f=0.01, sigma=0.08, option_type="call")
    assert 0 < fx < 1.10


def test_merton_jump_diffusion():
    mj = merton_jump_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, lam=0.5, mu_j=-0.1, sigma_j=0.15)
    assert 0 < mj < 100


def test_cap_price():
    forwards = np.array([0.03, 0.032, 0.035])
    expiries = np.array([0.5, 1.0, 1.5])
    dfs = np.array([0.985, 0.970, 0.955])
    c = cap_price(forwards, strike=0.03, expiries=expiries, sigma=0.20, dfs=dfs)
    assert c > 0


def test_barrier_option():
    bp2 = barrier_price(
        S=100, K=100, T=1.0, r=0.05, sigma=0.2, barrier=120, barrier_type="up-and-out"
    )
    assert 0 <= bp2 < 100
