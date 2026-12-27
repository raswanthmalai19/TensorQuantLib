"""Prices and Greeks checked against numbers that don't come from this library.

Three kinds of reference are used: values printed in papers and books, formulas and
trees written out again here, and simulations that share no code with the pricer.
"""

import math

import numpy as np
import pytest

from tensorquantlib import (
    HestonParams,
    TTSurrogate,
    american_option_lsm,
    asian_geometric_price,
    asian_price_cv,
    asian_price_mc,
    barrier_price,
    bs_price_antithetic,
    bs_price_importance,
    bs_price_qmc,
    bs_price_stratified,
    bs_price_tensor,
    cds_spread,
    compute_greeks,
    digital_greeks,
    digital_price,
    heston_price,
    heston_price_mc,
    lookback_fixed_analytic,
    lookback_floating_analytic,
    quanto_option,
    second_order_greeks,
    simulate_basket,
    vasicek_bond_price,
    vasicek_option_price,
)
from tensorquantlib.backtest.engine import BacktestEngine
from tensorquantlib.backtest.strategy import GammaScalpingStrategy
from tensorquantlib.finance.basket import build_pricing_grid_analytic
from tensorquantlib.finance.risk import PortfolioRisk

# Alan Lewis's reference prices: S=100, T=1, r=1%, q=2%
LEWIS = [
    (80, 7.958878113256768, 26.774758743998854),
    (90, 12.017966707346305, 20.933349000596710),
    (100, 17.055270961270109, 16.070154917028834),
    (110, 23.017825898442801, 12.132211516709845),
    (120, 29.811026202682472, 9.024913483457836),
]

# Haug, The Complete Guide to Option Pricing Formulas: S=100, r=10%, no dividends,
# and volatilities of 10%, 20% and 30%
HAUG = [
    ("call", 95, 0.5, (13.2687, 18.9263, 24.9857)),
    ("call", 100, 0.5, (8.5126, 14.1702, 20.2296)),
    ("call", 105, 0.5, (4.3908, 9.8905, 15.8512)),
    ("call", 95, 1.0, (18.3241, 26.0731, 34.7116)),
    ("call", 100, 1.0, (13.8000, 21.5489, 30.1874)),
    ("call", 105, 1.0, (9.5445, 17.2965, 25.9002)),
    ("put", 95, 0.5, (0.6899, 4.4448, 8.9213)),
    ("put", 100, 0.5, (3.3917, 8.3177, 13.1579)),
    ("put", 105, 0.5, (8.1478, 13.0739, 17.9140)),
    ("put", 95, 1.0, (1.0534, 6.2813, 12.2376)),
    ("put", 100, 1.0, (3.8079, 10.1294, 16.3889)),
    ("put", 105, 1.0, (8.3321, 14.6536, 20.9130)),
]


def cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_scholes(S, K, T, r, sigma, q=0.0, sign=1):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return sign * (S * math.exp(-q * T) * cdf(sign * d1) - K * math.exp(-r * T) * cdf(sign * d2))


def simulate_extremes(S, T, r, q, sigma, n=400_000, seed=0):
    """Final, highest and lowest price of a path that is watched all the time.

    The extremes are drawn from their exact distribution given the final price, so there
    is no error from time steps.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n // 2)
    x = (r - q - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * np.concatenate([z, -z])
    spread = -2.0 * sigma**2 * T
    high = 0.5 * (x + np.sqrt(x**2 + spread * np.log(rng.random(n))))
    low = 0.5 * (x - np.sqrt(x**2 + spread * np.log(rng.random(n))))
    return S * np.exp(x), S * np.exp(high), S * np.exp(low)


def discounted_mean(payoff, r, T):
    df = math.exp(-r * T)
    return df * payoff.mean(), df * payoff.std() / math.sqrt(len(payoff))


class TestSecondOrderGreeks:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize("q", [0.0, 0.03])
    @pytest.mark.parametrize("S,T,sigma", [(100, 1.0, 0.2), (80, 0.5, 0.3), (125, 3.0, 0.15)])
    def test_match_the_closed_forms(self, S, T, sigma, q, option_type):
        K, r = 100.0, 0.05
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        gamma = math.exp(-q * T) * pdf(d1) / (S * sigma * math.sqrt(T))
        vega = S * math.exp(-q * T) * pdf(d1) * math.sqrt(T)
        vanna = -math.exp(-q * T) * pdf(d1) * d2 / sigma
        volga = vega * d1 * d2 / sigma

        for greeks in (
            second_order_greeks(bs_price_tensor, S, K, T, r, sigma, q, option_type),
            compute_greeks(bs_price_tensor, S, K, T, r, sigma, q, option_type),
        ):
            assert greeks["gamma"] == pytest.approx(gamma, rel=1e-4)
            assert greeks["vanna"] == pytest.approx(vanna, rel=1e-4, abs=1e-5)
            assert greeks["volga"] == pytest.approx(volga, rel=1e-4, abs=1e-4)

    def test_volga_at_the_money(self):
        greeks = second_order_greeks(bs_price_tensor, 100, 100, 1.0, 0.05, 0.2)
        assert greeks["volga"] == pytest.approx(9.8501, abs=1e-3)
        assert greeks["gamma"] == pytest.approx(0.018762, abs=1e-6)


class TestBasketFormula:
    @pytest.mark.parametrize("T", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0])
    def test_one_asset_is_black_scholes(self, T):
        grid, axes = build_pricing_grid_analytic(
            [(80, 120)], K=100, T=T, r=0.05, sigma=[0.2], weights=[1.0], n_points=9
        )
        expected = [black_scholes(S, 100, T, 0.05, 0.2) for S in axes[0]]
        np.testing.assert_allclose(grid, expected, rtol=1e-10)

    @pytest.mark.parametrize("T", [0.25, 1.0, 2.0])
    def test_two_assets_against_an_integral(self, T):
        """Fix one asset, price the other with Black-Scholes, integrate over the first."""
        K, r, s1, s2 = 100.0, 0.05, 0.2, 0.3
        z = np.linspace(-8.0, 8.0, 2001)
        total = 0.0
        for zi in z:
            half = 50.0 * math.exp((r - 0.5 * s1**2) * T + s1 * math.sqrt(T) * zi)
            left = K - half
            if left > 1e-9:
                value = black_scholes(50.0, left, T, r, s2) * math.exp(r * T)
            else:
                value = half - K + 50.0 * math.exp(r * T)
            total += pdf(zi) * value
        exact = math.exp(-r * T) * total * (z[1] - z[0])

        grid, _ = build_pricing_grid_analytic(
            [(80, 120)] * 2, K=K, T=T, r=r, sigma=[s1, s2], weights=[0.5, 0.5], n_points=3
        )
        assert grid[1, 1] == pytest.approx(exact, rel=0.015)

    def test_surrogate_at_six_months_against_simulation(self):
        sigma, weights = [0.2, 0.25, 0.3], [1 / 3] * 3
        surrogate = TTSurrogate.from_basket_analytic(
            [(80, 120)] * 3, K=100, T=0.5, r=0.05, sigma=sigma, weights=weights, n_points=21
        )
        price, stderr = simulate_basket(
            np.array([100.0, 104.0, 96.0]),
            K=100,
            T=0.5,
            r=0.05,
            sigma=np.array(sigma),
            corr=np.eye(3),
            weights=np.array(weights),
            n_paths=400_000,
            seed=1,
        )
        assert surrogate.evaluate([100.0, 104.0, 96.0]) == pytest.approx(
            price, abs=4 * stderr + 0.01 * price
        )

    @pytest.mark.parametrize("spots", [[100.0, 105.0, 95.0], [80.0, 100.0, 120.0]])
    def test_surrogate_greeks_against_the_formula(self, spots):
        sigma, weights = [0.2, 0.25, 0.3], [1 / 3] * 3
        surrogate = TTSurrogate.from_basket_analytic(
            [(80, 120)] * 3, K=100, T=1.0, r=0.05, sigma=sigma, weights=weights, eps=1e-6
        )

        def formula(x):
            grid, _ = build_pricing_grid_analytic(
                [(s, s + 1.0) for s in x], 100, 1.0, 0.05, sigma, weights, n_points=2
            )
            return grid[0, 0, 0]

        greeks = surrogate.greeks(spots)
        bump = 0.05
        for k in range(3):
            step = bump * np.eye(3)[k]
            up, mid, down = (formula(np.array(spots) + i * step) for i in (1, 0, -1))
            assert greeks["delta"][k] == pytest.approx((up - down) / (2 * bump), abs=2e-3)
            assert greeks["gamma"][k] == pytest.approx((up - 2 * mid + down) / bump**2, abs=2e-4)


class TestHeston:
    @pytest.mark.parametrize("K,put,call", LEWIS)
    def test_published_prices(self, K, put, call):
        params = HestonParams(kappa=4.0, theta=0.25, xi=1.0, rho=-0.5, v0=0.04)
        args = dict(S=100, K=K, T=1.0, r=0.01, params=params, q=0.02)
        assert heston_price(**args, option_type="put") == pytest.approx(put, abs=1e-4)
        assert heston_price(**args, option_type="call") == pytest.approx(call, abs=1e-4)

    @pytest.mark.parametrize("r,q", [(0.1, 0.0), (0.0, 0.05)])
    @pytest.mark.parametrize("K", [80, 100, 120])
    def test_formula_against_simulation(self, K, r, q):
        args = dict(S=100, K=K, T=1.0, r=r, params=HestonParams(), q=q)
        price, stderr = heston_price_mc(
            **args, n_paths=100_000, n_steps=50, seed=3, return_stderr=True
        )
        assert heston_price(**args) == pytest.approx(price, abs=4 * stderr)


class TestLookback:
    @pytest.mark.parametrize("option_type,K,T,prices", HAUG)
    def test_fixed_strike_published_prices(self, option_type, K, T, prices):
        for sigma, price in zip((0.1, 0.2, 0.3), prices):
            value = lookback_fixed_analytic(100, K, T, 0.1, sigma, option_type=option_type)
            assert value == pytest.approx(price, abs=1e-4)

    @pytest.mark.parametrize("r,q", [(0.05, 0.0), (0.02, 0.05), (0.05, 0.05), (0.0, 0.0)])
    def test_against_simulation(self, r, q):
        S, T, sigma = 100.0, 1.0, 0.2
        last, high, low = simulate_extremes(S, T, r, q, sigma)
        for K in (90.0, 110.0):
            for option_type, payoff in (
                ("call", np.maximum(high - K, 0.0)),
                ("put", np.maximum(K - low, 0.0)),
            ):
                price, stderr = discounted_mean(payoff, r, T)
                value = lookback_fixed_analytic(S, K, T, r, sigma, q, option_type)
                assert value == pytest.approx(price, abs=4 * stderr)
        for option_type, payoff in (("call", last - low), ("put", high - last)):
            price, stderr = discounted_mean(payoff, r, T)
            value = lookback_floating_analytic(S, T, r, sigma, q, option_type)
            assert value == pytest.approx(price, abs=4 * stderr)

    def test_equal_rates_are_not_a_special_price(self):
        """The formula divides by r - q, so the price at r = q has to join up."""
        for option_type in ("call", "put"):
            at = lookback_fixed_analytic(100, 105, 1.0, 0.05, 0.2, 0.05, option_type)
            near = lookback_fixed_analytic(100, 105, 1.0, 0.05, 0.2, 0.05 + 1e-5, option_type)
            assert at == pytest.approx(near, abs=2e-3)


class TestBarrier:
    @pytest.mark.parametrize("r,q", [(0.05, 0.0), (0.03, 0.06)])
    @pytest.mark.parametrize("H", [80.0, 95.0, 105.0, 130.0])
    def test_every_type_against_simulation(self, H, r, q):
        S, T, sigma, rebate = 100.0, 1.0, 0.25, 3.0
        last, high, low = simulate_extremes(S, T, r, q, sigma)
        side = "down" if H < S else "up"
        touched = low <= H if H < S else high >= H
        for K in (85.0, 100.0, 115.0):
            for option_type, vanilla in (
                ("call", np.maximum(last - K, 0.0)),
                ("put", np.maximum(K - last, 0.0)),
            ):
                for kind, alive in (("in", touched), ("out", ~touched)):
                    price, stderr = discounted_mean(np.where(alive, vanilla, rebate), r, T)
                    value = barrier_price(
                        S,
                        K,
                        T,
                        r,
                        sigma,
                        H,
                        f"{side}-and-{kind}",
                        q=q,
                        option_type=option_type,
                        rebate=rebate,
                    )
                    assert value == pytest.approx(price, abs=4.5 * stderr + 1e-3)

    @pytest.mark.parametrize("S,H,side", [(90, 95, "down"), (110, 105, "up")])
    def test_spot_already_past_the_barrier(self, S, H, side):
        args = dict(K=100, T=1.0, r=0.05, sigma=0.2, barrier=H)
        assert barrier_price(S, barrier_type=f"{side}-and-out", **args) == 0.0
        assert barrier_price(S, barrier_type=f"{side}-and-in", **args) == pytest.approx(
            black_scholes(S, 100, 1.0, 0.05, 0.2)
        )


class TestDigitalGreeks:
    @pytest.mark.parametrize("payoff_type", ["cash", "asset"])
    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_against_bumped_prices(self, option_type, payoff_type):
        base = dict(S=105.0, K=100.0, T=0.7, r=0.05, sigma=0.25, q=0.03)
        kind = dict(option_type=option_type, payoff_type=payoff_type)

        def slope(name, h):
            up = digital_price(**{**base, name: base[name] + h}, **kind)
            down = digital_price(**{**base, name: base[name] - h}, **kind)
            return (up - down) / (2 * h)

        greeks = digital_greeks(**base, **kind)
        assert greeks["delta"] == pytest.approx(slope("S", 1e-3), rel=1e-5)
        assert greeks["vega"] == pytest.approx(slope("sigma", 1e-5), rel=1e-5)
        assert greeks["theta"] == pytest.approx(-slope("T", 1e-5), rel=1e-5)
        assert greeks["rho"] == pytest.approx(slope("r", 1e-5), rel=1e-5)

        h = 1e-2
        prices = [digital_price(**{**base, "S": 105.0 + i * h}, **kind) for i in (1, 0, -1)]
        gamma = (prices[0] - 2 * prices[1] + prices[2]) / h**2
        assert greeks["gamma"] == pytest.approx(gamma, rel=1e-3)


class TestQuanto:
    @pytest.mark.parametrize("option_type,sign", [("call", 1), ("put", -1)])
    def test_against_simulation_in_the_foreign_currency(self, option_type, sign):
        """Seen from abroad the payoff is an ordinary one, paid in the other currency."""
        S, K, T, r_d, r_f, sigma_s, sigma_fx, rho = 100.0, 100.0, 1.0, 0.05, 0.01, 0.2, 0.1, -0.3
        rng = np.random.default_rng(4)
        z1, z2 = rng.standard_normal((2, 1_000_000))
        z_fx = rho * z1 + math.sqrt(1 - rho**2) * z2
        last = S * np.exp((r_f - 0.5 * sigma_s**2) * T + sigma_s * math.sqrt(T) * z1)
        # Foreign currency per unit of domestic currency, starting at 1
        inverse_fx = np.exp((r_f - r_d - 0.5 * sigma_fx**2) * T - sigma_fx * math.sqrt(T) * z_fx)
        price, stderr = discounted_mean(np.maximum(sign * (last - K), 0.0) * inverse_fx, r_f, T)

        value = quanto_option(S, K, T, r_d, r_f, sigma_s, sigma_fx, rho, 1.0, option_type)
        assert value == pytest.approx(price, abs=4 * stderr)


class TestAmerican:
    @staticmethod
    def tree(S, K, T, r, sigma, q, sign, n=1000):
        dt = T / n
        up = math.exp(sigma * math.sqrt(dt))
        p = (math.exp((r - q) * dt) - 1 / up) / (up - 1 / up)
        values = np.maximum(sign * (S * up ** (n - 2.0 * np.arange(n + 1)) - K), 0.0)
        for i in range(n - 1, -1, -1):
            spots = S * up ** (i - 2.0 * np.arange(i + 1))
            values = math.exp(-r * dt) * (p * values[:-1] + (1 - p) * values[1:])
            values = np.maximum(values, sign * (spots - K))
        return values[0]

    @pytest.mark.parametrize(
        "S,q,option_type",
        [(80, 0.0, "put"), (90, 0.0, "put"), (100, 0.0, "put"), (100, 0.08, "call")],
    )
    def test_against_a_binomial_tree(self, S, q, option_type):
        price, stderr = american_option_lsm(
            S,
            100,
            1.0,
            0.05,
            0.2,
            q=q,
            option_type=option_type,
            n_paths=100_000,
            n_steps=50,
            seed=1,
            return_stderr=True,
        )
        expected = self.tree(S, 100.0, 1.0, 0.05, 0.2, q, 1 if option_type == "call" else -1)
        assert price == pytest.approx(expected, abs=4 * stderr + 0.02)

    def test_never_below_what_exercise_pays_today(self):
        for S in (60, 70, 80):
            assert american_option_lsm(S, 100, 1.0, 0.05, 0.2, n_paths=2_000, seed=0) >= 100 - S


class TestAsian:
    def test_control_variate_with_few_dates(self):
        args = (100, 100, 1.0, 0.05, 0.2)
        better = asian_price_cv(*args, n_paths=100_000, n_steps=4, seed=1)
        plain, stderr = asian_price_mc(
            *args, n_paths=400_000, n_steps=4, seed=2, return_stderr=True
        )
        assert better == pytest.approx(plain, abs=4 * stderr)

    @pytest.mark.parametrize("n_steps", [1, 4, 50])
    def test_geometric_average_on_fixed_dates(self, n_steps):
        args = (100, 95, 1.0, 0.05, 0.2, 0.01)
        price, stderr = asian_price_mc(
            *args,
            average_type="geometric",
            n_paths=200_000,
            n_steps=n_steps,
            seed=2,
            return_stderr=True,
        )
        assert asian_geometric_price(*args, n_steps=n_steps) == pytest.approx(price, abs=4 * stderr)

    def test_geometric_average_limits(self):
        args = (100, 95, 1.0, 0.05, 0.2)
        assert asian_geometric_price(*args, n_steps=1) == pytest.approx(black_scholes(*args))
        assert asian_geometric_price(*args, n_steps=10**6) == pytest.approx(
            asian_geometric_price(*args), abs=1e-4
        )


class TestStandardErrors:
    """The error a method reports should be the spread you see when you repeat it."""

    @pytest.mark.parametrize("K,option_type", [(100, "call"), (140, "call"), (70, "put")])
    @pytest.mark.parametrize(
        "pricer", [bs_price_antithetic, bs_price_qmc, bs_price_importance, bs_price_stratified]
    )
    def test_reported_error_matches_the_spread(self, pricer, K, option_type):
        runs = [
            pricer(
                100,
                K,
                1.0,
                0.05,
                0.2,
                option_type=option_type,
                n_paths=4096,
                seed=seed,
                return_stderr=True,
            )
            for seed in range(60)
        ]
        prices, errors = np.array(runs).T
        spread = prices.std(ddof=1)
        assert 0.6 < errors.mean() / spread < 1.6
        expected = black_scholes(100, K, 1.0, 0.05, 0.2, sign=1 if option_type == "call" else -1)
        assert prices.mean() == pytest.approx(
            expected, abs=5 * spread / math.sqrt(len(runs)) + 1e-6
        )


class TestSmallPrint:
    def test_vasicek_without_mean_reversion(self):
        r0, sigma, T = 0.05, 0.02, 10.0
        exact = math.exp(-r0 * T + sigma**2 * T**3 / 6)
        assert vasicek_bond_price(r0, 0.0, 0.05, sigma, T) == pytest.approx(exact, rel=1e-12)
        assert vasicek_bond_price(r0, 1e-5, 0.05, sigma, T) == pytest.approx(exact, rel=1e-4)
        assert vasicek_option_price(r0, 0.0, 0.05, sigma, 1.0, 5.0, 0.8) == pytest.approx(
            vasicek_option_price(r0, 1e-5, 0.05, sigma, 1.0, 5.0, 0.8), rel=1e-3
        )

    def test_cds_shorter_than_a_quarter(self):
        assert cds_spread(0.02, T=0.2, recovery=0.4) == pytest.approx(0.02 * 0.6, rel=0.01)

    def test_drawdown_counts_the_first_day(self):
        assert PortfolioRisk(np.array([-0.1, 0.05, 0.02])).max_drawdown() == pytest.approx(-0.1)

    def test_gamma_scalping_hedges_the_straddle(self):
        K, T, r, sigma, n = 100.0, 0.5, 0.0, 0.2, 100
        prices = np.concatenate([np.linspace(100, 115, n // 2), np.linspace(115, 104, n // 2 + 1)])
        strategy = GammaScalpingStrategy(K, T, r, sigma, n_steps=n)
        result = BacktestEngine(strategy, prices, initial_capital=1e4).run()

        left = [max(T * (1 - i / n), 1e-9) for i in range(n + 1)]
        straddle = np.array(
            [
                black_scholes(S, K, t, r, sigma) + black_scholes(S, K, t, r, sigma, sign=-1)
                for S, t in zip(prices, left)
            ]
        )
        alone = np.diff(straddle)
        hedged = alone + np.diff(result.equity_curve)
        assert np.std(hedged) < 0.5 * np.std(alone)
