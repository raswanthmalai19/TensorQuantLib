TensorQuantLib
==============

An options pricing library in Python. The automatic differentiation engine and
the tensor train compression are written from scratch, and the only
dependencies are NumPy and SciPy.

It is a student project and still alpha. Read :doc:`limitations` before you
rely on a number from it.

TensorQuantLib is maintained by `Raswanthkrishna M
<https://raswanthkrishnaportfolio.vercel.app>`_.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   quickstart
   performance
   api
   theory
   limitations
   changelog


A short example
---------------

.. code-block:: python

   from tensorquantlib import TTSurrogate

   # A basket of three assets, compressed once
   surr = TTSurrogate.from_basket_analytic(
       S0_ranges=[(80, 120)] * 3,
       K=100, T=1.0, r=0.05,
       sigma=[0.2, 0.25, 0.3],
       weights=[1/3, 1/3, 1/3],
       n_points=30,
   )
   surr.print_summary()

   # Then priced from the compressed table
   price = surr.evaluate([100.0, 100.0, 100.0])
   greeks = surr.greeks([100.0, 100.0, 100.0])


What's inside
-------------

- **Vanilla options:** Black-Scholes prices and Greeks, implied volatility,
  volatility surfaces
- **Stochastic and local volatility:** Heston, SABR, SVI, Dupire
- **Jumps:** Merton and Kou
- **Early exercise:** Longstaff-Schwartz
- **Exotics:** Asian, digital, barrier, lookback, cliquet and rainbow options
- **Rates, FX and credit:** Vasicek, CIR, Nelson-Siegel, Black-76,
  Garman-Kohlhagen, the Merton default model, CDS
- **Simulation:** antithetic paths, control variates, Sobol, importance and
  stratified sampling
- **Risk and backtesting:** VaR, CVaR, scenarios, hedging strategies with costs
- **Tensor trains:** TT-SVD, TT-cross, rounding and arithmetic
- **Autodiff:** the ``Tensor`` class


Index
-----

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
