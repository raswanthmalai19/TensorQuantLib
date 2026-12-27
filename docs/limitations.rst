Limitations
===========

What this library doesn't do, and where not to trust its numbers. The same
list is in `LIMITATIONS.md
<https://github.com/raswanthmalai19/TensorQuantLib/blob/main/LIMITATIONS.md>`_.


Tensor trains
-------------

- **The full grid gets too big after about 5 assets.** ``from_basket_analytic``
  and ``from_basket_mc`` build it first, and it grows as points to the power of
  assets. ``from_function`` samples the grid with TT-cross instead. It has been
  measured up to 10 assets, but only with a smooth formula.
- **TT-cross estimates its own error.** It stops when 200 random points are
  within ``eps`` on average, so a corner it never looked at can be worse.
- **Noise doesn't compress.** A table from a formula shrinks a lot. A table
  where every price is simulated doesn't, and at ``eps=1e-3`` it comes out
  larger than it went in.
- **It is slower than a lookup.** If the full table fits in memory, indexing it
  with NumPy is 10 to 20 times faster than reading prices out of the tensor
  train.
- **eps is an average, not a promise.** It bounds the relative error over the
  whole table, so a single price can be further off.
- **Kinks compress badly.** Digital payoffs, barriers near the spot and short
  maturities need higher ranks.
- **The grid is even.** Points aren't packed closer around the strike, and
  between points the surrogate interpolates in straight lines.
- **Outside the grid you get the edge.** A spot price beyond the range you
  built is moved to the nearest edge without a warning.
- **Greeks are as coarse as the grid.** The surrogate's delta and gamma are
  differences over one grid cell, so use more points if you need them sharper.


Basket prices
-------------

- ``from_basket_analytic`` replaces the basket with one asset that has the same
  mean and variance, and it assumes the assets are **not correlated**. For a
  price you care about use ``from_basket_mc`` or ``simulate_basket``, which
  take a correlation matrix.
- If the correlation matrix isn't positive definite, a small value (1e-8) is
  added to its diagonal so the simulation can run. You aren't told.


Models
------

- Apart from Heston, the local volatility model and the rate models, volatility
  and rates are constant. There is no term structure.
- American, arithmetic Asian, cliquet and rainbow prices come from simulation,
  so they carry sampling error. Ask for it with ``return_stderr=True`` where
  the function has it.
- The barrier and lookback formulas assume that the price is watched all the
  time. The simulations only look once per step, so the two differ a little: a
  knock-out is worth more in the simulation and a lookback less.
- Barrier rebates are paid at expiry, also when the option is knocked out
  early.
- The Longstaff-Schwartz price depends on the number of steps and on the
  polynomial used in the regression.
- SABR uses Hagan's approximation, which gets worse for long maturities and
  strikes far from the forward.
- Market data comes from Yahoo Finance through ``yfinance``. It is unofficial
  and can break or be late.


Autodiff
--------

- ``Tensor`` gives exact first derivatives. Second derivatives come from small
  bumps, so they are approximate and depend on the bump size.
- ``a += b`` raises an error on a ``Tensor``. Write ``a = a + b``.
- Real numbers in double precision only.
- Every operation runs in Python as it is called. Nothing is compiled.


Speed and checking
------------------

- One CPU thread and no GPU support.
- There are no published timings for the individual pricers yet.
- Version 0.3.0 on PyPI has mistakes that are corrected in the repository. They
  are listed under "Fixed" in the :doc:`changelog`.
- The tests compare prices with published values, known formulas and separate
  simulations. They don't yet compare against QuantLib.
- It is alpha software and hasn't been used to trade.
