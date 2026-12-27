Performance
===========

What has been measured so far, and which settings change it. The full results
are in `benchmarks/RESULTS.md
<https://github.com/raswanthmalai19/TensorQuantLib/blob/main/benchmarks/RESULTS.md>`_.
Run them yourself, because your machine will give different speeds:

.. code-block:: bash

   python benchmarks/bench_tt_vs_mc.py


Memory
------

A basket price table with 15 points per asset and ``eps=1e-3``, built from a
formula:

========  ============  ============  ==========  ==========
Assets    Full table    Compressed    Smaller by  Max rank
========  ============  ============  ==========  ==========
2         1.8 KB        0.7 KB        2x          3
3         26 KB         1.8 KB        15x         3
4         0.39 MB       2.8 KB        141x        3
5         5.79 MB       3.9 KB        1534x       3
========  ============  ============  ==========  ==========

This is the easy case, because the prices are perfectly smooth. When every
price in the table is simulated, the noise doesn't compress. With 3 assets and
20,000 paths, the table is 9.1x smaller at ``eps=1e-2`` and larger than the
original at ``eps=1e-3``.


More assets
-----------

Above 5 assets the full table soon gets too big to build. ``from_function`` uses
TT-cross, which only asks for the prices it needs. With 15 points per asset,
``eps=1e-3`` and the same smooth formula:

========  =================  ===========  ==========  =====
Assets    Full table         Prices used  Compressed  Error
========  =================  ===========  ==========  =====
5         759,375            682          3.9 KB      0.1%
6         11,390,625         2,371        7.3 KB      0.02%
8         2,562,890,625      2,993        9.4 KB      0.07%
10        576,650,390,625    1,309        8.7 KB      0.1%
========  =================  ===========  ==========  =====


Reading prices
--------------

If the full table fits in memory, indexing it with NumPy is 10 to 20 times
faster than reading prices out of the tensor train. So the tensor train is a
way to save memory, not time.


The settings that matter
------------------------

``eps``
~~~~~~~

The tolerance of the compression. Three assets, 30 points each, where the full
table is 210.9 KB:

========  ========  ==========  ===========  ==============
eps       Max rank  Size        Smaller by   Measured error
========  ========  ==========  ===========  ==============
1e-1      1         0.7 KB      300x         5.85e-02
1e-2      2         1.9 KB      112.5x       2.32e-03
1e-3      3         3.5 KB      60.0x        6.39e-05
1e-6      5         8.2 KB      25.7x        3.79e-08
========  ========  ==========  ===========  ==============

The error is relative and over the whole table. A single price can be further
off, so check a few points that matter to you against ``simulate_basket``.
There is no point in asking for less error than the noise in the table.

``n_points``
~~~~~~~~~~~~

Points per asset. More points make the straight-line interpolation closer, and
the full table that has to be built first grows as ``n_points ** assets``.
Start with 20 to 30 for up to three assets and 15 for five.

``max_rank``
~~~~~~~~~~~~

A cap on the ranks. It keeps a badly behaved payoff from using a lot of memory,
and it can cost accuracy, because the cap wins over ``eps``.


Simulation
----------

The Monte Carlo pricers take ``n_paths``, and most take ``seed`` and
``return_stderr``. The error falls with the square root of the paths, so four
times the paths halves it. ``compare_variance_reduction`` shows what each
method does for your option:

.. code-block:: python

   from tensorquantlib import compare_variance_reduction

   results = compare_variance_reduction(
       S=100, K=100, T=1.0, r=0.05, sigma=0.2, n_paths=50_000,
   )

For an arithmetic Asian option, ``asian_price_cv`` uses the geometric Asian
price as a control variate.


Heston calibration
------------------

``HestonCalibrator.fit`` is the slowest call in the library, because every step
of the optimiser prices the whole surface again. To make it quicker, lower
``n_restarts`` and ``maxiter`` or fit to fewer strikes, and look at the
``rmse_`` it leaves behind. It always starts from the same first guess, so the
parameters from an earlier fit don't speed it up.
