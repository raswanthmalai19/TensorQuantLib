# Benchmark results

Run on 25 December 2026 (the TT-cross section on 27 December) with `python benchmarks/bench_tt_vs_mc.py`, on a 4-core x86-64 Linux machine with Python 3.13 and NumPy 2.5. Sizes and errors should repeat anywhere. Speeds won't.

All the price tables here are basket calls with K=100, T=1 and spots from 80 to 120.

## Size of the compressed table

15 points per asset, `eps=1e-3`:

| Assets | Entries | Full table | Compressed | Smaller by | Max rank |
|---|---|---|---|---|---|
| 2 | 225 | 1.8 KB | 0.7 KB | 2x | 3 |
| 3 | 3,375 | 26 KB | 1.8 KB | 15x | 3 |
| 4 | 50,625 | 0.39 MB | 2.8 KB | 141x | 3 |
| 5 | 759,375 | 5.79 MB | 3.9 KB | 1534x | 3 |

**This is the easy case.** These tables come from a formula (`from_basket_analytic`), so they are perfectly smooth, and the price depends mostly on the average of the spots. That is why the rank stays at 3.

## The hard case: tables from a simulation

The same kind of table, with every price simulated from 20,000 paths (`build_pricing_grid`, correlation 0.3):

| Assets | Points each | `eps` | Smaller by | Max rank |
|---|---|---|---|---|
| 2 | 15 | 1e-2 | 3.8x | 2 |
| 2 | 15 | 1e-3 | 0.6x | 12 |
| 3 | 10 | 1e-2 | 9.1x | 3 |
| 3 | 10 | 1e-3 | 0.8x | 10 |

Below the noise of the simulation there is nothing left to compress. At `eps=1e-3` the compressed table is larger than the original.

## More assets, without the full table

`TTSurrogate.from_function` uses TT-cross, which picks the entries it needs instead of filling the table. 15 points per asset, `eps=1e-3`, prices from the same formula:

| Assets | Entries | Prices used | Compressed | Max rank | Error | Largest error |
|---|---|---|---|---|---|---|
| 5 | 759,375 | 682 | 3.9 KB | 3 | 9.5e-04 | 0.066 |
| 6 | 11,390,625 | 2,371 | 7.3 KB | 4 | 1.6e-04 | 0.006 |
| 8 | 2,562,890,625 | 2,993 | 9.4 KB | 4 | 7.4e-04 | 0.017 |
| 10 | 576,650,390,625 | 1,309 | 8.7 KB | 3 | 1.0e-03 | 0.046 |

Both errors are measured at 2,000 random entries that TT-cross wasn't told about. The first is relative, the second is in price units. Each table took about a second or less. This is the easy case again: with simulated prices the noise would keep the error up.

## Tolerance

3 assets, 30 points each, from the formula. The full table is 210.9 KB.

| `eps` | Max rank | Compressed | Smaller by | Measured error |
|---|---|---|---|---|
| 1e-1 | 1 | 0.7 KB | 300x | 5.85e-02 |
| 1e-2 | 2 | 1.9 KB | 112.5x | 2.32e-03 |
| 1e-3 | 3 | 3.5 KB | 60.0x | 6.39e-05 |
| 1e-6 | 5 | 8.2 KB | 25.7x | 3.79e-08 |
| 1e-10 | 7 | 14.8 KB | 14.3x | 6.57e-11 |

The error is relative and over the whole table, so a single price can be further off.

## Reading prices back

50,000 random entries, 20 points per asset, in million reads per second:

| Assets | Python loop over the full table | Tensor train | NumPy indexing of the full table |
|---|---|---|---|
| 2 | 1.1 | 30 | 290 |
| 3 | 1.0 | 9 | 179 |
| 4 | 0.9 | 5 | 93 |

The script compares the tensor train with a Python loop, which flatters it. If the full table fits in memory, indexing it with NumPy is 10 to 20 times faster than the tensor train.

## Older numbers

The February 2026 version used a different basket formula, whose tables had ranks up to 25. On an Apple M1 it gave 42x at 5 assets (5.79 MB to 142 KB) and 4x at 4 assets. That is where the 42x in older descriptions of this project comes from.
