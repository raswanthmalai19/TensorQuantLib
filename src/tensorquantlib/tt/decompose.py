"""
Tensor-Train decomposition algorithms.

Implements:
    - tt_svd:   TT-SVD decomposition (Oseledets, 2011)
    - tt_round: TT-rounding via orthogonalization + truncated SVD
    - tt_cross: Black-box TT-Cross approximation (Oseledets & Tyrtyshnikov, 2010)
              Builds a TT decomposition without forming the full tensor,
              making 6+ asset problems feasible.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import qr


def tt_svd(
    tensor: np.ndarray,
    eps: float = 1e-6,
    max_rank: int | None = None,
) -> list[np.ndarray]:
    """Tensor-Train SVD decomposition.

    Decomposes a d-dimensional tensor A of shape (n1, n2, ..., nd) into
    a list of TT-cores [G1, G2, ..., Gd] where
    G_k has shape (r_{k-1}, n_k, r_k) and r_0 = r_d = 1.

    The reconstruction satisfies
    ``||A - A_TT||_F <= eps * ||A||_F``.

    Algorithm: Sequential left-to-right unfolding with truncated SVD.
    Per-step truncation threshold: ``delta = eps * ||A||_F / sqrt(d-1)``.

    Args:
        tensor: Input tensor, shape (n1, n2, ..., nd).
        eps: Relative truncation tolerance.
        max_rank: Maximum TT-rank (optional safety cap).

    Returns:
        List of TT-cores. cores[k].shape = (r_{k-1}, n_k, r_k).
    """
    d = tensor.ndim
    if d < 2:
        raise ValueError(f"Tensor must have at least 2 dimensions, got {d}")
    if eps < 0:
        raise ValueError(f"eps must be non-negative, got {eps}")
    if max_rank is not None and max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    shape = tensor.shape
    norm_A = np.linalg.norm(tensor)

    # Handle zero tensor
    if norm_A < 1e-15:
        cores = []
        for k in range(d):
            cores.append(np.zeros((1, shape[k], 1)))
        return cores

    # Per-step truncation threshold (guarantees total error <= eps * ||A||_F)
    delta = eps * norm_A / np.sqrt(d - 1)

    cores = []
    C = tensor.copy().astype(np.float64)
    r_prev = 1

    for k in range(d - 1):
        n_k = shape[k]
        # Reshape C into 2D matrix: (r_prev * n_k) x (remaining dimensions)
        C = C.reshape(r_prev * n_k, -1)

        # Economy SVD
        U, S, Vt = np.linalg.svd(C, full_matrices=False)

        # Rank selection: find smallest r_k such that
        # sqrt(sum(S[r_k:]^2)) <= delta
        # Use reverse cumsum for numerical stability
        S_sq = S**2
        tail_norms_sq = np.cumsum(S_sq[::-1])[::-1]  # tail_norms_sq[i] = sum(S[i:]^2)

        # Find rank: smallest r such that tail_norms_sq[r] <= delta^2
        # tail_norms_sq has length len(S), and we want the smallest r >= 1
        # such that tail_norms_sq[r] <= delta^2 (where tail_norms_sq[len(S)] = 0)
        delta_sq = delta**2
        r_k = len(S)  # default: keep all
        for i in range(1, len(S)):
            if tail_norms_sq[i] <= delta_sq:
                r_k = i
                break

        # Apply max_rank cap
        if max_rank is not None:
            r_k = min(r_k, max_rank)

        # Ensure at least rank 1
        r_k = max(r_k, 1)

        # Truncate
        U_trunc = U[:, :r_k]
        S_trunc = S[:r_k]
        Vt_trunc = Vt[:r_k, :]

        # Store core: reshape U into (r_prev, n_k, r_k)
        cores.append(U_trunc.reshape(r_prev, n_k, r_k))

        # Prepare next iteration: C = diag(S) @ Vt
        C = np.diag(S_trunc) @ Vt_trunc
        r_prev = r_k

    # Last core: reshape remaining matrix into (r_prev, n_d, 1)
    n_d = shape[-1]
    cores.append(C.reshape(r_prev, n_d, 1))

    return cores


def tt_round(
    cores: list[np.ndarray],
    eps: float = 1e-6,
    max_rank: int | None = None,
) -> list[np.ndarray]:
    """Reduce TT-ranks via orthogonalization + truncated SVD sweep.

    Two-pass algorithm:
    1. Right-to-left QR sweep (right-orthogonalize)
    2. Left-to-right SVD sweep with truncation

    This is used after TT arithmetic (e.g., tt_add) which inflates ranks.

    Args:
        cores: List of TT-cores.
        eps: Relative truncation tolerance.
        max_rank: Maximum allowed rank.

    Returns:
        New list of TT-cores with reduced ranks.
    """
    d = len(cores)
    if d < 2:
        return [c.copy() for c in cores]

    # Work with copies
    cores = [c.copy() for c in cores]

    # Compute norm for truncation threshold
    # Reconstruct isn't feasible for large tensors, so estimate from cores
    # We use the Frobenius norm through the TT structure
    # For simplicity, do full reconstruction if small, otherwise use core norms
    norm_est = _tt_norm(cores)
    if norm_est < 1e-15:
        return cores

    delta = eps * norm_est / np.sqrt(d - 1)

    # ---- Pass 1: Right-to-left QR sweep ----
    for k in range(d - 1, 0, -1):
        r_left, n_k, r_right = cores[k].shape
        # Reshape core to (r_left, n_k * r_right) then transpose → (n_k * r_right, r_left)
        M = cores[k].reshape(r_left, n_k * r_right).T
        Q, R = np.linalg.qr(M)
        # Q: (n_k * r_right, new_r), R: (new_r, r_left)
        new_r = Q.shape[1]
        cores[k] = Q.T.reshape(new_r, n_k, r_right)
        # Absorb R into the previous core: contract on right bond dimension
        r_left_prev, n_prev, _ = cores[k - 1].shape
        # cores[k-1]: (r_left_prev, n_prev, r_left), R: (new_r, r_left)
        # new_core[k-1][i,j,l] = sum_m cores[k-1][i,j,m] * R[l,m]
        new_prev = cores[k - 1].reshape(r_left_prev * n_prev, r_left) @ R.T
        cores[k - 1] = new_prev.reshape(r_left_prev, n_prev, new_r)

    # ---- Pass 2: Left-to-right SVD sweep with truncation ----
    for k in range(d - 1):
        r_left, n_k, r_right = cores[k].shape
        M = cores[k].reshape(r_left * n_k, r_right)

        U, S, Vt = np.linalg.svd(M, full_matrices=False)

        # Rank truncation
        S_sq = S**2
        tail_norms_sq = np.cumsum(S_sq[::-1])[::-1]
        delta_sq = delta**2

        r_new = len(S)
        for i in range(1, len(S)):
            if tail_norms_sq[i] <= delta_sq:
                r_new = i
                break

        if max_rank is not None:
            r_new = min(r_new, max_rank)
        r_new = max(r_new, 1)

        U_trunc = U[:, :r_new]
        S_trunc = S[:r_new]
        Vt_trunc = Vt[:r_new, :]

        cores[k] = U_trunc.reshape(r_left, n_k, r_new)

        # Absorb S*Vt into next core
        SV = np.diag(S_trunc) @ Vt_trunc  # (r_new, r_right)
        _r_left_next, _n_next, _r_right_next = cores[k + 1].shape
        # cores[k+1] was (r_right, n_next, r_right_next), multiply from left
        cores[k + 1] = np.einsum("ij,jkl->ikl", SV, cores[k + 1])

    return cores


def _tt_norm(cores: list[np.ndarray]) -> float:
    """Compute the Frobenius norm of a tensor in TT format.

    Uses the transfer matrix approach: ||A||_F^2 = <A, A>_TT.
    Complexity: O(d * n * r^4) where r is the max rank.
    """
    d = len(cores)
    # Initialize: contract first core with itself
    # cores[0] shape: (1, n_0, r_0)
    G = cores[0]
    # <G, G> along mode n_0: sum over n_0 of G[:, i, :] ⊗ G[:, i, :]
    # Result shape: (r_0, r_0), but since r_left=1 for first core, it's (r_0, r_0)
    r_0 = G.shape[2]
    Z = np.zeros((r_0, r_0))
    for i in range(G.shape[1]):
        Z += G[0, i, :].reshape(-1, 1) @ G[0, i, :].reshape(1, -1)

    for k in range(1, d):
        G = cores[k]
        _r_left, n_k, r_right = G.shape
        Z_new = np.zeros((r_right, r_right))
        for i in range(n_k):
            # G[:, i, :] is (r_left, r_right)
            slice_k = G[:, i, :]  # (r_left, r_right)
            # Z is (r_left, r_left) from previous step
            # Contribution: slice_k^T @ Z @ slice_k → (r_right, r_right)
            Z_new += slice_k.T @ Z @ slice_k
        Z = Z_new

    # Z is now (1, 1): the squared norm
    return float(np.sqrt(float(Z.item())))


# ======================================================================
# TT-Cross (black-box approximation: no full tensor needed)
# ======================================================================


def _maxvol_rows(A: np.ndarray) -> np.ndarray:
    """Pick r rows of the n × r matrix A whose determinant is close to the largest.

    Starts from the pivots of a QR factorisation, then swaps in any row that would
    make the determinant grow.
    """
    r = A.shape[1]
    _, _, pivots = qr(A.T, pivoting=True, mode="economic")
    rows: np.ndarray = np.array(pivots[:r])

    for _ in range(100):
        # Row i of B says how to build row i of A from the chosen rows
        B = np.linalg.solve(A[rows].T, A.T).T
        i, j = np.unravel_index(int(np.argmax(np.abs(B))), B.shape)
        if abs(B[i, j]) <= 1.01:
            break
        rows[j] = i
    return rows


def _interpolate_rows(C: np.ndarray, tol: float, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Write C as M @ C[rows], up to a relative error of about tol.

    Returns the chosen rows and M, which is the identity on those rows.
    """
    U, s, _ = np.linalg.svd(C, full_matrices=False)
    left_out = np.sqrt(np.cumsum(s[::-1] ** 2)[::-1])  # left_out[r]: what rank r misses
    rank = min(max(int(np.sum(left_out > tol * left_out[0])), 1), max_rank)
    U = U[:, :rank]
    rows = _maxvol_rows(U)
    return rows, np.linalg.solve(U[rows].T, U.T).T


def tt_cross(
    fn: Callable[..., float],
    shape: tuple[int, ...],
    eps: float = 1e-4,
    max_rank: int = 20,
    n_sweeps: int = 8,
    seed: int = 42,
) -> list[np.ndarray]:
    """Build a tensor train from a function, without forming the full tensor.

    This is TT-cross (Oseledets & Tyrtyshnikov, 2010). It asks for O(d · r² · n)
    entries per sweep instead of the O(n^d) that TT-SVD needs, which is what makes
    6 or more dimensions possible.

    Algorithm
    ---------
    1. Start from a few random index sets for the modes to the right of each core.
    2. Sweep left to right. At each core, evaluate ``fn`` on every combination of
       the left indices, the core's own index and the right indices, and keep the
       rows that the others can be interpolated from (maxvol). The interpolation
       matrix is the core.
    3. Compare the result with ``fn`` at random points, and stop once the relative
       error is below ``eps``.
    4. Otherwise sweep back to improve the right index sets, add a few random ones
       so that the ranks can grow, and go on with step 2.

    Parameters
    ----------
    fn : callable
        Function accepting ``d`` integer arguments (grid indices)
        and returning a float::

            fn(i_0, i_1, ..., i_{d-1}) -> float

        Every entry is asked for once and then remembered.
    shape : tuple of int
        Mode sizes ``(n_0, n_1, ..., n_{d-1})``.  These are *index* sizes.
        To convert continuous axes to indices, wrap ``fn`` accordingly.
    eps : float
        Target relative error, measured at 200 random points. It is an estimate and
        not a guarantee, and it isn't reached if ``max_rank`` or ``n_sweeps`` is
        too small.
    max_rank : int
        Hard upper bound on TT-ranks.
    n_sweeps : int
        Largest number of left-to-right sweeps.
    seed : int
        Random seed for the first index sets and the test points.

    Returns
    -------
    list of np.ndarray
        TT-cores[k].shape = ``(r_{k-1}, n_k, r_k)`` with
        ``r_0 = r_d = 1``.

    Examples
    --------
    Compress a 6-asset basket payoff without forming the 15^6 grid::

        import numpy as np
        from tensorquantlib.tt.decompose import tt_cross

        # price_lookup(i0, i1, i2, i3, i4, i5) prices the basket at the i-th
        # point on each asset's price axis.
        axes = [np.linspace(80, 120, 15)] * 6
        def price_lookup(*indices):
            spots = [axes[k][i] for k, i in enumerate(indices)]
            return basket_price(spots, ...)   # your own pricer

        cores = tt_cross(price_lookup, shape=(15,)*6, max_rank=15, n_sweeps=6)

    Notes
    -----
    After calling ``tt_cross``, wrap the result in a ``TTSurrogate``::

        from tensorquantlib.tt.surrogate import TTSurrogate
        surr = TTSurrogate(cores=cores, axes=axes, eps=eps)

    The function has to be smooth. A simulated price carries noise that no low rank
    can follow, so fix the seed inside ``fn`` or use many paths.
    """
    d = len(shape)
    if d < 2:
        raise ValueError(f"TT-Cross requires at least 2 dimensions, got {d}")
    if eps < 0:
        raise ValueError(f"eps must be non-negative, got {eps}")
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    rng = np.random.default_rng(seed)
    known: dict[tuple[int, ...], float] = {}

    def evaluate(rows: np.ndarray) -> np.ndarray:
        """fn at each row of indices."""
        values = np.empty(len(rows))
        for m, key in enumerate(map(tuple, rows.tolist())):
            if key not in known:
                known[key] = float(fn(*key))
            values[m] = known[key]
        return values

    def random_indices(count: int, first: int) -> np.ndarray:
        """Random indices for the modes from ``first`` to the last one."""
        columns = [rng.integers(0, n, size=count) for n in shape[first:]]
        return np.stack(columns, axis=1) if columns else np.zeros((1, 0), dtype=int)

    def block(k: int) -> np.ndarray:
        """fn on left[k] × every index of mode k × right[k]."""
        r_l, n_k, r_r = len(left[k]), shape[k], len(right[k])
        il, ik, ir = (g.ravel() for g in np.indices((r_l, n_k, r_r)))
        rows = np.hstack([left[k][il], ik[:, None], right[k][ir]])
        return evaluate(rows).reshape(r_l, n_k, r_r)

    # left[k] holds indices for the modes before k, right[k] for the modes after it
    extra = 3
    left = [np.zeros((1, 0), dtype=int) for _ in range(d)]
    right = [random_indices(extra, k + 1) for k in range(d)]

    test_points = random_indices(200, 0)
    test_values = evaluate(test_points)
    scale = float(np.linalg.norm(test_values)) or 1.0

    tol = max(0.1 * eps, 1e-14)
    best: list[np.ndarray] = []
    best_error = np.inf

    for sweep in range(max(n_sweeps, 1)):
        cores: list[np.ndarray] = []
        for k in range(d - 1):
            C = block(k)
            rows, core = _interpolate_rows(C.reshape(-1, C.shape[2]), tol, max_rank)
            cores.append(core.reshape(C.shape[0], C.shape[1], -1))
            il, ik = np.divmod(rows, shape[k])
            left[k + 1] = np.hstack([left[k][il], ik[:, None]])
        cores.append(block(d - 1))

        found = cores[0][:, test_points[:, 0], :]
        for k in range(1, d):
            found = np.einsum("amr,rms->ams", found, cores[k][:, test_points[:, k], :])
        error = float(np.linalg.norm(found[0, :, 0] - test_values)) / scale
        if not best or error < best_error:
            best, best_error = cores, error
        if best_error <= eps or sweep == n_sweeps - 1:
            break

        for k in range(d - 1, 0, -1):
            C = block(k)
            columns, _ = _interpolate_rows(C.reshape(C.shape[0], -1).T, tol, max_rank)
            ik, ir = np.divmod(columns, C.shape[2])
            chosen = np.hstack([ik[:, None], right[k][ir]])
            right[k - 1] = np.vstack([chosen, random_indices(extra, k)])

    return best
