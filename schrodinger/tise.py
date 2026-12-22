"""Time-independent Schrödinger equation via finite differences.

We discretize

    H = -hbar^2 / (2 m) d^2/dx^2 + V(x)

on a uniform grid with Dirichlet boundary conditions (``psi = 0`` one grid
step beyond the first and last samples). The matrix is symmetric tridiagonal, so
the lowest-lying eigenpairs come from LAPACK's direct tridiagonal eigensolver.

Boundary-condition note
------------------------
With ``N`` interior samples spaced by ``dx`` the implicit zeros sit at
``x_min - dx`` and ``x_max + dx``. For the infinite square well this means the
*effective* box width is ``L = (N + 1) * dx`` rather than ``x_max - x_min`` --
a small but real detail that the tests account for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal


@dataclass
class Eigenstates:
    """Result of :func:`solve`.

    Attributes
    ----------
    x : grid points, shape ``(N,)``
    energies : ascending eigenvalues, shape ``(k,)``
    states : columns are wavefunctions, shape ``(N, k)``, normalized so that
        ``sum |psi|^2 dx = 1``
    dx : grid spacing
    """

    x: np.ndarray
    energies: np.ndarray
    states: np.ndarray
    dx: float

    def __len__(self) -> int:
        return len(self.energies)

    def probability_density(self, n: int) -> np.ndarray:
        """``|psi_n(x)|^2`` for the n-th state (n = 0 is the ground state)."""
        return np.abs(self.states[:, n]) ** 2

    def effective_box_width(self) -> float:
        """Effective infinite-square-well width implied by the grid, ``(N+1) dx``."""
        return (len(self.x) + 1) * self.dx


def build_grid(x_min: float, x_max: float, N: int):
    """Return a uniform grid ``x`` of ``N`` points and its spacing ``dx``."""
    x = np.linspace(x_min, x_max, N)
    dx = x[1] - x[0]
    return x, dx


def hamiltonian(x: np.ndarray, V, hbar: float = 1.0, m: float = 1.0) -> sparse.csr_matrix:
    """Build the sparse finite-difference Hamiltonian (Dirichlet BCs).

    ``V`` may be a callable ``V(x)`` or a precomputed array of on-grid values.
    """
    N = len(x)
    dx = x[1] - x[0]
    Vx = V(x) if callable(V) else np.asarray(V, dtype=float)

    # Three-point stencil for -hbar^2/(2m) d^2/dx^2.
    coeff = hbar**2 / (2.0 * m * dx**2)
    main = 2.0 * coeff + Vx
    off = -coeff * np.ones(N - 1)
    H = sparse.diags([off, main, off], offsets=[-1, 0, 1], format="csr")
    return H


def _fix_signs(vecs: np.ndarray) -> None:
    """Flip columns in place so that each one's largest lobe is positive.

    A state that is odd about the grid centre has two lobes of equal height and
    opposite sign, so a bare ``argmax`` would let rounding noise pick the sign.
    Taking the first entry within a small tolerance of the maximum settles it.
    """
    for j in range(vecs.shape[1]):
        mag = np.abs(vecs[:, j])
        first = np.argmax(mag >= (1.0 - 1e-6) * mag.max())
        if vecs[first, j] < 0:
            vecs[:, j] *= -1.0


def solve(x: np.ndarray, V, k: int = 6, hbar: float = 1.0, m: float = 1.0) -> Eigenstates:
    """Find the ``k`` lowest eigenstates of ``H`` on grid ``x`` for potential ``V``.

    Returns an :class:`Eigenstates` with energies sorted ascending and
    wavefunctions normalized and sign-fixed (largest lobe positive) so plots
    and tests are reproducible.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if k >= len(x):
        raise ValueError("k must be smaller than the number of grid points")

    H = hamiltonian(x, V, hbar=hbar, m=m)
    dx = x[1] - x[0]

    # H is tridiagonal: solve directly for the k lowest pairs (sorted ascending).
    # Iterating with eigsh needs tens of thousands of matvecs on a fine grid.
    energies, vecs = eigh_tridiagonal(
        H.diagonal(), H.diagonal(1), select="i", select_range=(0, k - 1)
    )

    # Normalize so that sum |psi|^2 dx = 1.
    norms = np.sqrt(np.sum(np.abs(vecs) ** 2, axis=0) * dx)
    vecs = vecs / norms

    _fix_signs(vecs)

    return Eigenstates(x=x, energies=energies, states=vecs, dx=dx)
