"""Time-independent Schrödinger equation in 2-D via finite differences.

We discretize

    H = -hbar^2 / (2 m) (d^2/dx^2 + d^2/dy^2) + V(x, y)

on a uniform ``Nx x Ny`` grid with the same three-point stencil and Dirichlet
boundary conditions as the 1-D solver (see :mod:`schrodinger.tise`), and find
the lowest-lying eigenpairs with a sparse symmetric eigensolver.

Kronecker-sum structure
-----------------------
The 2-D *kinetic* operator separates, so on the flattened grid it is the
Kronecker sum of the two 1-D kinetic matrices,

    T = Tx (x) I_y + I_x (x) Ty,

where ``(x)`` is the Kronecker product (:func:`kron_sum`). Flattening is C-order
(``psi[i, j]`` -> index ``i * Ny + j``) with ``Tx`` acting on the x-index and
``Ty`` on the y-index. The potential is added on the diagonal as ``V(x_i, y_j)``,
which handles *arbitrary* ``V(x, y)``. For a separable potential
``V = Vx(x) + Vy(y)`` that diagonal is itself ``diag(Vx) (x) I + I (x) diag(Vy)``,
so the whole Hamiltonian collapses to the Kronecker sum of the two full 1-D
Hamiltonians ``H = Hx (x) I + I (x) Hy`` -- the headline identity for this module.

Eigenvectors come back flat; reshape to ``(Nx, Ny)`` (see
:meth:`Eigenstates2D.wavefunction`) for plotting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from .tise import _fix_signs, build_grid, hamiltonian


@dataclass
class Eigenstates2D:
    """Result of :func:`solve_2d`.

    Attributes
    ----------
    x, y : grid points along each axis, shapes ``(Nx,)`` and ``(Ny,)``
    energies : ascending eigenvalues, shape ``(k,)``
    states : columns are *flattened* wavefunctions, shape ``(Nx*Ny, k)``,
        normalized so that ``sum |psi|^2 dx dy = 1``
    dx, dy : grid spacings
    """

    x: np.ndarray
    y: np.ndarray
    energies: np.ndarray
    states: np.ndarray
    dx: float
    dy: float

    def __len__(self) -> int:
        return len(self.energies)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """The 2-D grid shape ``(Nx, Ny)``."""
        return (len(self.x), len(self.y))

    def wavefunction(self, n: int) -> np.ndarray:
        """The n-th eigenfunction reshaped to the 2-D grid, ``psi_n[i, j]``."""
        return self.states[:, n].reshape(self.grid_shape)

    def probability_density(self, n: int) -> np.ndarray:
        """``|psi_n(x, y)|^2`` on the 2-D grid (n = 0 is the ground state)."""
        return np.abs(self.wavefunction(n)) ** 2

    def effective_box_widths(self) -> tuple[float, float]:
        """Effective box widths ``((Nx+1) dx, (Ny+1) dy)`` implied by the grid.

        The Dirichlet zeros sit one grid step beyond each edge, exactly as in
        the 1-D solver, so this is what the 2-D infinite-well test compares to.
        """
        return (len(self.x) + 1) * self.dx, (len(self.y) + 1) * self.dy


def build_grid_2d(x_min: float, x_max: float, Nx: int, y_min: float, y_max: float, Ny: int):
    """Return uniform grids ``x, y`` and their spacings ``dx, dy``.

    A thin convenience wrapper around :func:`schrodinger.tise.build_grid` for
    each axis.
    """
    x, dx = build_grid(x_min, x_max, Nx)
    y, dy = build_grid(y_min, y_max, Ny)
    return x, y, dx, dy


def kron_sum(A: sparse.spmatrix, B: sparse.spmatrix) -> sparse.csr_matrix:
    """Kronecker sum ``A (x) I_b + I_a (x) B`` of two square sparse operators."""
    na = A.shape[0]
    nb = B.shape[0]
    Ia = sparse.identity(na, format="csr")
    Ib = sparse.identity(nb, format="csr")
    return (sparse.kron(A, Ib) + sparse.kron(Ia, B)).tocsr()


def hamiltonian_2d(x: np.ndarray, y: np.ndarray, V, hbar: float = 1.0, m: float = 1.0) -> sparse.csr_matrix:
    """Build the sparse 2-D finite-difference Hamiltonian (Dirichlet BCs).

    The kinetic energy is assembled as a Kronecker sum of the two 1-D kinetic
    matrices; the potential is evaluated on the meshgrid (``indexing="ij"``) and
    added on the diagonal. ``V`` may be a callable ``V(X, Y)`` of the meshgrid
    arrays or a precomputed ``(Nx, Ny)`` array of on-grid values.
    """
    # Reuse the validated 1-D stencil with a zero potential to get pure kinetic
    # operators, then couple the axes with the Kronecker sum.
    zero = lambda a: np.zeros_like(a, dtype=float)  # noqa: E731
    Tx = hamiltonian(x, zero, hbar=hbar, m=m)
    Ty = hamiltonian(y, zero, hbar=hbar, m=m)
    H = kron_sum(Tx, Ty)

    X, Y = np.meshgrid(x, y, indexing="ij")
    Vxy = V(X, Y) if callable(V) else np.asarray(V, dtype=float)
    H = H + sparse.diags(np.ravel(Vxy))
    return H.tocsr()


def solve_2d(x: np.ndarray, y: np.ndarray, V, k: int = 6, hbar: float = 1.0, m: float = 1.0) -> Eigenstates2D:
    """Find the ``k`` lowest eigenstates of the 2-D ``H`` for potential ``V``.

    Returns an :class:`Eigenstates2D` with energies sorted ascending and
    flattened wavefunctions normalized (``sum |psi|^2 dx dy = 1``) and sign-fixed
    (largest lobe positive) so plots and tests are reproducible.

    Note that within a degenerate level the eigensolver returns an arbitrary
    orthonormal basis (the same one on every run, thanks to a fixed starting
    vector), so individual degenerate states may appear rotated -- the
    energies and the spanned subspace are what is physical.
    """
    Nx, Ny = len(x), len(y)
    if k >= Nx * Ny:
        raise ValueError("k must be smaller than the number of grid points Nx*Ny")

    H = hamiltonian_2d(x, y, V, hbar=hbar, m=m)
    dx, dy = x[1] - x[0], y[1] - y[0]

    # Shift-invert about min(V). The kinetic operator is positive definite, so the
    # whole spectrum lies above that shift: the eigenvalues nearest to it ('LM' of
    # the inverse) are exactly the lowest ones, and H - sigma is never singular.
    # This converges in a few iterations where plain 'SA' can stall. The fixed
    # random start vector makes repeated calls return identical states.
    X, Y = np.meshgrid(x, y, indexing="ij")
    sigma = float(np.min(V(X, Y) if callable(V) else V))
    v0 = np.random.default_rng(0).standard_normal(Nx * Ny)
    energies, vecs = eigsh(H.tocsc(), k=k, sigma=sigma, which="LM", v0=v0)
    order = np.argsort(energies)
    energies, vecs = energies[order], vecs[:, order]

    # Normalize so that sum |psi|^2 dx dy = 1.
    norms = np.sqrt(np.sum(np.abs(vecs) ** 2, axis=0) * dx * dy)
    vecs = vecs / norms

    _fix_signs(vecs)

    return Eigenstates2D(x=x, y=y, energies=energies, states=vecs, dx=dx, dy=dy)
