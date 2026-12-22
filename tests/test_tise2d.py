"""The 2-D time-independent solver is checked against closed-form spectra:
the rectangular-box and isotropic-oscillator energies, including the
oscillator's (n+1)-fold degeneracy."""

import numpy as np
import pytest

from schrodinger import analytic, build_grid_2d, potentials, solve, solve_2d


def test_box_2d_energies():
    """Rectangular box: E(nx,ny) = (pi^2/2)(nx^2/Lx^2 + ny^2/Ly^2).

    Use Lx != Ly so the test exercises the asymmetric Kronecker sum, not just a
    square. Effective widths are (N+1)*dx per axis, as in the 1-D solver.
    """
    x, y, dx, dy = build_grid_2d(0.0, 1.0, 80, 0.0, 1.5, 118)
    states = solve_2d(x, y, potentials.box_2d(), k=6)

    Lx, Ly = states.effective_box_widths()
    pairs = [(nx, ny) for nx in range(1, 5) for ny in range(1, 5)]
    expected = np.sort([analytic.isw_energies_2d(nx, ny, Lx, Ly) for nx, ny in pairs])[:6]

    assert np.allclose(states.energies, expected, rtol=2e-3)


def test_harmonic_2d_energies_and_degeneracy():
    """Isotropic 2-D QHO: E = omega (nx+ny+1), with (n+1)-fold degeneracy.

    The lowest six levels are therefore [1, 2, 2, 3, 3, 3]*omega: the ground
    state, a doublet, and a triplet.
    """
    omega = 1.0
    x, y, dx, dy = build_grid_2d(-7.0, 7.0, 101, -7.0, 7.0, 101)
    states = solve_2d(x, y, potentials.harmonic_2d(omega=omega), k=6)

    expected = omega * np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0])
    assert np.allclose(states.energies, expected, rtol=1e-2)

    # Compare against the analytic helper on the (nx, ny) that realize each level.
    analytic_levels = np.sort(
        [analytic.qho_energies_2d(nx, ny, omega=omega) for nx in range(3) for ny in range(3)]
    )[:6]
    assert np.allclose(states.energies, analytic_levels, rtol=1e-2)

    # Degeneracy: the n=1 doublet and n=2 triplet are split only by grid error,
    # which is tiny next to the unit gap between levels.
    doublet_spread = states.energies[2] - states.energies[1]
    triplet_spread = states.energies[5] - states.energies[3]
    assert doublet_spread < 0.02
    assert triplet_spread < 0.02


def test_harmonic_2d_ground_state_is_gaussian():
    """The isotropic QHO ground state is exp(-(x^2+y^2)/2) for omega=m=1."""
    x, y, dx, dy = build_grid_2d(-7.0, 7.0, 101, -7.0, 7.0, 101)
    states = solve_2d(x, y, potentials.harmonic_2d(omega=1.0), k=1)

    X, Y = np.meshgrid(x, y, indexing="ij")
    gaussian = np.exp(-(X**2 + Y**2) / 2.0)
    gaussian /= np.sqrt(np.sum(gaussian**2) * dx * dy)

    # Compare densities to be insensitive to an overall sign.
    assert np.allclose(states.probability_density(0), gaussian**2, atol=2e-3)


def test_coupled_oscillator_matches_normal_modes():
    """A non-separable V(x,y) = 1/2(x^2+y^2) + lam*x*y validates arbitrary callables.

    Rotating to normal coordinates gives two decoupled oscillators with
    frequencies omega_+- = sqrt(1 +- lam), so the spectrum is
    E = (n+ + 1/2) omega_+ + (n- + 1/2) omega_-.
    """
    lam = 0.5
    wp, wm = np.sqrt(1.0 + lam), np.sqrt(1.0 - lam)

    def V(X, Y):
        return 0.5 * (X**2 + Y**2) + lam * X * Y

    x, y, dx, dy = build_grid_2d(-8.0, 8.0, 101, -8.0, 8.0, 101)
    states = solve_2d(x, y, V, k=6)

    levels = np.sort(
        [(np_ + 0.5) * wp + (nm + 0.5) * wm for np_ in range(4) for nm in range(4)]
    )[:6]
    assert np.allclose(states.energies, levels, rtol=1e-2)


def test_eigenstates_2d_are_orthonormal():
    """Numerical 2-D eigenstates are orthonormal under the trapezoid inner product."""
    x, y, dx, dy = build_grid_2d(-7.0, 7.0, 61, -7.0, 7.0, 61)
    states = solve_2d(x, y, potentials.harmonic_2d(), k=5)

    overlap = states.states.T @ states.states * dx * dy
    assert np.allclose(overlap, np.eye(len(states)), atol=1e-9)


def test_wavefunction_reshape_is_consistent():
    """wavefunction(n) reshapes the flat column to (Nx, Ny) without reordering."""
    x, y, dx, dy = build_grid_2d(-6.0, 6.0, 41, -6.0, 6.0, 51)
    states = solve_2d(x, y, potentials.harmonic_2d(), k=3)

    assert states.grid_shape == (41, 51)
    psi = states.wavefunction(1)
    assert psi.shape == (41, 51)
    assert np.array_equal(psi.ravel(), states.states[:, 1])


def test_separable_potential_helper():
    """separable(Vx, Vy) reproduces an anisotropic oscillator E = wx(nx+1/2)+wy(ny+1/2)."""
    wx, wy = 1.0, 2.0
    V = potentials.separable(potentials.harmonic(omega=wx), potentials.harmonic(omega=wy))
    x, y, dx, dy = build_grid_2d(-8.0, 8.0, 101, -7.0, 7.0, 101)
    states = solve_2d(x, y, V, k=4)

    levels = np.sort(
        [wx * (nx + 0.5) + wy * (ny + 0.5) for nx in range(4) for ny in range(4)]
    )[:4]
    assert np.allclose(states.energies, levels, rtol=1e-2)


def test_k_must_be_smaller_than_grid():
    x, y, _, _ = build_grid_2d(0.0, 1.0, 5, 0.0, 1.0, 5)
    with pytest.raises(ValueError):
        solve_2d(x, y, potentials.box_2d(), k=25)


def test_2d_double_well_converges_and_is_reproducible():
    """Stiff potential on which a plain 'SA' Lanczos iteration fails to converge.

    V is separable, so the exact grid spectrum is all sums of 1-D energies.
    """
    V1 = potentials.double_well(a=1.0, b=8.0)
    x, y, _, _ = build_grid_2d(-6.0, 6.0, 31, -6.0, 6.0, 31)
    V = potentials.separable(V1, V1)
    states = solve_2d(x, y, V, k=4)

    e1 = solve(x, V1, k=30).energies
    expected = np.sort(np.add.outer(e1, e1).ravel())[:4]
    assert np.allclose(states.energies, expected, rtol=1e-10)
    assert np.array_equal(states.states, solve_2d(x, y, V, k=4).states)
