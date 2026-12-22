"""Solve 2-D potentials and compare with the analytic spectra.

Run from the project root::

    python examples/eigenstates_2d_demo.py

Writes ``figures/eigenstates_2d.png`` and prints validation tables to stdout.
"""

import os
import sys

# Make the package importable when run as "python examples/eigenstates_2d_demo.py".
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from schrodinger import analytic, build_grid_2d, potentials, solve_2d  # noqa: E402
from schrodinger.plotting import plot_eigenstates_2d, plt  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _table(title, numeric, exact, labels):
    print(f"\n{title}")
    print(f"{'(nx,ny)':>10} {'numerical':>14} {'analytic':>14} {'rel. error':>12}")
    for lab, num, ex in zip(labels, numeric, exact, strict=True):
        rel = abs(num - ex) / abs(ex)
        print(f"{lab:>10} {num:>14.6f} {ex:>14.6f} {rel:>12.2e}")


def box_2d():
    # Rectangular box: Lx != Ly so the levels are non-degenerate and ordered.
    x, y, _, _ = build_grid_2d(0.0, 1.0, 120, 0.0, 1.5, 178)
    states = solve_2d(x, y, potentials.box_2d(), k=6)
    Lx, Ly = states.effective_box_widths()

    pairs = [(nx, ny) for nx in range(1, 5) for ny in range(1, 5)]
    energies = sorted(((analytic.isw_energies_2d(nx, ny, Lx, Ly), (nx, ny)) for nx, ny in pairs))[:6]
    exact = [e for e, _ in energies]
    labels = [str(p) for _, p in energies]
    _table("2-D box  E(nx,ny) = (pi^2/2)(nx^2/Lx^2 + ny^2/Ly^2)", states.energies, exact, labels)


def harmonic_2d():
    omega = 1.0
    x, y, _, _ = build_grid_2d(-7.0, 7.0, 141, -7.0, 7.0, 141)
    states = solve_2d(x, y, potentials.harmonic_2d(omega=omega), k=6)

    # Lowest six levels: ground (n=0), doublet (n=1), triplet (n=2).
    levels = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    exact = [analytic.qho_energies_2d(nx, ny, omega=omega) for nx, ny in levels]
    labels = [f"n={nx + ny}" for nx, ny in levels]
    _table("2-D harmonic oscillator  E = omega (nx+ny+1)", states.energies, exact, labels)
    print("  -> levels 1, 2, 2, 3, 3, 3 : the (n+1)-fold degeneracy of the 2-D QHO")

    fig, _ = plot_eigenstates_2d(
        states, n_states=6, ncols=3, title=r"2-D harmonic oscillator  $|\psi_n(x,y)|^2$"
    )
    out = os.path.join(FIG_DIR, "eigenstates_2d.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nFigure written to {os.path.normpath(out)}")


if __name__ == "__main__":
    box_2d()
    harmonic_2d()
