# schrodinger-solver

A small, well-tested **Schrödinger equation solver** in Python. It does three
things, and tries to do them honestly:

1. **Bound states** (time-independent equation) for an *arbitrary* potential,
   via a finite-difference Hamiltonian and a tridiagonal eigensolver.
2. **Wavepacket dynamics** (time-dependent equation) via the **split-step
   Fourier method**, which is unitary to machine precision and conserves the
   norm exactly.
3. **2-D bound states**, the same finite-difference idea with the Hamiltonian
   assembled as a **Kronecker sum** so it stays sparse.

Every result is checked against a closed-form answer — infinite-square-well and
harmonic-oscillator spectra (in 1-D *and* 2-D, including the oscillator's
degeneracies), and the analytic barrier-transmission coefficient — so the tests
verify *physics*, not just that the code runs.

![Harmonic oscillator eigenstates](figures/harmonic_eigenstates.png)

---

## Why this project

Quantum mechanics problems almost never have closed-form solutions once the
potential is anything but a textbook special case. The two workhorses below —
diagonalizing a discretized Hamiltonian, and propagating a state with operator
splitting — are exactly how you attack the general case numerically. This repo
implements both from scratch (NumPy/SciPy only), extends the first to 2-D via a
Kronecker-sum Hamiltonian, validates everything against closed forms, and
visualizes the results.

## Highlights

- **Arbitrary potentials.** Harmonic, finite/infinite well, rectangular
  barrier, quartic double well, linear field — or pass your own `V(x)`.
- **Sparse and fast.** The Hamiltonian is assembled as a sparse tridiagonal
  matrix; only the lowest-lying states are computed, directly, with LAPACK
  (`scipy.linalg.eigh_tridiagonal`).
- **Two dimensions, too.** The 2-D Hamiltonian is a Kronecker sum
  `H = Hx ⊗ I + I ⊗ Hy` (plus any `V(x, y)` on the diagonal), so it stays sparse
  and shift-invert Lanczos (`scipy.sparse.linalg.eigsh`) returns the lowest states.
- **Unitary time evolution.** Strang-split FFT propagator; norm conserved to
  ~10⁻¹⁰ over thousands of steps.
- **Validated.** 24 `pytest` tests compare against analytic spectra,
  degeneracies, and transmission coefficients.

## Results

### Spectra match theory to ~10⁻⁶

Running `examples/eigenstates_demo.py`:

| system | level | numerical | analytic | rel. error |
|---|---|---|---|---|
| infinite square well | n=1 | 4.924937 | 4.924938 | 2×10⁻⁷ |
| infinite square well | n=3 | 44.324356 | 44.324438 | 2×10⁻⁶ |
| harmonic oscillator | n=0 | 0.499998 | 0.500000 | 4×10⁻⁶ |
| harmonic oscillator | n=5 | 5.499878 | 5.500000 | 2×10⁻⁵ |

The **quartic double well** `V(x) = x⁴ − 8x²` reproduces the hallmark
near-degenerate ground-state doublet (symmetric/antisymmetric tunneling pair):
`E₀ = −13.237609`, `E₁ = −13.237593`, a splitting of `1.6×10⁻⁵` — five orders of
magnitude below the gap to the next level.

![Double-well eigenstates](figures/double_well.png)

### Tunneling matches the plane-wave coefficient

Running `examples/tunneling_demo.py` sends a Gaussian wavepacket
(mean energy `E₀ = 2.0`) at a barrier of height `V₀ = 3.0` — squarely in the
tunneling regime:

```
transmitted probability (wavepacket): 0.1806
plane-wave transmission T(E0):        0.1918
norm conserved:                       1.0000000000
```

The two agree to within the wavepacket's finite energy spread. You can watch the
incident packet split into a reflected part (interfering with itself on the
left) and a transmitted part that leaks through the barrier:

![Wavepacket tunneling](figures/tunneling.png)

`examples/tunneling_animation.py` renders the same run as a GIF
(`figures/tunneling.gif`) — the reflected lobe builds up its interference
fringes while the transmitted lobe pulls away to the right:

![Wavepacket tunneling animation](figures/tunneling.gif)

## 2-D bound states

The 2-D solver (`schrodinger/tise2d.py`) reuses the 1-D three-point stencil and
couples the two axes with a **Kronecker sum**. On the flattened grid the kinetic
operator is

```
T = Tx ⊗ I_y + I_x ⊗ Ty
```

and the potential `V(x, y)` goes on the diagonal — so *separable* potentials and
*arbitrary* callables are handled the same way, and the matrix stays sparse. The
lowest eigenpairs come from `eigsh` in shift-invert mode; eigenvectors reshape back to
`(Nx, Ny)` for plotting.

The validation mirrors the 1-D case. The **rectangular box** reproduces
`E(nx,ny) = (ħ²π²/2m)(nx²/Lx² + ny²/Ly²)` to ~10⁻⁴, and the **isotropic
oscillator** reproduces `E = ħω(nx+ny+1)` with the right degeneracies — the
lowest levels come out as `1, 2, 2, 3, 3, 3`, the `(n+1)`-fold manifolds split
only by grid error (~10⁻³, far below the unit gap). A non-separable *coupled*
oscillator `V = ½(x²+y²) + λxy` matches its normal-mode spectrum too, exercising
the arbitrary-`V(x, y)` path.

![2-D harmonic oscillator eigenstates](figures/eigenstates_2d.png)

The ground state is a Gaussian; the `n=1` doublet and `n=2` triplet are the
degenerate manifolds (the eigensolver picks an arbitrary orthonormal basis
within each, so individual states may appear rotated).

### Second-order convergence

The three-point stencil is `O(dx²)`, and the eigenvalues bear that out.
`examples/convergence_demo.py` refines the grid on a fixed domain and plots the
error against `dx`: straight lines of slope ≈ 2 on log-log axes, for the 1-D
oscillator (ground and excited levels) and for the 2-D solver — the Kronecker
sum inherits the same rate.

![Finite-difference convergence](figures/convergence.png)

## Quickstart

```bash
pip install -r requirements.txt        # numpy, scipy, matplotlib, pytest
# (optional) install as a package:  pip install -e .

python -m pytest -q                       # run the 24 validation tests
python examples/eigenstates_demo.py       # 1-D spectra + figures
python examples/tunneling_demo.py         # tunneling + figure
python examples/eigenstates_2d_demo.py    # 2-D spectra + figure
python examples/tunneling_animation.py    # tunneling GIF
python examples/convergence_demo.py       # grid-refinement study + figure
```

### Use it

```python
from schrodinger import build_grid, solve, potentials

x, _ = build_grid(-10, 10, 2000)
states = solve(x, potentials.harmonic(omega=1.0), k=5)
print(states.energies)        # [0.5, 1.5, 2.5, 3.5, 4.5]

# Time-dependent: a wavepacket in any potential
from schrodinger import SplitStepSolver, gaussian_wavepacket
solver = SplitStepSolver(x, potentials.harmonic(omega=1.0))
psi0 = gaussian_wavepacket(x, x0=-3, k0=0, sigma=1.0)
times, frames = solver.evolve(psi0, dt=0.01, steps=500, save_every=50)

# 2-D: lowest states of the isotropic oscillator on a grid
from schrodinger import build_grid_2d, solve_2d
x2, y2, dx, dy = build_grid_2d(-7, 7, 121, -7, 7, 121)
states2d = solve_2d(x2, y2, potentials.harmonic_2d(omega=1.0), k=6)
print(states2d.energies)          # ~[1, 2, 2, 3, 3, 3]
psi0 = states2d.wavefunction(0)   # ground state on the (Nx, Ny) grid
```

## How it works

**Time-independent.** Discretize `x` on a uniform grid and approximate the
kinetic operator with the three-point second-derivative stencil. The
Hamiltonian becomes a symmetric tridiagonal matrix
`H = -ħ²/(2m) D² + diag(V(xᵢ))`; its lowest eigenpairs are the bound-state
energies and wavefunctions. Dirichlet boundary conditions put the walls one
grid step beyond the domain, so the effective box width is `(N+1)·dx` — a detail
the infinite-square-well test accounts for.

**Two dimensions.** Flatten the `Nx × Ny` grid (C-order, `ψ[i,j] → i·Ny + j`).
Because the Laplacian separates, the kinetic operator is the Kronecker sum
`Tx ⊗ I_y + I_x ⊗ Ty` of the two 1-D stencils — a sparse `(NxNy)²` matrix you
never form densely. Add `V(xᵢ, yⱼ)` on the diagonal and hand the result to
`eigsh`, shifted to `min V` and inverted: every eigenvalue lies above that shift,
so the lowest states converge in a few iterations. For a separable `V` the diagonal factors too, recovering the tidy
`H = Hx ⊗ I + I ⊗ Hy`.

**Time-dependent.** Split the evolution operator symmetrically:

```
ψ(t+dt) = e^{-iV dt/2ħ} · F⁻¹ e^{-iħk² dt/2m} F · e^{-iV dt/2ħ} ψ(t)
```

The potential half-steps are diagonal in position space; the kinetic full-step
is diagonal in momentum space (hence the FFTs). Each factor is a pure phase, so
the scheme is exactly unitary and second-order accurate in `dt`.

## Project layout

```
schrodinger/
  potentials.py   # V(x) and V(x,y) factories: harmonic, well, barrier, ...
  tise.py         # 1-D finite-difference Hamiltonian + tridiagonal eigensolver
  tise2d.py       # 2-D Hamiltonian as a Kronecker sum + sparse eigensolver
  tdse.py         # split-step Fourier propagator + diagnostics
  analytic.py     # closed-form references for validation
  plotting.py     # figure helpers (headless-safe), 1-D lines and 2-D heatmaps
examples/         # runnable demos that produce the figures above
tests/            # 24 pytest checks against analytic results
```

## References

- D. J. Griffiths, *Introduction to Quantum Mechanics* — square-well/QHO spectra,
  barrier transmission.
- J. J. Sakurai, *Modern Quantum Mechanics*.
- Feit, Fleck & Steiger (1982), *Solution of the Schrödinger equation by a
  spectral method* — the split-step Fourier propagator.

## License

MIT — see [LICENSE](LICENSE).
