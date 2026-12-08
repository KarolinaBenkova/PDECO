# PDECO

Python code accompanying the PhD thesis *Optimal Control Problems in Mathematical
Biology* (Karolina Benková, Maxwell Institute Graduate School, Heriot-Watt
University and University of Edinburgh).

The package implements finite element solvers for PDE-constrained optimization
(PDECO) problems, including:

- optimality systems for Poisson, heat and nonlinear reaction–diffusion
  constraints, solved with projected gradient descent or all-at-once with
  preconditioned Krylov methods (MINRES, Chebyshev semi-iteration, algebraic
  multigrid);
- a finite element flux-corrected transport (FEM–FCT) scheme with linearized
  fluxes for advection-dominated equations;
- FCT–PGD solvers for parameter identification in advection–diffusion,
  nonlinear advection–reaction–diffusion and chemotaxis models.

The code for the Schnakenberg problem (Chapter 5 of the thesis, Störmer–Verlet
all-at-once solver) accompanies the corresponding publication and is in a
separate repository:
[KarolinaBenkova/PDECO-schnak](https://github.com/KarolinaBenkova/PDECO-schnak).

## Installation

The code uses the legacy FEniCS library (DOLFIN 2019.1), which requires
Python 3.8. The easiest way to install everything is with conda:

```bash
conda env create -f environment.yml
conda activate pdeco
```

This installs FEniCS and the other dependencies, and installs this package in
editable mode (`pip install -e .`), so that the modules in `src/` can be
imported from any script.

## Repository structure

```
src/                     reusable modules, one subpackage per problem
  shared/                assembly, norms, iterative solvers, optimization, plotting
  fct/                   FEM–FCT algorithm (low-order scheme, Zalesak limiter)
  poisson/, heat/, nonlinear/, schnakenberg/   PDECO examples of Chapters 4–5
  advection/, chemotaxis/                       advection-dominated problems of Chapter 7
scripts/                 scripts that reproduce the thesis examples
  examples/              introductory examples (Chapters 3–4)
  vignettes/             Vignettes 1–3 (Chapter 4)
  FCT/                   FCT–PGD parameter identification (Chapter 7)
  HPC_scripts/           command-line versions of the above for batch runs on a cluster
```

Data and outputs are written to `data/` and `outputs/`, which are not tracked
by git; all target data used in the thesis can be regenerated with the scripts
below.

## Reproducing the thesis examples

Run the scripts from the repository root, e.g.
`python scripts/vignettes/run_poisson.py`. Parameters are set at the top of
each script (or via command-line arguments in `HPC_scripts/`).

| Thesis | Script |
|---|---|
| Ch. 3, solid body rotation with and without FCT | `scripts/examples/run_FCT_advection_SBR.py` (high resolution: `HPC_scripts/run_FCT_advection_SBR_HPC.py`, plotted with `HPC_scripts/plot_FCT_advection_SBR_HPC.py`) |
| Ch. 4, projected gradient descent for the Poisson problem | `scripts/examples/run_poisson_projectedGD.py` |
| Ch. 4, Vignette 1 (Poisson) | `scripts/vignettes/run_poisson.py` |
| Ch. 4, Vignette 2 (heat equation, all-time and final-time) | `scripts/vignettes/run_heat_AT.py`, `scripts/vignettes/run_heat_FT.py` |
| Ch. 4, Vignette 3 (nonlinear problem) and eigenvalue plot | `scripts/vignettes/run_nonlinear.py`, `scripts/vignettes/plot_nonlinear_spectrum.py` |
| Ch. 5, Schnakenberg problem | see [PDECO-schnak](https://github.com/KarolinaBenkova/PDECO-schnak) |
| Ch. 7, linear advection–diffusion with exact solution | `scripts/FCT/run_FCT_advection_exact.py` |
| Ch. 7, nonlinear advection–reaction–diffusion | `scripts/FCT/run_FCT_nonlinear.py` (generates its own target data) |
| Ch. 7, chemotaxis | `scripts/FCT/generate_chemotaxis_target.py` (target data), then `scripts/FCT/run_FCT_chtxs.py`; HPC runs are plotted with `scripts/FCT/plot_FCT_chtxs_HPC_results.py` |
| Ch. 7, quadrature sensitivity test | `scripts/FCT/quadrature_test_chemotaxis.py` |

## Citation

If you use this code, please cite the thesis. For the Schnakenberg solver,
please cite:

K. Benková, J. W. Pearson, M. Ptashnyk, *Fast numerical solvers for parameter
identification problems in mathematical biology*, J. Sci. Comput. (2025),
doi:10.1007/s10915-025-03170-y.

## Licence

See `LICENSE`.
