"""
Quadrature sensitivity test for the chemotaxis state solver (examiner item M26).

Solves the chemotaxis state system exactly as in generate_chemotaxis_target.py
(same mesh, time step, parameters, initial condition and true control), but
with a FIXED quadrature degree q for all integrals, and compares the results
for several q. Nothing in the repository is modified: the quadrature degree is
set by replacing dolfin's default measure `dx` for the duration of this script
only, and all output goes to a separate folder under data/.

The default FEniCS estimate for the A_u integral (exp(-eta*u) with P1 data) is
degree 4, so q = 4 should reproduce the current results; higher q (8, 12) show
whether the results change. All other integrals in the state solver are
polynomials of degree <= 3, so they are computed exactly for every q >= 3.

Also reports d = max over elements and time steps of eta*(max u - min u) on an
element, which controls the quadrature error of the exponential term.

Run from the repository like the other scripts, e.g.
    python scripts/FCT/quadrature_test_chemotaxis.py
"""
from pathlib import Path
import time

import dolfin as df
import numpy as np

from chemotaxis.parameters import get_parameters as get_chtxs_sys_params
from chemotaxis.solver import chtxs_sys_IC, solve_chtxs_system
from fct.algorithm import find_node_neighbours

# ---------------------------- Test settings ---------------------------------
Q_DEGREES = [4, 8, 12]   # quadrature degrees to compare (4 = current default for A_u)
T = 1.0                  # shorter than the target generation (T = 5) to save time

# ------------------- Same setup as generate_chemotaxis_target.py ------------
a1, a2 = 0, 1
dx_h = 0.025
intervals = round((a2 - a1) / dx_h)
dt = 0.001
num_steps = round(T / dt)

delta, Dm, Df, chi, true_control, eta = get_chtxs_sys_params()
rescaling = 1 / 10
true_control *= rescaling

script_dir = Path(__file__).resolve().parent
repo_dir = script_dir.parent.parent
out_dir = repo_dir / "data" / f"quadrature_test_dx{dx_h}_dt{dt}_T{T:g}"
out_dir.mkdir(parents=True, exist_ok=True)

mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
vertex_to_dof = df.vertex_to_dof_map(V)
mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertex_to_dof)

u0, v0 = chtxs_sys_IC(a1, a2, dx_h, nodes, vertex_to_dof)
vec_length = (num_steps + 1) * nodes
control = true_control * np.ones(vec_length)

# Mass matrix for discrete L2 norms (dof ordering)
M = df.assemble(df.TrialFunction(V) * df.TestFunction(V) * df.dx).array()
cell_dofs = vertex_to_dof[mesh.cells()]   # (n_cells, 3) dof indices per triangle


def l2(vec):
    return float(np.sqrt(vec @ (M @ vec)))


default_dx = df.dx
results = {}
for q in Q_DEGREES:
    # Fixed quadrature degree for every integral assembled by the solver
    df.dx = df.Measure("dx", metadata={"quadrature_degree": q})
    u = np.zeros(vec_length)
    v = np.zeros(vec_length)
    u[:nodes] = u0
    v[:nodes] = v0
    t0 = time.time()
    u, v = solve_chtxs_system(control, u, v, V, nodes, num_steps, dt,
                              dof_neighbors, rescaling=rescaling)
    elapsed = time.time() - t0
    df.dx = default_dx

    U = u.reshape(num_steps + 1, nodes)
    Vv = v.reshape(num_steps + 1, nodes)
    osc = U[:, cell_dofs].max(axis=2) - U[:, cell_dofs].min(axis=2)  # (steps, cells)
    d_max = eta * float(osc.max())

    np.save(out_dir / f"u_T_q{q}.npy", U[-1])
    np.save(out_dir / f"v_T_q{q}.npy", Vv[-1])
    np.save(out_dir / f"u_every100_q{q}.npy", U[::100])
    np.save(out_dir / f"v_every100_q{q}.npy", Vv[::100])
    results[q] = dict(U=U, V=Vv, time=elapsed, d_max=d_max,
                      u_max=float(U.max()), u_min=float(U.min()))
    print(f"q={q}: {elapsed:.1f} s, max eta*osc(u) per element = {d_max:.3g}, "
          f"u in [{U.min():.3g}, {U.max():.3g}]")

# ---------------------------- Comparison ------------------------------------
q_ref = max(Q_DEGREES)
lines = [f"Quadrature test, dx={dx_h}, dt={dt}, T={T}, eta={eta}, reference q={q_ref}",
         f"max over elements/time of eta*(max u - min u): "
         + ", ".join(f"q={q}: {results[q]['d_max']:.3g}" for q in Q_DEGREES)]
for q in Q_DEGREES:
    if q == q_ref:
        continue
    Ur, Vr = results[q_ref]["U"], results[q_ref]["V"]
    Uq, Vq = results[q]["U"], results[q]["V"]
    rel_u_T = l2(Uq[-1] - Ur[-1]) / l2(Ur[-1])
    rel_v_T = l2(Vq[-1] - Vr[-1]) / l2(Vr[-1])
    rel_u_all = max(l2(Uq[n] - Ur[n]) / l2(Ur[n]) for n in range(num_steps + 1))
    rel_v_all = max(l2(Vq[n] - Vr[n]) / l2(Vr[n]) for n in range(num_steps + 1))
    lines.append(f"q={q} vs q={q_ref}: rel. L2 diff at T: u {rel_u_T:.2e}, v {rel_v_T:.2e}; "
                 f"max over all t: u {rel_u_all:.2e}, v {rel_v_all:.2e}")
lines.append("Run times [s]: " + ", ".join(f"q={q}: {results[q]['time']:.1f}" for q in Q_DEGREES))

summary = "\n".join(lines)
print("\n" + summary)
(out_dir / "summary.txt").write_text(summary + "\n")
print(f"\nSaved results to {out_dir}")
