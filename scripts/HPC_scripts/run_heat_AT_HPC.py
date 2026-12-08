from pathlib import Path
import argparse
import json
import sys
import time

import dolfin as df
import numpy as np
from scipy.sparse import block_diag, csr_matrix, hstack, identity, vstack
from scipy.sparse.linalg import spsolve

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
sys.path.insert(0, str(project_dir / "src"))

from shared.assembly import assemble_sparse_lil
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from shared.norms import l2_norm_sq_q, l2_norm_sq_omega

# ---------------------------------------------------------------------------
# PDE-constrained optimization problem for the heat equation (Neumann BC)
# HPC-friendly all-time version:
# - no plotting
# - single-run CLI interface
# - uses scipy.sparse.linalg.spsolve, so run only moderately sized vignettes
# - saves vectors, errors, costs, and metadata for post-processing
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Run the all-time heat benchmark on HPC.")
    parser.add_argument("--dx", type=float, default=0.05, help="Spatial mesh size.")
    parser.add_argument("--T", type=float, default=0.1, help="Final time.")
    parser.add_argument("--beta", type=float, default=0.1, help="Regularization parameter.")
    parser.add_argument("--a1", type=float, default=0.0, help="Left domain endpoint.")
    parser.add_argument("--a2", type=float, default=1.0, help="Right domain endpoint.")
    return parser.parse_args()


def uex(t, X, Y):
    return np.exp(t) * np.cos(np.pi * X) * np.cos(np.pi * Y)


def pex(t, X, Y, T, beta):
    return beta * (np.exp(t) - np.exp(T)) * 2 * np.pi**2 * np.cos(np.pi * X) * np.cos(np.pi * Y)


def uhat_ex(t, X, Y, T, beta):
    phi = np.cos(np.pi * X) * np.cos(np.pi * Y)
    rhs = beta * 2 * np.pi**2 * (2 * np.pi**2 * (np.exp(t) - np.exp(T)) - np.exp(t))
    return (np.exp(t) + rhs) * phi


def build_system_alltime(num_steps, dt, beta, nodes, M, K):
    state_diag_blocks = []
    control_blocks = []
    for _ in range(num_steps):
        state_diag_blocks.append(M + dt * K)
        control_blocks.append(dt / beta * M)

    block11 = block_diag(control_blocks)
    block12 = block_diag(state_diag_blocks)
    subdiag_blocks = [-M for _ in range(num_steps - 1)]
    subdiag_submatrix = block_diag(subdiag_blocks)
    z_top = csr_matrix((nodes, num_steps * nodes))
    z_side = csr_matrix(((num_steps - 1) * nodes, nodes))
    state_subdiag = vstack([z_top, hstack([subdiag_submatrix, z_side])])
    block12 += state_subdiag

    adj_diag_blocks = [M + dt * K for _ in range(num_steps - 1)] + [identity(nodes, format="csr")]
    block21 = block_diag(adj_diag_blocks)
    adj_supdiag = vstack([hstack([z_side, subdiag_submatrix]), z_top])
    block21 += adj_supdiag

    tracking_blocks = [-dt * M for _ in range(num_steps - 1)] + [csr_matrix((nodes, nodes))]
    block22 = block_diag(tracking_blocks)

    return vstack([hstack([block11, block12]), hstack([block21, block22])]).tocsr()


def save_hpc_outputs(run_out_dir, params, summary, arrays):
    np.save(run_out_dir / "parameters.npy", params, allow_pickle=True)
    np.save(run_out_dir / "summary.npy", summary, allow_pickle=True)
    for name, array in arrays.items():
        np.save(run_out_dir / "{}.npy".format(name), array)


args = parse_args()

a1 = args.a1
a2 = args.a2
deltax = args.dx
beta = args.beta
T = args.T
dt = 2 * deltax**2
num_steps = round(T / dt)
intervals_line = round((a2 - a1) / deltax)

out_dir = project_dir / "outputs" / "vignette2_heat_AT_hpc"
out_dir.mkdir(parents=True, exist_ok=True)

run_name = "alltime_dx{:g}_dt{:g}_T{:g}_beta{:g}".format(deltax, dt, T, beta).replace(".", "p")
run_out_dir = out_dir / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)

wall_start = time.perf_counter()

mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
sqnodes = int(round(np.sqrt(nodes)))
vertex_to_dof = df.vertex_to_dof_map(V)

u = df.TrialFunction(V)
v = df.TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X, Y)

K = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
M = assemble_sparse_lil(u * v * df.dx)
system_matrix = build_system_alltime(num_steps, dt, beta, nodes, M, K)

u0 = uex(0, X, Y).reshape(nodes)
u0_dof = reorder_vector_to_dof(u0, 1, nodes, vertex_to_dof)
u0_fun = df.Function(V)
u0_fun.vector().set_local(u0_dof)

f = df.Expression(
    "(exp(tm) + exp(T) * 2 * pow(pi, 2)) * cos(pi * x[0]) * cos(pi * x[1])",
    tm=0,
    T=T,
    degree=4,
)

rhs = np.zeros(2 * num_steps * nodes)
uhat = np.zeros(num_steps * nodes)
for i in range(1, num_steps + 1):
    start = (i - 1) * nodes
    end = i * nodes
    shift = num_steps * nodes
    t = i * dt

    f.tm = t
    if i == 1:
        r1 = dt * f * v * df.dx + u0_fun * v * df.dx
    else:
        r1 = dt * f * v * df.dx
    rhs[start:end] = np.asarray(df.assemble(r1))

    uhat_slice = uhat_ex(t, X, Y, T, beta).reshape(nodes)
    uhat[start:end] = uhat_slice
    if i < num_steps:
        uhat_dof_step = reorder_vector_to_dof(uhat_slice, 1, nodes, vertex_to_dof)
        rhs[shift + start : shift + end] = -dt * (M @ uhat_dof_step)

sol = spsolve(system_matrix, rhs)
p_sol = -sol[: num_steps * nodes]
u_sol = sol[num_steps * nodes :]
c_sol = p_sol / beta

time_points = np.arange(1, num_steps + 1) * dt
u_ex = np.zeros(num_steps * nodes)
p_ex = np.zeros(num_steps * nodes)
c_ex = np.zeros(num_steps * nodes)
for i, t in enumerate(time_points):
    start = i * nodes
    end = (i + 1) * nodes
    u_ex[start:end] = uex(t, X, Y).reshape(nodes)
    p_ex[start:end] = pex(t, X, Y, T, beta).reshape(nodes)
    c_ex[start:end] = p_ex[start:end] / beta

u_ex_dof = reorder_vector_to_dof(u_ex, num_steps, nodes, vertex_to_dof)
p_ex_dof = reorder_vector_to_dof(p_ex, num_steps, nodes, vertex_to_dof)
c_ex_dof = reorder_vector_to_dof(c_ex, num_steps, nodes, vertex_to_dof)
uhat_dof = reorder_vector_to_dof(uhat, num_steps, nodes, vertex_to_dof)

u_re = reorder_vector_from_dof(u_sol, num_steps, nodes, vertex_to_dof)
p_re = reorder_vector_from_dof(p_sol, num_steps, nodes, vertex_to_dof)
c_re = reorder_vector_from_dof(c_sol, num_steps, nodes, vertex_to_dof)
uhat_re = reorder_vector_from_dof(uhat_dof, num_steps, nodes, vertex_to_dof)

abs_errs_u = []
abs_errs_c = []
abs_errs_p = []
rel_errs_u = []
rel_errs_c = []
rel_errs_p = []
for i in range(num_steps):
    start = i * nodes
    end = (i + 1) * nodes
    u_err = float(np.sqrt(l2_norm_sq_omega(u_ex_dof[start:end] - u_sol[start:end], M)))
    c_err = float(np.sqrt(l2_norm_sq_omega(c_ex_dof[start:end] - c_sol[start:end], M)))
    p_err = float(np.sqrt(l2_norm_sq_omega(p_ex_dof[start:end] - p_sol[start:end], M)))
    u_norm = float(np.sqrt(l2_norm_sq_omega(u_ex_dof[start:end], M)))
    c_norm = float(np.sqrt(l2_norm_sq_omega(c_ex_dof[start:end], M)))
    p_norm = float(np.sqrt(l2_norm_sq_omega(p_ex_dof[start:end], M)))

    abs_errs_u.append(u_err)
    abs_errs_c.append(c_err)
    abs_errs_p.append(p_err)
    rel_errs_u.append(u_err / u_norm if u_norm > 0 else np.nan)
    rel_errs_c.append(c_err / c_norm if c_norm > 0 else np.nan)
    rel_errs_p.append(p_err / p_norm if p_norm > 0 else np.nan)

u_err_q = np.concatenate([np.zeros(nodes), u_ex_dof - u_sol])
c_err_q = np.concatenate([np.zeros(nodes), c_ex_dof - c_sol])
p_err_q = np.concatenate([p_ex_dof - p_sol, np.zeros(nodes)])

u_ex_q = np.concatenate([np.zeros(nodes), u_ex_dof])
c_ex_q = np.concatenate([np.zeros(nodes), c_ex_dof])
p_ex_q = np.concatenate([p_ex_dof, np.zeros(nodes)])

E_u = float(np.sqrt(l2_norm_sq_q(u_err_q, num_steps, dt, M, "right")))
E_c = float(np.sqrt(l2_norm_sq_q(c_err_q, num_steps, dt, M, "right")))
E_p = float(np.sqrt(l2_norm_sq_q(p_err_q, num_steps, dt, M, "left")))

u_ex_norm = float(np.sqrt(l2_norm_sq_q(u_ex_q, num_steps, dt, M, "right")))
c_ex_norm = float(np.sqrt(l2_norm_sq_q(c_ex_q, num_steps, dt, M, "right")))
p_ex_norm = float(np.sqrt(l2_norm_sq_q(p_ex_q, num_steps, dt, M, "left")))

RE_u = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
RE_c = E_c / c_ex_norm if c_ex_norm > 0 else np.nan
RE_p = E_p / p_ex_norm if p_ex_norm > 0 else np.nan

state_misfit_q = np.concatenate([np.zeros(nodes), u_sol - uhat_dof])
control_q = np.concatenate([np.zeros(nodes), c_sol])
cost_state = 0.5 * l2_norm_sq_q(state_misfit_q, num_steps, dt, M, "right")
cost_control = beta / 2 * l2_norm_sq_q(control_q, num_steps, dt, M, "right")
cost_functional = float(cost_state + cost_control)

wall_seconds = time.perf_counter() - wall_start
space_time_dof_3vars = int(3 * num_steps * nodes)

params = {
    "a1": a1,
    "a2": a2,
    "deltax": deltax,
    "dt": dt,
    "T": T,
    "num_steps": num_steps,
    "intervals_line": intervals_line,
    "beta": beta,
    "solver": "spsolve",
    "system_matrix_shape": list(system_matrix.shape),
    "system_matrix_nnz": int(system_matrix.nnz),
    "nodes": nodes,
    "sqnodes": sqnodes,
    "space_time_dof_3vars": space_time_dof_3vars,
}

summary = {
    "err_u": E_u,
    "err_c": E_c,
    "err_p": E_p,
    "rel_err_u": float(RE_u),
    "rel_err_c": float(RE_c),
    "rel_err_p": float(RE_p),
    "cost_state": float(cost_state),
    "cost_control": float(cost_control),
    "cost_functional": cost_functional,
    "error_norm_rules": {
        "u": "right rectangle with zero initial error slice",
        "c": "right rectangle with zero initial error slice",
        "p": "left rectangle with zero terminal error slice",
    },
    "cost_norm_rules": {
        "state_misfit": "right rectangle with zero initial misfit slice",
        "control": "right rectangle with zero initial control slice",
    },
    "finaltime_abs_err_u": float(abs_errs_u[-1]),
    "finaltime_abs_err_c": float(abs_errs_c[-1]),
    "finaltime_abs_err_p": float(abs_errs_p[-1]),
    "finaltime_rel_err_u": float(rel_errs_u[-1]),
    "finaltime_rel_err_c": float(rel_errs_c[-1]) if not np.isnan(rel_errs_c[-1]) else None,
    "finaltime_rel_err_p": float(rel_errs_p[-1]) if not np.isnan(rel_errs_p[-1]) else None,
    "wall_seconds": float(wall_seconds),
    "space_time_dof_3vars": space_time_dof_3vars,
    "linear_solver": "spsolve",
    "system_matrix_nnz": int(system_matrix.nnz),
}

arrays = {
    "u_sol": u_sol,
    "c_sol": c_sol,
    "p_sol": p_sol,
    "u_re": u_re,
    "c_re": c_re,
    "p_re": p_re,
    "u_ex": u_ex,
    "c_ex": c_ex,
    "p_ex": p_ex,
    "uhat": uhat,
    "uhat_re": uhat_re,
    "u0": u0,
    "X": X,
    "Y": Y,
    "time_points": time_points,
    "rel_errs_u": np.asarray(rel_errs_u),
    "rel_errs_c": np.asarray(rel_errs_c),
    "rel_errs_p": np.asarray(rel_errs_p),
    "abs_errs_u": np.asarray(abs_errs_u),
    "abs_errs_c": np.asarray(abs_errs_c),
    "abs_errs_p": np.asarray(abs_errs_p),
    "errors_mixed_rectangle": np.asarray([E_u, E_c, E_p, RE_u, RE_c, RE_p]),
}

save_hpc_outputs(run_out_dir, params, summary, arrays)

with open(run_out_dir / "parameters.json", "w") as f_out:
    json.dump(params, f_out, indent=2)

with open(run_out_dir / "summary.json", "w") as f_out:
    json.dump(summary, f_out, indent=2)

table_header = (
    "run_name,deltax,dt,T,num_steps,nodes,space_time_dof_3vars,"
    "u_error,c_error,p_error,rel_u,rel_c,rel_p,cost_state,cost_control,cost_total,wall_seconds\n"
)
table_row = "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
    run_name,
    deltax,
    dt,
    T,
    num_steps,
    nodes,
    space_time_dof_3vars,
    E_u,
    E_c,
    E_p,
    RE_u,
    RE_c,
    RE_p,
    cost_state,
    cost_control,
    cost_functional,
    wall_seconds,
)

with open(run_out_dir / "table_row.csv", "w") as f_out:
    f_out.write(table_header)
    f_out.write(table_row)

print("\nThe script has finished running.\n")
print("Saved outputs to {}".format(run_out_dir))
print("dx={}, dt={}, T={}, beta={}".format(deltax, dt, T, beta))
print("nodes={}, num_steps={}, 3-field space-time dof={}".format(nodes, num_steps, space_time_dof_3vars))
print("solver=spsolve, system matrix nnz={}".format(system_matrix.nnz))
print("Wall seconds: {}".format(wall_seconds))
print("\nRelative L2(Q) errors (u: right, c: right, p: left)")
print("u: {}".format(RE_u))
print("c: {}".format(RE_c))
print("p: {}".format(RE_p))
print("\nAbsolute L2(Q) errors (u: right, c: right, p: left)")
print("u: {}".format(E_u))
print("c: {}".format(E_c))
print("p: {}".format(E_p))
print("\nCost functional")
print("state term: {}".format(cost_state))
print("control term: {}".format(cost_control))
print("total: {}".format(cost_functional))
