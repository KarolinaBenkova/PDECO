from pathlib import Path
import argparse
import json
import sys
import time

import dolfin as df
import numpy as np
import pyamg
from scipy.sparse.linalg import LinearOperator, minres, spsolve

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
sys.path.insert(0, str(project_dir / "src"))

from shared.assembly import assemble_sparse
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from shared.iterative_solvers import MinresCounter, chebyshev_semi_iter
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q


def parse_args():
    parser = argparse.ArgumentParser(description="Run the nonlinear all-at-once benchmark on HPC.")
    parser.add_argument("--dx", type=float, default=0.1 / 2 / 2 / 2 / 2, help="Spatial mesh size.")
    parser.add_argument("--T", type=float, default=0.1, help="Final time.")
    parser.add_argument("--beta", type=float, default=1e-1, help="Regularization parameter.")
    parser.add_argument("--a1", type=float, default=0.0, help="Left domain endpoint.")
    parser.add_argument("--a2", type=float, default=1.0, help="Right domain endpoint.")
    parser.add_argument("--tol-newton", type=float, default=1e-6, help="Newton stopping tolerance.")
    parser.add_argument("--tol-minres", type=float, default=1e-7, help="MINRES stopping tolerance.")
    parser.add_argument("--max-newton", type=int, default=25, help="Maximum Newton iterations.")
    return parser.parse_args()


def exact_state(t, X, Y):
    return np.exp(t) * np.cos(np.pi * X) * np.cos(np.pi * Y)


def exact_adjoint(t, X, Y, T, beta):
    phi = np.cos(np.pi * X) * np.cos(np.pi * Y)
    coeff = 2 * np.pi**2 * beta * (np.exp(t) - np.exp(T))
    return coeff * phi


def exact_target(t, X, Y, T, beta):
    phi = np.cos(np.pi * X) * np.cos(np.pi * Y)
    a = 2 * np.pi**2 * (2 * np.pi**2 - 1) * beta * (np.exp(t) - np.exp(T))
    a += np.exp(t) * (1 - 2 * np.pi**2 * beta)
    b = 2 * np.pi**2 * beta * (np.exp(t) - np.exp(T)) * np.exp(2 * t)
    return a * phi + b * phi**3


def relative_error(new, reference):
    ref_norm = np.linalg.norm(reference)
    if ref_norm == 0:
        return 0.0 if np.linalg.norm(new) == 0 else np.inf
    return np.linalg.norm(new - reference) / ref_norm


def system_matrix(B11, B12s, block_diag_12, block_diag_22, num_steps, nodes):
    n = 2 * (num_steps - 1) * nodes

    def mv(vec):
        m = n // 2
        z1 = vec[:m]
        z2 = vec[m:]
        x1 = np.zeros(m)
        x2 = np.zeros(m)
        a = nodes

        x1[:a] = B11 * z1[:a] + block_diag_12[0] * z2[:a]

        for i in range(2, num_steps):
            x1[(i - 1) * a : i * a] = (
                B11 * z1[(i - 1) * a : i * a]
                + B12s * z2[(i - 2) * a : (i - 1) * a]
                + block_diag_12[i - 1] * z2[(i - 1) * a : i * a]
            )

        for i in range(1, num_steps - 1):
            s_i = (i - 1) * a
            e_i = i * a
            x2[s_i:e_i] = (
                block_diag_12[i - 1] * z1[s_i:e_i]
                + B12s * z1[e_i : (i + 1) * a]
                + block_diag_22[i - 1] * z2[s_i:e_i]
            )

        x2[(num_steps - 2) * a :] = (
            block_diag_12[num_steps - 2] * z1[(num_steps - 2) * a :]
            + block_diag_22[num_steps - 2] * z2[(num_steps - 2) * a :]
        )
        return np.concatenate((x1, x2))

    return LinearOperator((n, n), matvec=mv, dtype=np.float64)


def preconditioner_matrix(B11, B12s, schur_solvers, num_steps, nodes):
    n = 2 * (num_steps - 1) * nodes
    B11diag = B11.diagonal()

    def mv(vec):
        m = n // 2
        z1 = vec[:m]
        z2 = vec[m:]
        x1 = np.zeros(m)
        x2 = np.zeros(m)
        y_aux = np.zeros(m)
        a = nodes

        for i in range(1, num_steps):
            x1[(i - 1) * a : i * a] = chebyshev_semi_iter(
                z1[(i - 1) * a : i * a], B11, B11diag, 20, 0.5, 2
            )

        y_aux[(num_steps - 2) * a :] = schur_solvers[-1].solve(
            z2[(num_steps - 2) * a :], tol=0.0, maxiter=6, cycle="V"
        )

        for i in reversed(range(1, num_steps - 1)):
            rhs = z2[(i - 1) * a : i * a] - B12s * y_aux[i * a : (i + 1) * a]
            y_aux[(i - 1) * a : i * a] = schur_solvers[i - 1].solve(
                rhs, tol=0.0, maxiter=6, cycle="V"
            )

        x2[:a] = schur_solvers[0].solve(
            B11 * y_aux[:a], tol=0.0, maxiter=6, cycle="V"
        )

        for i in range(1, num_steps - 1):
            rhs = B11 * y_aux[i * a : (i + 1) * a] - B12s * x2[(i - 1) * a : i * a]
            x2[i * a : (i + 1) * a] = schur_solvers[i].solve(
                rhs, tol=0.0, maxiter=6, cycle="V"
            )

        return np.concatenate((x1, x2))

    return LinearOperator((n, n), matvec=mv, dtype=np.float64)


def save_hpc_outputs(run_out_dir, params, summary, arrays):
    np.save(run_out_dir / "parameters.npy", params, allow_pickle=True)
    np.save(run_out_dir / "summary.npy", summary, allow_pickle=True)
    for name, array in arrays.items():
        np.save(run_out_dir / f"{name}.npy", array)


args = parse_args()

a1 = args.a1
a2 = args.a2
deltax = args.dx
beta = args.beta
T = args.T
tol_newton = args.tol_newton
tol_minres = args.tol_minres
max_newton = args.max_newton
dt = 2 * deltax**2
num_steps = round(T / dt)
intervals_line = round((a2 - a1) / deltax)

out_dir = project_dir / "outputs" / "vignette3_nonlinear_hpc"
out_dir.mkdir(parents=True, exist_ok=True)

run_name = "dx{:g}_dt{:g}_T{:g}_beta{:g}".format(deltax, dt, T, beta).replace(".", "p")
run_out_dir = out_dir / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)

wall_start = time.perf_counter()

mesh = df.UnitSquareMesh(intervals_line, intervals_line)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
sqnodes = int(round(np.sqrt(nodes)))
vertex_to_dof = df.vertex_to_dof_map(V)

u = df.TrialFunction(V)
p = df.TrialFunction(V)
v1 = df.TestFunction(V)
v2 = df.TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X, Y)
time_points = np.linspace(0.0, T, num_steps + 1)

M = assemble_sparse(u * v1 * df.dx)
K = assemble_sparse(df.dot(df.grad(u), df.grad(v1)) * df.dx)
M_sub = -M
M_br = -dt * M
M_prec = (dt / beta) * M
A_state_base = (1 - dt) * M + dt * K
A_reaction_base = (1 / dt - 1) * M + K
E_block = (dt / np.sqrt(beta)) * M

u0 = exact_state(0.0, X, Y).reshape(nodes)
u0_dof = reorder_vector_to_dof(u0, 1, nodes, vertex_to_dof)
u0_fun = df.Function(V)
u0_fun.vector().set_local(u0_dof)

u_old_fun = df.Function(V)
p_old_fun = df.Function(V)
p_old_0_fun = df.Function(V)
u_old_N_fun = df.Function(V)

f_expr = df.Expression(
    "2*pow(pi,2)*exp(T)*cos(pi*x[0])*cos(pi*x[1]) + exp(3*tm)/3*pow(cos(pi*x[0])*cos(pi*x[1]),3)",
    tm=0.0,
    T=T,
    degree=4,
)
uhat_expr = df.Expression(
    "(c1*(exp(tm)-exp(T)) + c2*exp(tm)) * cos(pi*x[0])*cos(pi*x[1]) + c3*(exp(tm)-exp(T)) * exp(2*tm) * pow(cos(pi*x[0])*cos(pi*x[1]),3)",
    tm=0.0,
    T=T,
    c1=2 * np.pi**2 * (2 * np.pi**2 - 1) * beta,
    c2=1 - 2 * np.pi**2 * beta,
    c3=2 * np.pi**2 * beta,
    degree=4,
)

p_old_times = np.zeros((num_steps - 1) * nodes)
u_old_times = np.zeros((num_steps - 1) * nodes)
u_old_N = reorder_vector_to_dof(exact_state(T, X, Y).reshape(nodes), 1, nodes, vertex_to_dof)
p_old_0 = reorder_vector_to_dof(exact_adjoint(0.0, X, Y, T, beta).reshape(nodes), 1, nodes, vertex_to_dof)
M_usq0 = assemble_sparse((u0_fun**2) * u * v1 * df.dx)

rel_err_u = rel_err_p = 10.0
minres_iterations = []
minres_info = []
newton_history = []
it = 0

while (rel_err_u > tol_newton or rel_err_p > tol_newton) and it < max_newton:
    UR_BL_diag = []
    BR_diag = []
    rhs_vec = np.zeros(2 * (num_steps - 1) * nodes)

    for n in range(1, num_steps):
        start = (n - 1) * nodes
        end = n * nodes
        shift = (num_steps - 1) * nodes

        u_old = u_old_times[start:end]
        p_old = p_old_times[start:end]
        u_old_fun.vector().set_local(u_old)
        p_old_fun.vector().set_local(p_old)

        t = n * dt
        f_expr.tm = t
        uhat_expr.tm = t

        if n == 1:
            rhs_u = dt * (2.0 / 3.0 * u_old_fun**3 * v1 * df.dx + f_expr * v1 * df.dx) + u0_fun * v1 * df.dx
        else:
            rhs_u = dt * (2.0 / 3.0 * u_old_fun**3 * v1 * df.dx + f_expr * v1 * df.dx)
        rhs_p = dt * (uhat_expr * v2 * df.dx + 2 * u_old_fun**2 * p_old_fun * v2 * df.dx)

        rhs_vec[start:end] = np.asarray(df.assemble(rhs_u))
        rhs_vec[shift + start : shift + end] = -np.asarray(df.assemble(rhs_p))

        M_up = assemble_sparse(u_old_fun * p_old_fun * u * v1 * df.dx)
        M_usq = assemble_sparse((u_old_fun**2) * u * v1 * df.dx)
        UR_BL_diag.append(A_state_base + dt * M_usq)
        BR_diag.append(M_br - 2 * dt * M_up)

    counter = MinresCounter()
    C_op = system_matrix(M_prec, M_sub, UR_BL_diag, BR_diag, num_steps, nodes)
    schur_solvers = [
        pyamg.smoothed_aggregation_solver((E_block + block).tocsr()) for block in UR_BL_diag
    ]
    P_op = preconditioner_matrix(M_prec, M_sub, schur_solvers, num_steps, nodes)
    sol, info = minres(C_op, rhs_vec, tol=tol_minres, M=P_op, callback=counter)
    if info < 0:
        raise RuntimeError(f"MINRES failed with info={info}")

    minres_iterations.append(counter.num_iterations)
    minres_info.append(info)
    p_new_times = -sol[: (num_steps - 1) * nodes]
    u_new_times = sol[(num_steps - 1) * nodes :]

    p1 = p_new_times[:nodes]
    p_old_0_fun.vector().set_local(p_old_0)
    M_up0 = assemble_sparse(u0_fun * p_old_0_fun * u * v1 * df.dx)
    Mat = 2 * M_up0 + M
    Dp = A_reaction_base + M_usq0
    uhat_expr.tm = 0.0
    rhs_p0 = np.asarray(df.assemble(uhat_expr * v1 * df.dx + 2 * u0_fun**2 * p_old_0_fun * v1 * df.dx))
    rhs_p0 = rhs_p0 - Mat * u0_dof + (1 / dt) * M * p1
    p_new_0 = spsolve(Dp, rhs_p0)

    u_old_N_fun.vector().set_local(u_old_N)
    M_usqN = assemble_sparse((u_old_N_fun**2) * u * v1 * df.dx)
    Du = A_reaction_base + M_usqN
    f_expr.tm = T
    rhs_uN = np.asarray(df.assemble((2.0 / 3.0) * u_old_N_fun**3 * v1 * df.dx + f_expr * v1 * df.dx))
    rhs_uN = rhs_uN + (1 / dt) * M * u_new_times[(num_steps - 2) * nodes :]
    u_new_N = spsolve(Du, rhs_uN)

    u_new_all = np.concatenate((u_new_times, u_new_N))
    u_old_all = np.concatenate((u_old_times, u_old_N))
    p_new_all = np.concatenate((p_new_0, p_new_times))
    p_old_all = np.concatenate((p_old_0, p_old_times))
    rel_err_u = relative_error(u_new_all, u_old_all)
    rel_err_p = relative_error(p_new_all, p_old_all)

    newton_history.append(
        {
            "iter": it + 1,
            "rel_err_u": rel_err_u,
            "rel_err_p": rel_err_p,
            "minres_iterations": counter.num_iterations,
            "minres_info": info,
        }
    )

    u_old_times = u_new_times
    p_old_times = p_new_times
    u_old_N = u_new_N
    p_old_0 = p_new_0
    it += 1

cpu_seconds = time.perf_counter() - wall_start

u_sol_dof = np.zeros((num_steps + 1) * nodes)
p_sol_dof = np.zeros((num_steps + 1) * nodes)
u_sol_dof[:nodes] = u0_dof
u_sol_dof[nodes : num_steps * nodes] = u_new_times
u_sol_dof[num_steps * nodes :] = u_new_N
p_sol_dof[:nodes] = p_new_0
p_sol_dof[nodes : num_steps * nodes] = p_new_times
c_sol_dof = p_sol_dof / beta

u_re = reorder_vector_from_dof(u_sol_dof, num_steps + 1, nodes, vertex_to_dof)
p_re = reorder_vector_from_dof(p_sol_dof, num_steps + 1, nodes, vertex_to_dof)
c_re = reorder_vector_from_dof(c_sol_dof, num_steps + 1, nodes, vertex_to_dof)

t_grid = time_points[:, None, None]
X_grid = X[None, :, :]
Y_grid = Y[None, :, :]
u_ex_grid = exact_state(t_grid, X_grid, Y_grid)
p_ex_grid = exact_adjoint(t_grid, X_grid, Y_grid, T, beta)
c_ex_grid = p_ex_grid / beta
uhat_grid = exact_target(t_grid, X_grid, Y_grid, T, beta)

u_ex = u_ex_grid.reshape(num_steps + 1, nodes).reshape(-1)
p_ex = p_ex_grid.reshape(num_steps + 1, nodes).reshape(-1)
c_ex = c_ex_grid.reshape(num_steps + 1, nodes).reshape(-1)
uhat_vec = uhat_grid.reshape(num_steps + 1, nodes).reshape(-1)

u_ex_dof = reorder_vector_to_dof(u_ex, num_steps + 1, nodes, vertex_to_dof)
p_ex_dof = reorder_vector_to_dof(p_ex, num_steps + 1, nodes, vertex_to_dof)
c_ex_dof = reorder_vector_to_dof(c_ex, num_steps + 1, nodes, vertex_to_dof)

abs_errs_u = []
abs_errs_p = []
abs_errs_c = []
rel_errs_u = []
rel_errs_p = []
rel_errs_c = []
for i in range(num_steps + 1):
    start = i * nodes
    end = (i + 1) * nodes
    err_u_i = float(np.sqrt(l2_norm_sq_omega(u_sol_dof[start:end] - u_ex_dof[start:end], M)))
    err_p_i = float(np.sqrt(l2_norm_sq_omega(p_sol_dof[start:end] - p_ex_dof[start:end], M)))
    err_c_i = float(np.sqrt(l2_norm_sq_omega(c_sol_dof[start:end] - c_ex_dof[start:end], M)))
    norm_u_i = float(np.sqrt(l2_norm_sq_omega(u_ex_dof[start:end], M)))
    norm_p_i = float(np.sqrt(l2_norm_sq_omega(p_ex_dof[start:end], M)))
    norm_c_i = float(np.sqrt(l2_norm_sq_omega(c_ex_dof[start:end], M)))
    abs_errs_u.append(err_u_i)
    abs_errs_p.append(err_p_i)
    abs_errs_c.append(err_c_i)
    rel_errs_u.append(err_u_i / norm_u_i if norm_u_i > 0 else np.nan)
    rel_errs_p.append(err_p_i / norm_p_i if norm_p_i > 0 else np.nan)
    rel_errs_c.append(err_c_i / norm_c_i if norm_c_i > 0 else np.nan)

E_u = float(np.sqrt(l2_norm_sq_q(u_sol_dof - u_ex_dof, num_steps, dt, M, "right")))
E_p = float(np.sqrt(l2_norm_sq_q(p_sol_dof - p_ex_dof, num_steps, dt, M, "left")))
E_c = float(np.sqrt(l2_norm_sq_q(c_sol_dof - c_ex_dof, num_steps, dt, M, "right")))
u_ex_norm = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "right")))
p_ex_norm = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "left")))
c_ex_norm = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "right")))
RE_u = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
RE_p = E_p / p_ex_norm if p_ex_norm > 0 else np.nan
RE_c = E_c / c_ex_norm if c_ex_norm > 0 else np.nan

E_u_trapezoidal = float(np.sqrt(l2_norm_sq_q(u_sol_dof - u_ex_dof, num_steps, dt, M, "trapezoidal")))
E_p_trapezoidal = float(np.sqrt(l2_norm_sq_q(p_sol_dof - p_ex_dof, num_steps, dt, M, "trapezoidal")))
E_c_trapezoidal = float(np.sqrt(l2_norm_sq_q(c_sol_dof - c_ex_dof, num_steps, dt, M, "trapezoidal")))
u_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "trapezoidal")))
p_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "trapezoidal")))
c_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "trapezoidal")))
RE_u_trapezoidal = E_u_trapezoidal / u_ex_norm_trapezoidal if u_ex_norm_trapezoidal > 0 else np.nan
RE_p_trapezoidal = E_p_trapezoidal / p_ex_norm_trapezoidal if p_ex_norm_trapezoidal > 0 else np.nan
RE_c_trapezoidal = E_c_trapezoidal / c_ex_norm_trapezoidal if c_ex_norm_trapezoidal > 0 else np.nan

params = {
    "a1": a1,
    "a2": a2,
    "deltax": deltax,
    "dt": dt,
    "T": T,
    "num_steps": num_steps,
    "beta": beta,
    "elements": int(mesh.num_cells()),
    "tol_newton": tol_newton,
    "tol_minres": tol_minres,
    "nodes": nodes,
    "show_plots": False,
    "solver": "minres",
    "endpoint_solver": "spsolve",
    "preconditioner_state_block": "chebyshev_semi_iter",
    "preconditioner_schur_block": "pyamg_smoothed_aggregation",
}

summary = {
    "cpu_time_sec": float(cpu_seconds),
    "newton_iterations": int(it),
    "newton_converged": bool(rel_err_u <= tol_newton and rel_err_p <= tol_newton),
    "max_newton_iterations": max_newton,
    "minres_iterations_per_newton": [int(v) for v in minres_iterations],
    "minres_iterations_total": int(sum(minres_iterations)),
    "minres_info_per_newton": [int(v) for v in minres_info],
    "err_u": E_u,
    "err_c": E_c,
    "err_p": E_p,
    "rel_error_u_Q": float(RE_u),
    "rel_error_c_Q": float(RE_c),
    "rel_error_p_Q": float(RE_p),
    "error_norm_rules": {
        "u": "right",
        "c": "right",
        "p": "left",
        "trapezoidal_saved_separately": True,
    },
    "err_u_trapezoidal": E_u_trapezoidal,
    "err_c_trapezoidal": E_c_trapezoidal,
    "err_p_trapezoidal": E_p_trapezoidal,
    "rel_err_u_trapezoidal": float(RE_u_trapezoidal),
    "rel_err_c_trapezoidal": float(RE_c_trapezoidal),
    "rel_err_p_trapezoidal": float(RE_p_trapezoidal),
    "max_rel_error_u_time": float(np.nanmax(rel_errs_u)),
    "max_rel_error_p_time": float(np.nanmax(rel_errs_p[:-1])),
    "max_rel_error_c_time": float(np.nanmax(rel_errs_c[:-1])),
    "rel_error_p0": float(rel_errs_p[0]),
    "rel_error_uT": float(rel_errs_u[-1]),
}

arrays = {
    "u_sol": u_sol_dof,
    "p_sol": p_sol_dof,
    "c_sol": c_sol_dof,
    "u_re": u_re,
    "p_re": p_re,
    "c_re": c_re,
    "u_ex": u_ex,
    "p_ex": p_ex,
    "c_ex": c_ex,
    "uhat": uhat_vec,
    "X": X,
    "Y": Y,
    "time_points": time_points,
    "rel_errs_u": np.asarray(rel_errs_u),
    "rel_errs_p": np.asarray(rel_errs_p),
    "rel_errs_c": np.asarray(rel_errs_c),
    "errors_rectangle": np.asarray([E_u, E_c, E_p, RE_u, RE_c, RE_p]),
    "errors_trapezoidal": np.asarray(
        [E_u_trapezoidal, E_c_trapezoidal, E_p_trapezoidal, RE_u_trapezoidal, RE_c_trapezoidal, RE_p_trapezoidal]
    ),
    "newton_history": np.asarray(newton_history, dtype=object),
}

save_hpc_outputs(run_out_dir, params, summary, arrays)

with open(run_out_dir / "parameters.json", "w") as f_out:
    json.dump(params, f_out, indent=2)

with open(run_out_dir / "summary.json", "w") as f_out:
    json.dump(summary, f_out, indent=2)

table_header = (
    "run_name,deltax,dt,T,num_steps,nodes,elements,newton_iterations,"
    "minres_total,u_error,c_error,p_error,rel_u,rel_c,rel_p,wall_seconds\n"
)
table_row = "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
    run_name,
    deltax,
    dt,
    T,
    num_steps,
    nodes,
    int(mesh.num_cells()),
    it,
    sum(minres_iterations),
    E_u,
    E_c,
    E_p,
    RE_u,
    RE_c,
    RE_p,
    cpu_seconds,
)

with open(run_out_dir / "table_row.csv", "w") as f_out:
    f_out.write(table_header)
    f_out.write(table_row)

print("\nThe script has finished running.\n")
print("Saved outputs to {}".format(run_out_dir))
print(
    "dx={}, dt={}, T={}, beta={}, tol_newton={}, tol_minres={}".format(
        deltax, dt, T, beta, tol_newton, tol_minres
    )
)
print("nodes={}, elements={}, num_steps={}".format(nodes, int(mesh.num_cells()), num_steps))
print("CPU time (s): {}".format(cpu_seconds))
print("Newton iterations: {}".format(it))
print("MINRES iterations per Newton step: {}".format(minres_iterations))
print("\nRelative L2(Q) errors (u: right, c: right, p: left)")
print("u: {}".format(RE_u))
print("c: {}".format(RE_c))
print("p: {}".format(RE_p))
print("\nAbsolute L2(Q) errors (u: right, c: right, p: left)")
print("u: {}".format(E_u))
print("c: {}".format(E_c))
print("p: {}".format(E_p))
print("\nRelative L2(Q) errors (trapezoidal)")
print("u: {}".format(RE_u_trapezoidal))
print("c: {}".format(RE_c_trapezoidal))
print("p: {}".format(RE_p_trapezoidal))
print("\nAbsolute L2(Q) errors (trapezoidal)")
print("u: {}".format(E_u_trapezoidal))
print("c: {}".format(E_c_trapezoidal))
print("p: {}".format(E_p_trapezoidal))
