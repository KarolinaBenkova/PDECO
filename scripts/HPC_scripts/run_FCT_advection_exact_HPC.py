from pathlib import Path
import json
import time

import dolfin as df
import numpy as np

from shared.assembly import assemble_sparse_lil, assemble_sparse
from shared.fenics_utils import (
    reorder_vector_to_dof,
    reorder_vector_from_dof,
    vec_to_function,
)
from fct.algorithm import row_lump, find_node_neighbours, fct_solve
from shared.objective import cost_functional
from shared.optimization_HPC import armijo_line_search_ref
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q

# ---------------------------------------------------------------------------
# PDE-constrained optimisation problem for the advection-diffusion equation
# HPC-friendly compute-only version:
# - no matplotlib
# - saves vectors, error histories, and metadata for local post-processing
# ---------------------------------------------------------------------------

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
out_dir = project_dir / "outputs" / "advection_diffusion_exact_noproj_hpc"
out_dir.mkdir(parents=True, exist_ok=True)

# Set domain parameters
a1 = 0
a2 = 1
deltax = 0.0125
intervals_line = round((a2 - a1) / deltax)

# Regularization parameter
beta = 0.1

# Diffusion coefficient
d_u = 0.001

# Box constraints for c, exact solution is in [0,1]
c_upper = 10 ** 10
c_lower = -10 ** 10

# Parameters for exact solution
e1 = 0.2
e2 = 0.3
k1 = 2
k2 = 1

# Time discretization parameters
dt = 2 * deltax ** 2
T = 0.5
num_steps = round(T / dt)
tol = 10 ** -3
optim = "alltime"

# Assuming a square grid throughout
mesh = df.RectangleMesh(
    df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line
)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
sqnodes = int(round(np.sqrt(nodes)))
u = df.TrialFunction(V)
v = df.TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X, Y)

vertextodof = df.vertex_to_dof_map(V)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertextodof)

# Run-specific output directory
run_name = "{}_dx{}_dt{}_T{}_beta{}".format(optim, deltax, round(dt, 10), T, beta)
run_name = run_name.replace(".", "p")
run_out_dir = out_dir / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)


def uex(t, X, Y, e1, k1):
    out = np.exp(e1 * t) * (np.sin(k1 * np.pi * X) * np.sin(k1 * np.pi * Y)) ** 2
    return out


def pex(t, X, Y, e2, k2):
    out = (np.exp(e2 * T) - np.exp(e2 * t)) * (
        np.sin(k2 * np.pi * X) * np.sin(k2 * np.pi * Y)
    ) ** 2
    return out


def cex(t, X, Y, e2, k2, c_lower, c_upper):
    out = np.clip(1 / beta * pex(t, X, Y, e2, k2), c_lower, c_upper)
    return out


def velocity(X, Y, a1, a2):
    if a1 == 0 and a2 == 1:
        wx = 2 * (Y - 0.5) * X * (1 - X)
        wy = -2 * (X - 0.5) * Y * (1 - Y)
        wind = df.Expression(
            ("2*(x[1]-0.5)*x[0]*(1-x[0])", "-2*(x[0]-0.5)*x[1]*(1-x[1])"),
            degree=4,
        )
    elif a1 == -1 and a2 == 1:
        wx = 2 * Y * (1 + X) * (1 - X)
        wy = -2 * X * (1 + Y) * (1 - Y)
        wind = df.Expression(
            ("2*x[1]*(1+x[0])*(1-x[0])", "-2*x[0]*(1+x[1])*(1-x[1])"),
            degree=4,
        )
    else:
        raise ValueError("No velocity field defined for the domain specified.")

    return wx, wy, wind


def gex(t, X, Y, e1, e2, k1, k2, d_u, c_lower, c_upper):
    u_ex = uex(t, X, Y, e1, k1)
    c_ex = cex(t, X, Y, e2, k2, c_lower, c_upper)
    wx, wy, _ = velocity(X, Y, a1, a2)
    dudx = (
        2
        * k1
        * np.pi
        * np.exp(e1 * t)
        * np.sin(k1 * np.pi * X)
        * np.cos(k1 * np.pi * X)
        * np.sin(k1 * np.pi * Y) ** 2
    )
    dudy = (
        2
        * k1
        * np.pi
        * np.exp(e1 * t)
        * np.sin(k1 * np.pi * X) ** 2
        * np.sin(k1 * np.pi * Y)
        * np.cos(k1 * np.pi * Y)
    )
    du2dx2 = (
        2
        * (np.pi * k1) ** 2
        * np.exp(e1 * t)
        * np.cos(2 * k1 * np.pi * X)
        * np.sin(k1 * np.pi * Y) ** 2
    )
    du2dy2 = (
        2
        * (np.pi * k1) ** 2
        * np.exp(e1 * t)
        * np.sin(k1 * np.pi * X) ** 2
        * np.cos(2 * k1 * np.pi * Y)
    )

    out = e1 * u_ex - d_u * (du2dx2 + du2dy2) + wx * dudx + wy * dudy - c_ex
    return out


def uhatex(t, X, Y, e1, e2, k1, k2, d_u):
    u_ex = uex(t, X, Y, e1, k1)
    wx, wy, _ = velocity(X, Y, a1, a2)

    dpdt = -e2 * np.exp(e2 * t) * (
        np.sin(k2 * np.pi * X) * np.sin(k2 * np.pi * Y)
    ) ** 2
    dpdx = (
        2
        * k2
        * np.pi
        * (np.exp(e2 * T) - np.exp(e2 * t))
        * np.sin(k2 * np.pi * X)
        * np.cos(k2 * np.pi * X)
        * np.sin(k2 * np.pi * Y) ** 2
    )
    dpdy = (
        2
        * k2
        * np.pi
        * (np.exp(e2 * T) - np.exp(e2 * t))
        * np.sin(k2 * np.pi * X) ** 2
        * np.sin(k2 * np.pi * Y)
        * np.cos(k2 * np.pi * Y)
    )
    dp2dx2 = (
        2
        * (np.pi * k2) ** 2
        * (np.exp(e2 * T) - np.exp(e2 * t))
        * np.cos(2 * k2 * np.pi * X)
        * np.sin(k2 * np.pi * Y) ** 2
    )
    dp2dy2 = (
        2
        * (np.pi * k2) ** 2
        * (np.exp(e2 * T) - np.exp(e2 * t))
        * np.sin(k2 * np.pi * X) ** 2
        * np.cos(2 * k2 * np.pi * Y)
    )

    out = -dpdt - d_u * (dp2dx2 + dp2dy2) - wx * dpdx - wy * dpdy + u_ex
    return out


vec_length = (num_steps + 1) * nodes


def fct_solve_adv_diff_state(control, state_base, var2_base, V, nodes, num_steps, dt, dof_neighbors):
    del state_base, var2_base

    state = np.zeros(vec_length)
    state[:nodes] = u0

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes

        u_n = state[start - nodes : start]
        c_np1_fun = vec_to_function(control[start:end], V)
        g_np1_fun = vec_to_function(g[start:end], V)

        u_rhs = np.asarray(df.assemble((g_np1_fun + c_np1_fun) * v * df.dx))
        state[start:end] = fct_solve(
            A_u_diff, A_u_adv, u_rhs, u_n, dt, nodes, M, M_L, dof_neighbors
        )

    return state, None


def solve_state(control):
    state = np.zeros(vec_length)
    state[:nodes] = u0

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes

        u_n = state[start - nodes : start]
        c_np1_fun = vec_to_function(control[start:end], V)
        g_np1_fun = vec_to_function(g[start:end], V)

        u_rhs = np.asarray(df.assemble((g_np1_fun + c_np1_fun) * v * df.dx))
        state[start:end] = fct_solve(
            A_u_diff, A_u_adv, u_rhs, u_n, dt, nodes, M, M_L, dof_neighbors
        )

    return state


def solve_adjoint(state):
    adjoint = np.zeros(vec_length)

    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes

        p_np1 = adjoint[end : end + nodes]
        u_n_fun = vec_to_function(state[start:end], V)
        uhat_n_fun = vec_to_function(uhat[start:end], V)

        p_rhs = np.asarray(df.assemble((uhat_n_fun - u_n_fun) * v * df.dx))
        adjoint[start:end] = fct_solve(
            A_p_diff, A_p_adv, p_rhs, p_np1, dt, nodes, M, M_L, dof_neighbors
        )

    return adjoint


def solve_state_increment(direction):
    increment = np.zeros(vec_length)

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes

        w_n = increment[start - nodes : start]
        d_np1_fun = vec_to_function(direction[start:end], V)

        w_rhs = np.asarray(df.assemble(d_np1_fun * v * df.dx))
        increment[start:end] = fct_solve(
            A_u_diff, A_u_adv, w_rhs, w_n, dt, nodes, M, M_L, dof_neighbors
        )

    return increment


def save_hpc_outputs(run_out_dir, params, summary):
    np.save(run_out_dir / "parameters.npy", params, allow_pickle=True)
    np.save(run_out_dir / "summary.npy", summary, allow_pickle=True)
    np.save(run_out_dir / "uk.npy", uk)
    np.save(run_out_dir / "ck.npy", ck)
    np.save(run_out_dir / "pk.npy", pk)
    np.save(run_out_dir / "uhat.npy", uhat)
    np.save(run_out_dir / "g.npy", g)
    np.save(run_out_dir / "u0.npy", u0)
    np.save(run_out_dir / "uk_re.npy", uk_re)
    np.save(run_out_dir / "ck_re.npy", ck_re)
    np.save(run_out_dir / "pk_re.npy", pk_re)
    np.save(run_out_dir / "X.npy", X)
    np.save(run_out_dir / "Y.npy", Y)
    np.save(run_out_dir / "time_points.npy", time_points)
    np.save(run_out_dir / "cost_fun_vals.npy", np.asarray(cost_fun_vals))
    np.save(run_out_dir / "armijo_iters.npy", np.asarray(armijo_iters))
    np.save(run_out_dir / "step_sizes.npy", np.asarray(step_sizes))
    np.save(run_out_dir / "gradient_norms.npy", np.asarray(gradient_norms))
    np.save(run_out_dir / "rel_errs_u.npy", np.asarray(rel_errs_u))
    np.save(run_out_dir / "rel_errs_c.npy", np.asarray(rel_errs_c))
    np.save(run_out_dir / "rel_errs_p.npy", np.asarray(rel_errs_p))
    np.save(run_out_dir / "abs_errs_u.npy", np.asarray(abs_errs_u))
    np.save(run_out_dir / "abs_errs_c.npy", np.asarray(abs_errs_c))
    np.save(run_out_dir / "abs_errs_p.npy", np.asarray(abs_errs_p))
    np.save(
        run_out_dir / "errors_rectangle.npy",
        np.asarray([E_u, E_c, E_p, RE_u, RE_c, RE_p]),
    )
    np.save(
        run_out_dir / "errors_trapezoidal.npy",
        np.asarray(
            [
                E_u_trapezoidal,
                E_c_trapezoidal,
                E_p_trapezoidal,
                RE_u_trapezoidal,
                RE_c_trapezoidal,
                RE_p_trapezoidal,
            ]
        ),
    )


_, _, wind = velocity(X, Y, a1, a2)
wx, wy, _ = velocity(X, Y, a1, a2)
speed = np.sqrt(wx ** 2 + wy ** 2)
peclet_number = float(np.max(speed) * deltax / (2 * d_u))

###################### Assemble matrices for the solver ######################
# Mass matrix
M = assemble_sparse_lil(u * v * df.dx)
# Row-lumped mass matrix
M_L = row_lump(M, nodes)
# Stiffness matrix
K = assemble_sparse(df.dot(df.grad(u), df.grad(v)) * df.dx)
# Advection matrix
A = assemble_sparse(df.dot(wind, df.grad(v)) * u * df.dx)

# System matrices for state and adjoint equations
A_u_diff = d_u * K
A_u_adv = -A
A_p_diff = d_u * K
A_p_adv = A

##################### Construct vectors for the solver #######################
g_orig = np.zeros(vec_length)
uhat_orig = np.zeros(vec_length)
u_ex_orig = np.zeros(vec_length)
c_ex_orig = np.zeros(vec_length)
p_ex_orig = np.zeros(vec_length)
for i in range(0, num_steps + 1):
    start = i * nodes
    end = (i + 1) * nodes
    g_orig[start:end] = gex(
        i * dt, X, Y, e1, e2, k1, k2, d_u, c_lower, c_upper
    ).reshape(nodes)
    uhat_orig[start:end] = uhatex(i * dt, X, Y, e1, e2, k1, k2, d_u).reshape(
        nodes
    )
    u_ex_orig[start:end] = uex(i * dt, X, Y, e1, k1).reshape(nodes)
    c_ex_orig[start:end] = cex(i * dt, X, Y, e2, k2, c_lower, c_upper).reshape(nodes)
    p_ex_orig[start:end] = pex(i * dt, X, Y, e2, k2).reshape(nodes)

uk = np.zeros(vec_length)
pk = np.zeros(vec_length)
dk = np.zeros(vec_length)
uhat = np.zeros(vec_length)
ck = np.zeros(vec_length)

g = reorder_vector_to_dof(g_orig, num_steps + 1, nodes, vertextodof)
uhat = reorder_vector_to_dof(uhat_orig, num_steps + 1, nodes, vertextodof)
u_ex_dof = reorder_vector_to_dof(u_ex_orig, num_steps + 1, nodes, vertextodof)
c_ex_dof = reorder_vector_to_dof(c_ex_orig, num_steps + 1, nodes, vertextodof)
p_ex_dof = reorder_vector_to_dof(p_ex_orig, num_steps + 1, nodes, vertextodof)
u0 = reorder_vector_to_dof(uex(0, X, Y, e1, k1).reshape(nodes), 1, nodes, vertextodof)

params = {
    "a1": a1,
    "a2": a2,
    "deltax": deltax,
    "intervals_line": intervals_line,
    "beta": beta,
    "c_upper": c_upper,
    "c_lower": c_lower,
    "e1": e1,
    "e2": e2,
    "k1": k1,
    "k2": k2,
    "d_u": d_u,
    "dt": dt,
    "T": T,
    "num_steps": num_steps,
    "tol": tol,
    "optim": optim,
    "nodes": nodes,
    "sqnodes": sqnodes,
    "peclet_number": peclet_number,
}

##############################################################################
###################### PROJECTED GRADIENT DESCENT ############################
##############################################################################

run_start_time = time.perf_counter()

uk = solve_state(ck)
pk = solve_adjoint(uk)
cost_fun_k = cost_functional(uk, uhat, ck, num_steps, dt, M, beta, optim)

it = 0
cost_fun_vals = []
armijo_iters = []
step_sizes = []
gradient_norms = []

stop_crit = np.inf

print("dx={}, dt={}, T={}, beta={}".format(deltax, dt, T, beta))
print("Starting projected gradient descent method...")

while (stop_crit >= tol) and it < 1000:
    it += 1
    print("\nit={}".format(it))

    dk = -(beta * ck - pk)
    dk[:nodes] = 0

    print("Starting Armijo line search...")
    ukp1, ckp1, armijo_iter, cost_fun_kp1, step_size = armijo_line_search_ref(
        uk,
        ck,
        dk,
        uhat,
        num_steps,
        dt,
        c_lower,
        c_upper,
        beta,
        cost_fun_k,
        nodes,
        optim,
        V,
        gam=1e-4,
        max_iter=10,
        s0=1,
        pde_solver=fct_solve_adv_diff_state,
        dof_neighbors=dof_neighbors,
        M=M,
        return_details=True,
    )
    armijo_iters.append(armijo_iter)
    step_sizes.append(float(step_size))

    control_norm_sq = l2_norm_sq_q(ck, num_steps, dt, M, "right")
    if control_norm_sq > 0:
        stop_crit = np.sqrt(
            l2_norm_sq_q(ckp1 - ck, num_steps, dt, M, "right")
            / control_norm_sq
        )
    else:
        stop_crit = np.inf

    cost_fun_k = cost_fun_kp1
    ck = ckp1
    uk = ukp1
    print("Solving adjoint equation...")
    pk = solve_adjoint(uk)

    gradient_norm = np.sqrt(l2_norm_sq_q(beta * ck - pk, num_steps, dt, M, "right"))
    gradient_norms.append(float(gradient_norm))
    cost_fun_vals.append(float(cost_fun_kp1))

    print("stop_crit={}".format(stop_crit))

##############################################################################

wall_seconds = time.perf_counter() - run_start_time

final_gradient_norm = float(
    np.sqrt(l2_norm_sq_q(beta * ck - pk, num_steps, dt, M, "right"))
)

# Reorder solution vectors based on vertex indices
uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertextodof)
ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertextodof)
pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertextodof)
u_ex_re = reorder_vector_from_dof(u_ex_dof, num_steps + 1, nodes, vertextodof)
c_ex_re = reorder_vector_from_dof(c_ex_dof, num_steps + 1, nodes, vertextodof)
p_ex_re = reorder_vector_from_dof(p_ex_dof, num_steps + 1, nodes, vertextodof)

rel_errs_u = []
rel_errs_c = []
rel_errs_p = []
abs_errs_u = []
abs_errs_c = []
abs_errs_p = []

for i in range(num_steps + 1):
    startU = i * nodes
    endU = (i + 1) * nodes

    u_dof = uk[startU:endU]
    c_dof = ck[startU:endU]
    p_dof = pk[startU:endU]

    u_ex_dof_slice = u_ex_dof[startU:endU]
    c_ex_dof_slice = c_ex_dof[startU:endU]
    p_ex_dof_slice = p_ex_dof[startU:endU]

    E_u_t = float(np.sqrt(l2_norm_sq_omega(u_ex_dof_slice - u_dof, M)))
    E_c_t = float(np.sqrt(l2_norm_sq_omega(c_ex_dof_slice - c_dof, M)))
    E_p_t = float(np.sqrt(l2_norm_sq_omega(p_ex_dof_slice - p_dof, M)))

    norm_u_ex_t = float(np.sqrt(l2_norm_sq_omega(u_ex_dof_slice, M)))
    norm_c_ex_t = float(np.sqrt(l2_norm_sq_omega(c_ex_dof_slice, M)))
    norm_p_ex_t = float(np.sqrt(l2_norm_sq_omega(p_ex_dof_slice, M)))

    RE_u_t = np.nan if i == 0 else E_u_t / norm_u_ex_t if norm_u_ex_t > 0 else np.nan
    RE_c_t = np.nan if i == 0 else E_c_t / norm_c_ex_t if norm_c_ex_t > 0 else np.nan
    RE_p_t = E_p_t / norm_p_ex_t if norm_p_ex_t > 0 else np.nan

    rel_errs_u.append(RE_u_t)
    rel_errs_c.append(RE_c_t)
    rel_errs_p.append(RE_p_t)
    abs_errs_u.append(np.nan if i == 0 else E_u_t)
    abs_errs_c.append(np.nan if i == 0 else E_c_t)
    abs_errs_p.append(E_p_t)

E_u = float(np.sqrt(l2_norm_sq_q(u_ex_dof - uk, num_steps, dt, M, "right")))
E_c = float(np.sqrt(l2_norm_sq_q(c_ex_dof - ck, num_steps, dt, M, "right")))
E_p = float(np.sqrt(l2_norm_sq_q(p_ex_dof - pk, num_steps, dt, M, "left")))

u_ex_norm = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "right")))
c_ex_norm = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "right")))
p_ex_norm = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "left")))

RE_u = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
RE_c = E_c / c_ex_norm if c_ex_norm > 0 else np.nan
RE_p = E_p / p_ex_norm if p_ex_norm > 0 else np.nan

E_u_trapezoidal = float(
    np.sqrt(l2_norm_sq_q(u_ex_dof - uk, num_steps, dt, M, "trapezoidal"))
)
E_c_trapezoidal = float(
    np.sqrt(l2_norm_sq_q(c_ex_dof - ck, num_steps, dt, M, "trapezoidal"))
)
E_p_trapezoidal = float(
    np.sqrt(l2_norm_sq_q(p_ex_dof - pk, num_steps, dt, M, "trapezoidal"))
)

u_ex_norm_trapezoidal = float(
    np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "trapezoidal"))
)
c_ex_norm_trapezoidal = float(
    np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "trapezoidal"))
)
p_ex_norm_trapezoidal = float(
    np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "trapezoidal"))
)

RE_u_trapezoidal = (
    E_u_trapezoidal / u_ex_norm_trapezoidal
    if u_ex_norm_trapezoidal > 0
    else np.nan
)
RE_c_trapezoidal = (
    E_c_trapezoidal / c_ex_norm_trapezoidal
    if c_ex_norm_trapezoidal > 0
    else np.nan
)
RE_p_trapezoidal = (
    E_p_trapezoidal / p_ex_norm_trapezoidal
    if p_ex_norm_trapezoidal > 0
    else np.nan
)

time_points = np.arange(0, num_steps + 1) * dt
space_time_dof_3vars = 3 * (num_steps + 1) * nodes

summary = {
    "stop_crit": float(stop_crit),
    "pgd_iterations": int(it),
    "peclet_number": peclet_number,
    "armijo_iters": armijo_iters,
    "armijo_min": int(min(armijo_iters)) if armijo_iters else None,
    "armijo_max": int(max(armijo_iters)) if armijo_iters else None,
    "armijo_mean": float(np.mean(armijo_iters)) if armijo_iters else None,
    "armijo_total": int(sum(armijo_iters)) if armijo_iters else None,
    "final_cost": float(cost_fun_k),
    "final_step_size": float(step_sizes[-1]) if step_sizes else None,
    "final_gradient_norm": final_gradient_norm,
    "err_u": E_u,
    "err_c": E_c,
    "err_p": E_p,
    "rel_err_u": float(RE_u),
    "rel_err_c": float(RE_c),
    "rel_err_p": float(RE_p),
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
    "wall_seconds": float(wall_seconds),
    "space_time_dof_3vars": int(space_time_dof_3vars),
}

save_hpc_outputs(run_out_dir, params, summary)

with open(run_out_dir / "parameters.json", "w") as f:
    json.dump(params, f, indent=2)

with open(run_out_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

table_header = (
    "run_name,deltax,dt,T,num_steps,nodes,space_time_dof_3vars,"
    "u_error,c_error,p_error,rel_u,rel_c,rel_p,pgd_iters,armijo_mean,"
    "armijo_total,wall_seconds,peclet_number\n"
)
table_row = (
    "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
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
        it,
        np.mean(armijo_iters) if armijo_iters else np.nan,
        sum(armijo_iters) if armijo_iters else 0,
        wall_seconds,
        peclet_number,
    )
)

with open(run_out_dir / "table_row.csv", "w") as f:
    f.write(table_header)
    f.write(table_row)

print("\nThe script has finished running.\n")
print("Saved outputs to {}".format(run_out_dir))
print(
    "SC1 (c): {}\nPGD iterations: {}\ndx={}\n".format(
        stop_crit, it, deltax
    )
)
print("Armijo iterations per PGD iteration: {}".format(armijo_iters))
if armijo_iters:
    print(
        "Armijo summary: min={}, max={}, mean={:.2f}, total={}".format(
            min(armijo_iters),
            max(armijo_iters),
            np.mean(armijo_iters),
            sum(armijo_iters),
        )
    )
print("dt={}, T={}, beta={}".format(dt, T, beta))
print("Mesh Peclet number: {}".format(peclet_number))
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
print("Final gradient norm: {}".format(final_gradient_norm))
print("Final cost: {}".format(cost_fun_k))
