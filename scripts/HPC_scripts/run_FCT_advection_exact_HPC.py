from pathlib import Path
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
from shared.norms import l2_norm_sq_q

# ---------------------------------------------------------------------------
# PDE-constrained optimisation problem for the advection-diffusion equation
# HPC-friendly compute-only version:
# - no matplotlib
# - saves vectors, error histories, and metadata for local post-processing
# ---------------------------------------------------------------------------

# Set the working directory to be ../PDECO/scripts/ (cd here first)
script_dir = Path.cwd()
out_dir = script_dir.parent / "outputs" / "advection_diffusion_exact_hpc" / "box_constraints"
out_dir.mkdir(parents=True, exist_ok=True)

# Set domain parameters
a1 = 0
a2 = 1
deltax = 0.05
intervals_line = round((a2 - a1) / deltax)

# Regularization parameter
beta = 0.001

# Diffusion coefficient
d_u = 0.001

# Box constraints for c, exact solution is in [0,1]
c_upper = 0.5
c_lower = 0

# Parameters for exact solution
e1 = 0.2
e2 = 0.3
k1 = 1
k2 = 1

# Time discretization parameters
dt = 2 * deltax ** 2
T = 1
num_steps = round(T / dt)
tol = 10 ** -4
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
    np.save(run_out_dir / "rel_errs_u.npy", np.asarray(rel_errs_u))
    np.save(run_out_dir / "rel_errs_c.npy", np.asarray(rel_errs_c))
    np.save(run_out_dir / "rel_errs_p.npy", np.asarray(rel_errs_p))
    np.save(run_out_dir / "werrs_u.npy", np.asarray(werrs_u))
    np.save(run_out_dir / "werrs_c.npy", np.asarray(werrs_c))
    np.save(run_out_dir / "werrs_p.npy", np.asarray(werrs_p))


_, _, wind = velocity(X, Y, a1, a2)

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
for i in range(0, num_steps + 1):
    start = i * nodes
    end = (i + 1) * nodes
    g_orig[start:end] = gex(
        i * dt, X, Y, e1, e2, k1, k2, d_u, c_lower, c_upper
    ).reshape(nodes)
    uhat_orig[start:end] = uhatex(i * dt, X, Y, e1, e2, k1, k2, d_u).reshape(
        nodes
    )

uk = np.zeros(vec_length)
pk = np.zeros(vec_length)
dk = np.zeros(vec_length)
uhat = np.zeros(vec_length)
wk = np.zeros(vec_length)
ck = np.zeros(vec_length)

g = reorder_vector_to_dof(g_orig, num_steps + 1, nodes, vertextodof)
uhat = reorder_vector_to_dof(uhat_orig, num_steps + 1, nodes, vertextodof)
u0 = reorder_vector_to_dof(uex(0, X, Y, e1, k1).reshape(nodes), 1, nodes, vertextodof)

uk[:nodes] = u0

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
}

##############################################################################
###################### PROJECTED GRADIENT DESCENT ############################
##############################################################################

run_start_time = time.perf_counter()

it = 0
cost_fun_k = cost_functional(uk, uhat, ck, num_steps, dt, M, beta, optim)
cost_fun_vals = []
armijo_iters = []

stop_crit = np.inf
stop_crit2 = np.inf

print("dx={}, dt={}, T={}, beta={}".format(deltax, dt, T, beta))
print("Starting projected gradient descent method...")

while ((stop_crit >= tol) or (stop_crit2 >= tol)) and it < 1000:
    it += 1
    print("\nIteration {}".format(it))

    # 1. Solve the state equation using FCT
    print("Solving state equation...")
    t = 0
    uk[nodes:] = np.zeros(num_steps * nodes)
    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes
        t += dt
        if i % 50 == 0:
            print("t = ", round(t, 4))

        uk_n = uk[start - nodes : start]
        ck_np1_fun = vec_to_function(ck[start:end], V)
        g_np1_fun = vec_to_function(g[start:end], V)

        u_rhs = np.asarray(df.assemble((g_np1_fun + ck_np1_fun) * v * df.dx))
        uk[start:end] = fct_solve(
            A_u_diff, A_u_adv, u_rhs, uk_n, dt, nodes, M, M_L, dof_neighbors
        )

    # 2. Solve the adjoint equation using FCT
    pk = np.zeros(vec_length)
    t = T
    print("Solving adjoint equation...")
    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes
        t -= dt
        if i % 50 == 0:
            print("t = ", round(t, 4))

        pk_np1 = pk[end : end + nodes]
        uk_n_fun = vec_to_function(uk[start:end], V)
        uhat_n_fun = vec_to_function(uhat[start:end], V)

        p_rhs = np.asarray(df.assemble((uhat_n_fun - uk_n_fun) * v * df.dx))
        pk[start:end] = fct_solve(
            A_p_diff, A_p_adv, p_rhs, pk_np1, dt, nodes, M, M_L, dof_neighbors
        )

    # 3. Choose the descent direction
    dk = -(beta * ck - pk)
    dk[:nodes] = 0

    # 4.-5. Step size control and projection
    print("Solving equation for move in u...")
    t = 0
    wk[nodes:] = np.zeros(num_steps * nodes)
    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes
        t += dt
        if i % 50 == 0:
            print("t = ", round(t, 4))

        wk_n = wk[start - nodes : start]
        dk_np1_fun = vec_to_function(dk[start:end], V)

        w_rhs = np.asarray(df.assemble(dk_np1_fun * v * df.dx))
        wk[start:end] = fct_solve(
            A_u_diff, A_u_adv, w_rhs, wk_n, dt, nodes, M, M_L, dof_neighbors
        )

    print("Starting Armijo line search...")
    ukp1, ckp1, armijo_iter = armijo_line_search_ref(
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
        w1=wk,
    )
    armijo_iters.append(armijo_iter)

    # Check stopping criteria
    control_norm_sq = l2_norm_sq_q(ck, num_steps, dt, M)
    if control_norm_sq > 0:
        stop_crit = l2_norm_sq_q(ckp1 - ck, num_steps, dt, M) / control_norm_sq
    else:
        stop_crit = np.inf

    cost_fun_kp1 = cost_functional(ukp1, uhat, ckp1, num_steps, dt, M, beta, optim)
    if np.abs(cost_fun_k) > 0:
        stop_crit2 = np.abs(cost_fun_k - cost_fun_kp1) / np.abs(cost_fun_k)
    else:
        stop_crit2 = np.inf

    cost_fun_vals.append(cost_fun_kp1)
    cost_fun_k = cost_fun_kp1
    ck = ckp1
    uk = ukp1

    print("stop_crit={}".format(stop_crit))
    print("stop_crit2={}".format(stop_crit2))

##############################################################################

wall_seconds = time.perf_counter() - run_start_time

# Compute adjoint state corresponding to the optimal control and state
pk = np.zeros(vec_length)
t = T
print("Solving adjoint equation...")
for i in reversed(range(0, num_steps)):
    start = i * nodes
    end = (i + 1) * nodes
    t -= dt
    if i % 50 == 0:
        print("t = ", round(t, 4))

    pk_np1 = pk[end : end + nodes]
    uk_n_fun = vec_to_function(uk[start:end], V)
    uhat_n_fun = vec_to_function(uhat[start:end], V)

    p_rhs = np.asarray(df.assemble((uhat_n_fun - uk_n_fun) * v * df.dx))
    pk[start:end] = fct_solve(
        A_p_diff, A_p_adv, p_rhs, pk_np1, dt, nodes, M, M_L, dof_neighbors
    )

# Reorder solution vectors based on vertex indices
uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertextodof)
ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertextodof)
pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertextodof)

rel_errs_u = []
rel_errs_c = []
rel_errs_p = []
werrs_u = []
werrs_c = []
werrs_p = []

for i in range(num_steps):
    startU = (i + 1) * nodes
    endU = (i + 2) * nodes
    tU = (i + 1) * dt

    u_re = uk_re[startU:endU]
    c_re = ck_re[startU:endU]
    p_re = pk_re[startU:endU]

    u_ex = uex(tU, X, Y, e1, k1).reshape(nodes)
    c_ex = cex(tU, X, Y, e2, k2, c_lower, c_upper).reshape(nodes)
    p_ex = pex(tU, X, Y, e2, k2).reshape(nodes)

    E_u = np.linalg.norm(u_ex - u_re)
    E_c = np.linalg.norm(c_ex - c_re)
    E_p = np.linalg.norm(p_ex - p_re)

    norm_u_ex = np.linalg.norm(u_ex)
    norm_c_ex = np.linalg.norm(c_ex)
    norm_p_ex = np.linalg.norm(p_ex)

    RE_u = E_u / norm_u_ex if norm_u_ex > 0 else np.nan
    RE_c = E_c / norm_c_ex if norm_c_ex > 0 else np.nan
    RE_p = E_p / norm_p_ex if norm_p_ex > 0 else np.nan

    WE_u = deltax * E_u
    WE_c = deltax * E_c
    WE_p = deltax * E_p

    rel_errs_u.append(RE_u)
    rel_errs_c.append(RE_c)
    rel_errs_p.append(RE_p)
    werrs_u.append(WE_u)
    werrs_c.append(WE_c)
    werrs_p.append(WE_p)

time_points = np.arange(1, num_steps + 1) * dt
space_time_dof_3vars = 3 * (num_steps + 1) * nodes

summary = {
    "stop_crit": float(stop_crit),
    "stop_crit2": float(stop_crit2),
    "pgd_iterations": int(it),
    "armijo_iters": armijo_iters,
    "armijo_min": int(min(armijo_iters)) if armijo_iters else None,
    "armijo_max": int(max(armijo_iters)) if armijo_iters else None,
    "armijo_mean": float(np.mean(armijo_iters)) if armijo_iters else None,
    "armijo_total": int(sum(armijo_iters)) if armijo_iters else None,
    "max_rel_err_u": float(np.nanmax(rel_errs_u)),
    "max_rel_err_c": float(np.nanmax(rel_errs_c)),
    "max_rel_err_p": float(np.nanmax(rel_errs_p)),
    "max_werr_u": float(max(werrs_u)),
    "max_werr_c": float(max(werrs_c)),
    "max_werr_p": float(max(werrs_p)),
    "wall_seconds": float(wall_seconds),
    "space_time_dof_3vars": int(space_time_dof_3vars),
}

save_hpc_outputs(run_out_dir, params, summary)

table_header = (
    "run_name,deltax,dt,T,num_steps,nodes,space_time_dof_3vars,"
    "u_error,c_error,p_error,pgd_iters,armijo_mean,armijo_total,wall_seconds\n"
)
table_row = (
    "{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
        run_name,
        deltax,
        dt,
        T,
        num_steps,
        nodes,
        space_time_dof_3vars,
        max(werrs_u),
        max(werrs_c),
        max(werrs_p),
        it,
        np.mean(armijo_iters) if armijo_iters else np.nan,
        sum(armijo_iters) if armijo_iters else 0,
        wall_seconds,
    )
)

with open(run_out_dir / "table_row.csv", "w") as f:
    f.write(table_header)
    f.write(table_row)

print("\nThe script has finished running.\n")
print("Saved outputs to {}".format(run_out_dir))
print(
    "SC1 (c): {}\nSC2 (cost functional): {}\nPGD iterations: {}\ndx={}\n".format(
        stop_crit, stop_crit2, it, deltax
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
print("\nMax. of relative errors")
print("u: {}".format(np.nanmax(rel_errs_u)))
print("c: {}".format(np.nanmax(rel_errs_c)))
print("p: {}".format(np.nanmax(rel_errs_p)))
print("\nMax of weighted errors")
print("u: {}".format(max(werrs_u)))
print("c: {}".format(max(werrs_c)))
print("p: {}".format(max(werrs_p)))
