from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

import csv
import time
from warnings import warn

import dolfin as df
import numpy as np

from fct.algorithm import find_node_neighbours, fct_solve, row_lump
from nonlinear.data import get_target_source_expression
from nonlinear.initial_conditions import get_initial_conditon as nonlinear_equation_IC
from nonlinear.parameters import get_parameters as get_nonlinear_eqns_params
from nonlinear.solver import plot_nonlinear_solution
from shared.assembly import assemble_sparse_lil
from shared.data import extract_data, import_data_final
from shared.fenics_utils import vec_to_function
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q
from shared.objective import cost_functional
from shared.optimization import armijo_line_search_ref
from shared.plotting import plot_progress

# ----------------------------------------------------------------------------
# Script to solve the PDECO problem with nonlinear advection equation
# ----------------------------------------------------------------------------
# Solves the PDECO problem below with projected gradient descent method and FCT.
# Cost functional:

# min_c 1/2*||u(T) - û_{T_data}||² + β/2*||c||² (L²-norms over Ω and Ω × [0,T])
# subject to:
#   u_t + ∇⋅(-d_u*∇u + w*u) - u + (1/3)*u³ = c      in Ω × [0,T]
#                           (-d_u*∇u + w*u)⋅n = 0      on ∂Ω × [0,T]
#                                        u(0) = u0(x)  in Ω
#                                       c in [ca,cb]
# where w is a velocity/wind vector satisfying:
#   ∇⋅w = 0  in Ω × [0,T]
#   w⋅n = 0  on ∂Ω × [0,T]

# Additional optimality conditions:
# - Adjoint equation, BC and final-time condition
#   -p_t + ∇⋅(-d_u*∇p - w*p) + u²*p - p = 0          in Ω × [0,T]
#                                     ∇p⋅n = 0          on ∂Ω × [0,T]
#                                     p(T) = û_T - u(T)  in Ω
# - Gradient equation:             β*c - p = 0          in Ω × [0,T]
# ---------------------------------------------------------------------------


def generate_target_pattern_data(target_path, target_name, T_data, dt, V, nodes, u0, dof_neighbors):
    """
    Generate synthetic target data by solving the nonlinear state equation with
    a fixed sinusoidal source pattern.
    """
    source_fun = get_target_source_expression()

    target_steps = round(T_data / dt)
    target_state = np.zeros((target_steps + 1) * nodes)
    target_state[:nodes] = u0.copy()
    control = np.zeros((target_steps + 1) * nodes)

    target_state, _ = solve_nonlinear_equation(
        control,
        target_state,
        None,
        V,
        nodes,
        target_steps,
        dt,
        dof_neighbors,
        control_fun=source_fun,
    )
    output_file = target_path / f"{target_name}.csv"
    target_state.tofile(str(output_file), sep=",")
    print(f"Generated synthetic target trajectory in {output_file}")


def solve_nonlinear_equation(
    control,
    var1,
    var2,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    control_fun=None,
    show_plots=False,
    vertex_to_dof=None,
):
    """
    Solve the nonlinear state equation with FCT.

    The control is time-dependent in the PDECO setting, so the control slice at
    each time step is assembled separately unless an external `control_fun` is
    provided for data generation.
    """
    if var2 is not None:
        warn("Warning: 'var2' is not None. Ensure this is intentional.")

    d_u, _, wind = get_nonlinear_eqns_params()
    u = df.TrialFunction(V)
    v = df.TestFunction(V)

    M = assemble_sparse_lil(u * v * df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    A_adv = assemble_sparse_lil(df.dot(wind, df.grad(v)) * u * df.dx)

    # Reset the time history while keeping the initial condition.
    state = var1.copy()
    state[nodes:] = 0.0

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes
        print('t=', round(i*dt,5))

        var1_n = state[start - nodes : start]
        var1_n_fun = vec_to_function(var1_n, V)
        control_t_fun = control_fun if control_fun is not None else vec_to_function(control[start:end], V)

        M_u2 = assemble_sparse_lil(var1_n_fun**2 * u * v * df.dx)
        non_flux_mat = -M + (1.0 / 3.0) * M_u2
        rhs = np.asarray(df.assemble(control_t_fun * v * df.dx))

        state[start:end] = fct_solve(
            d_u * Ad,
            -A_adv,
            rhs,
            var1_n,
            dt,
            nodes,
            M,
            M_lumped,
            dof_neighbors,
            non_flux_mat=non_flux_mat,
        )

    return state, None


def solve_adjoint_nonlinear_equation(
    uk,
    uhat_T,
    pk,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
):
    """
    Solve the nonlinear adjoint equation with FCT.
    """
    d_u, _, wind = get_nonlinear_eqns_params()
    u = df.TrialFunction(V)
    v = df.TestFunction(V)

    M = assemble_sparse_lil(u * v * df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    A_adv = assemble_sparse_lil(df.dot(wind, df.grad(v)) * u * df.dx)

    adjoint = pk.copy()
    adjoint[num_steps * nodes :] = uhat_T - uk[num_steps * nodes :]

    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes
        print('t=', round(i*dt,5))

        pk_np1 = adjoint[end : end + nodes]
        uk_n_fun = vec_to_function(uk[start:end], V)

        M_u2 = assemble_sparse_lil(uk_n_fun**2 * u * v * df.dx)
        non_flux_mat = M_u2 - M
        rhs = np.zeros(nodes)

        adjoint[start:end] = fct_solve(
            d_u * Ad,
            A_adv,
            rhs,
            pk_np1,
            dt,
            nodes,
            M,
            M_lumped,
            dof_neighbors,
            non_flux_mat=non_flux_mat,
        )

    return adjoint


# ---------------------------- General Parameters ----------------------------
a1, a2 = 0, 1
dx = 0.025
intervals = round((a2 - a1) / dx)

dt = 0.001
T_optim = 1
num_steps = round(T_optim / dt)

produce_plots = True
optim = "finaltime" # only run for finaltime

# ---------------------------- PDECO parameters ------------------------------
beta = 1e-1

# Box constraints for c
c_lower = -1
c_upper = 1

d_u, speed, _ = get_nonlinear_eqns_params()
peclet_number = float(abs(speed) * dx / (2 * d_u))

# --------------------- Gradient descent parameters --------------------------
tol = 1e-4
max_iter_armijo = 5
max_iter_GD = 50

# ----------------------- Input & Output file paths --------------------------
script_dir = Path.cwd().parent
repo_dir = script_dir.parent
T_data = 1
target_data_path = repo_dir / "data" / f"NL_FCT_Du{d_u}_T{T_data}_dx_{dx}_dt_{dt}"
target_data_file_name = "NL_FCT"
target_file_T = target_data_path / f"{target_data_file_name}_T{T_data}.csv"
target_file_AT = target_data_path / f"{target_data_file_name}.csv"

out_folder_name = f"NL_FCT_FT_T{T_optim}_Tdata{T_data}_b{beta}_c_{c_lower}_to_{c_upper}_tol{tol}"
out_folder_name = out_folder_name.replace(".", "p")
out_folder = repo_dir / "outputs" / out_folder_name
target_data_path.mkdir(parents=True, exist_ok=True)
out_folder.mkdir(parents=True, exist_ok=True)

print(
    f"dx={dx}, dt={dt}, T_optim={T_optim}, T_data={T_data}, beta={beta}, "
    f"c_lower={c_lower}, c_upper={c_upper}"
)
print(f"d_u={d_u}, speed={speed}")
print(f"Mesh Peclet number: {peclet_number}")
print(f"tol={tol}, max_iter_GD={max_iter_GD}, max_iter_armijo={max_iter_armijo}")

# ------------------------------ Initialization ------------------------------
mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
sqnodes = int(np.sqrt(nodes))
vertex_to_dof = df.vertex_to_dof_map(V)

u = df.TrialFunction(V)
v = df.TestFunction(V)

M = assemble_sparse_lil(u * v * df.dx)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertex_to_dof)

u0 = nonlinear_equation_IC(a1, a2, dx, nodes, vertex_to_dof) # stripes

if not target_file_T.exists():
    if not target_file_AT.exists():
        generate_target_pattern_data(
            target_data_path,
            target_data_file_name,
            T_data,
            dt,
            V,
            nodes,
            u0,
            dof_neighbors,
        )
    # Extract the snapshot at T=T_data to be used as a target
    extract_data(target_data_path, target_data_file_name, T_data, dt, nodes, vertex_to_dof)

uhat_T_re, uhat_T = import_data_final(target_file_T, nodes, vertex_to_dof)

# ----------------- Initialize gradient descent variables --------------------
vec_length = (num_steps + 1) * nodes

ck = np.zeros(vec_length)

uk = np.zeros(vec_length)
uk[:nodes] = u0
uk, _ = solve_nonlinear_equation(
    ck, uk, None, V, nodes, num_steps, dt, dof_neighbors
)

pk = np.zeros(vec_length)
pk = solve_adjoint_nonlinear_equation(
    uk, uhat_T, pk, V, nodes, num_steps, dt, dof_neighbors
)

cost_fun_old = cost_functional(uk, uhat_T, ck, num_steps, dt, M, beta, optim)
cost_fun_new = (2 + tol) * cost_fun_old
stop_crit = np.inf
cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)

it = 0
cost_fun_vals, cost_fidel_vals, cost_c_vals, armijo_its = ([] for _ in range(4))
cost_fun_vals.append(cost_fun_old)

start_time = time.time()

##############################################################################
# ------------------------ PROJECTED GRADIENT DESCENT ------------------------
##############################################################################
while stop_crit >= tol and it < max_iter_GD:
    print(f"\nIteration: {it}")

    ck_old = ck.copy()
    dk = -(beta * ck - pk)

    print("Starting Armijo line search...")
    uk, ck, iters = armijo_line_search_ref(
        uk,
        ck,
        dk,
        uhat_T,
        num_steps,
        dt,
        c_lower,
        c_upper,
        beta,
        cost_fun_old,
        nodes,
        optim,
        V,
        M=M,
        dof_neighbors=dof_neighbors,
        pde_solver=solve_nonlinear_equation,
        max_iter=max_iter_armijo,
    )

    pk = solve_adjoint_nonlinear_equation(
        uk, uhat_T, pk, V, nodes, num_steps, dt, dof_neighbors
    )

    if iters == max_iter_armijo:
        print("Armijo line search failed to find an acceptable step. Exiting...")
        break

    cost_fun_new = cost_functional(uk, uhat_T, ck, num_steps, dt, M, beta, optim)
    cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)
    control_norm_sq = l2_norm_sq_q(ck_old, num_steps, dt, M, "right")
    if control_norm_sq > 0:
        stop_crit = np.sqrt(
            l2_norm_sq_q(ck - ck_old, num_steps, dt, M, "right")
            / control_norm_sq
        )
    else:
        stop_crit = np.inf
    eval_sim = (1 / T_optim) * (1 / ((a2 - a1) ** 2)) * l2_norm_sq_q(
        ck, num_steps, dt, M, "right"
    )

    print(f"cost_fun_new={cost_fun_new}")
    print(f"eval_sim={eval_sim}")
    print(f"control stop_crit={stop_crit}")
    print(f"cost stop_crit={cost_stop_crit}")
    print(f"PGD stop criterion after iteration {it}: {stop_crit}")

    cost_fun_vals.append(cost_fun_new)
    cost_fidel_vals.append(l2_norm_sq_omega(uk[num_steps * nodes :] - uhat_T, M))
    cost_c_vals.append(l2_norm_sq_q(ck, num_steps, dt, M, "right"))
    armijo_its.append(iters)

    if produce_plots is True:
        plot_nonlinear_solution(
            uk,
            pk,
            ck,
            uhat_T_re,
            T_data,
            it,
            nodes,
            num_steps,
            dt,
            str(out_folder),
            vertex_to_dof,
        )

    plot_progress(cost_fun_vals, cost_fidel_vals, cost_c_vals, it, str(out_folder))

    it += 1
    cost_fun_old = cost_fun_new

# --------------------------- Save results -----------------------------------
end_time = time.time()
simulation_duration = end_time - start_time

eval_sim = (1 / T_optim) * (1 / ((a2 - a1) ** 2)) * l2_norm_sq_q(
    ck, num_steps, dt, M, "right"
)
misfit_norm = l2_norm_sq_omega(uk[num_steps * nodes :] - uhat_T, M)

uk.tofile(str(out_folder / "NL_u.csv"), sep=",")
ck.tofile(str(out_folder / "NL_c.csv"), sep=",")
pk.tofile(str(out_folder / "NL_p.csv"), sep=",")

print(f"\nExit:\nFinal stopping criterion: {stop_crit} \nIterations: {it}")
print("Armijo iterations:", armijo_its)
print("Solutions saved to:", out_folder)
print("||u(T) - û_T|| in L^2(Ω)^2 :", misfit_norm)
print("Average control in L^2(Q)^2:", eval_sim)
print(f"Final cost functional value for Ω × [0,{T_optim}]:", cost_fun_new)
print("Mesh Peclet number:", peclet_number)


# ------------ Cost functional over [0,T_optim] using c_true, ----------------
# ---- corresponding u calculated over [0,T_optim], and uhat at T_data  ------
source_fun = get_target_source_expression()
source_vector = df.interpolate(source_fun, V).vector().get_local()
num_steps_data = round(T_data / dt)
source_vector_td = np.tile(source_vector, num_steps + 1)
source_vector_td_T_data = np.tile(source_vector, num_steps_data + 1)
c_true_L2_T_data = l2_norm_sq_q(source_vector_td_T_data, num_steps_data, dt, M, "right")
reg_c_true = beta / 2 * l2_norm_sq_q(source_vector_td, num_steps, dt, M, "right")
reg_c_num = beta / 2 * l2_norm_sq_q(ck, num_steps, dt, M, "right")

u_ctrue, _ = solve_nonlinear_equation(
    np.zeros(nodes),
    uk,
    None,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    control_fun=source_fun,
    show_plots=False,
    vertex_to_dof=vertex_to_dof,
)

jtilde_true = cost_functional(
    u_ctrue,
    uhat_T,
    source_vector_td,
    num_steps,
    dt,
    M,
    beta,
    optim,
)

print(f"Cost functional with c_true over [0,{T_optim}], {T_data=}, {beta=}:",
      jtilde_true)

print(f"β/2 *||c_num|| in L^2-norm^2 over Ω × [0,{T_optim}]:", reg_c_num)
print(f"β/2 *||c_true|| in L^2-norm^2 over Ω × [0,{T_optim}]:", reg_c_true)

data = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "Sim. duration": round(simulation_duration, 2),
    "T": T_optim,
    "T_data": T_data,
    "beta": beta,
    "peclet_number": peclet_number,
    "tol": tol,
    "C_ad": f"[{c_lower}, {c_upper}]",
    "it_PGD": it,
    "it_A": armijo_its,
    "mean it_A": np.mean(armijo_its),
    "Mean c. in L^2(Q)^2": eval_sim,
    "Misfit norm": misfit_norm,
    "Reg c_num": reg_c_num,
    "Reg c_true": reg_c_true,
    "J_num": cost_fun_new,
    "Jtilde_true": jtilde_true,
    "diff_J": jtilde_true - cost_fun_new,
    "out_folder_name": out_folder_name,
}

csv_file_path = repo_dir / "NL_FT_simulation_results.csv"
file_exists = csv_file_path.exists()

with csv_file_path.open(mode="a", newline="") as csv_file:
    fieldnames = [
        "timestamp",
        "Sim. duration",
        "T",
        "T_data",
        "beta",
        "peclet_number",
        "tol",
        "it_PGD",
        "it_A",
        "mean it_A",
        "C_ad",
        "Mean c. in L^2(Q)^2",
        "Misfit norm",
        "Reg c_num",
        "Reg c_true",
        "J_num",
        "Jtilde_true",
        "diff_J",
        "out_folder_name",
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

    if not file_exists:
        writer.writeheader()

    writer.writerow(data)
