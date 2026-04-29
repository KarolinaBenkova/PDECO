from pathlib import Path
import argparse
import json
import sys
import time
from warnings import warn

import dolfin as df
import numpy as np

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
sys.path.insert(0, str(project_dir / "src"))

from fct.algorithm import find_node_neighbours, fct_solve, row_lump
from nonlinear.data import get_target_source_expression
from nonlinear.initial_conditions import get_initial_conditon as nonlinear_equation_IC
from nonlinear.parameters import get_parameters as get_nonlinear_eqns_params
from shared.assembly import assemble_sparse_lil
from shared.data import import_data_final
from shared.fenics_utils import vec_to_function
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q
from shared.objective import cost_functional
from shared.optimization_HPC import armijo_line_search_ref


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the nonlinear FCT-PGD final-time PDECO problem on HPC."
    )
    parser.add_argument("--dx", type=float, default=0.025, help="Spatial mesh size.")
    parser.add_argument("--dt", type=float, default=0.001, help="Time step size.")
    parser.add_argument("--T-optim", type=float, default=1.0, help="Optimization horizon.")
    parser.add_argument("--T-data", type=float, default=1.0, help="Target observation time.")
    parser.add_argument("--beta", type=float, default=1e-1, help="Regularization parameter.")
    parser.add_argument("--c-lower", type=float, default=-1.0, help="Lower control bound.")
    parser.add_argument("--c-upper", type=float, default=1.0, help="Upper control bound.")
    parser.add_argument("--tol", type=float, default=1e-4, help="PGD stopping tolerance.")
    parser.add_argument("--max-iter-armijo", type=int, default=5, help="Maximum Armijo iterations.")
    parser.add_argument("--max-iter-gd", type=int, default=50, help="Maximum PGD iterations.")
    return parser.parse_args()


def format_time_label(value):
    return "{:g}".format(value)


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
    """
    del show_plots, vertex_to_dof
    if var2 is not None:
        warn("Warning: 'var2' is not None. Ensure this is intentional.")

    d_u, _, wind = get_nonlinear_eqns_params()
    u = df.TrialFunction(V)
    v = df.TestFunction(V)

    M = assemble_sparse_lil(u * v * df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    A_adv = assemble_sparse_lil(df.dot(wind, df.grad(v)) * u * df.dx)

    state = var1.copy()
    state[nodes:] = 0.0

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes

        var1_n = state[start - nodes : start]
        var1_n_fun = vec_to_function(var1_n, V)
        if control_fun is not None:
            control_t_fun = control_fun
        else:
            control_t_fun = vec_to_function(control[start:end], V)

        M_u2 = assemble_sparse_lil(var1_n_fun ** 2 * u * v * df.dx)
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


def solve_adjoint_nonlinear_equation(uk, uhat_T, pk, V, nodes, num_steps, dt, dof_neighbors):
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

        pk_np1 = adjoint[end : end + nodes]
        uk_n_fun = vec_to_function(uk[start:end], V)

        M_u2 = assemble_sparse_lil(uk_n_fun ** 2 * u * v * df.dx)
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


def save_hpc_outputs(run_out_dir, params, summary, arrays):
    with open(str(run_out_dir / "parameters.json"), "w") as f:
        json.dump(params, f, indent=2, sort_keys=True)
    with open(str(run_out_dir / "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    for name, array in arrays.items():
        np.save(str(run_out_dir / "{}.npy".format(name)), array)


args = parse_args()

a1 = 0.0
a2 = 1.0
dx = args.dx
intervals = round((a2 - a1) / dx)

dt = args.dt
T_optim = args.T_optim
T_data = args.T_data
num_steps = round(T_optim / dt)
optim = "finaltime"

beta = args.beta
c_lower = args.c_lower
c_upper = args.c_upper
tol = args.tol
max_iter_armijo = args.max_iter_armijo
max_iter_GD = args.max_iter_gd

d_u, speed, _ = get_nonlinear_eqns_params()
peclet_number = float(abs(speed) * dx / (2.0 * d_u))

data_folder_name = "NL_FCT_Du{}_T{}_dx{}_dt{}".format(d_u, T_data, dx, dt)
data_folder_name = data_folder_name.replace(".", "p")
target_data_path = project_dir / "data" / data_folder_name
target_data_file_name = "NL_FCT"
target_file = target_data_path / "{}_T{}.csv".format(
    target_data_file_name, format_time_label(T_data)
)
target_data_path.mkdir(parents=True, exist_ok=True)

out_root = project_dir / "outputs" / "nonlinear_FCT_PDECO_hpc"
out_root.mkdir(parents=True, exist_ok=True)
run_name = "NL_FCT_FT_T{}_Tdata{}_b{}_c{}_to{}_tol{}".format(
    T_optim, T_data, beta, c_lower, c_upper, tol
)
run_name = run_name.replace(".", "p")
run_out_dir = out_root / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)

print(
    "dx={}, dt={}, T_optim={}, T_data={}, beta={}, c_lower={}, c_upper={}".format(
        dx, dt, T_optim, T_data, beta, c_lower, c_upper
    )
)
print("d_u={}, speed={}".format(d_u, speed))
print("Mesh Peclet number: {}".format(peclet_number))
print(
    "tol={}, max_iter_GD={}, max_iter_armijo={}".format(
        tol, max_iter_GD, max_iter_armijo
    )
)

mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
vertex_to_dof = df.vertex_to_dof_map(V)

u = df.TrialFunction(V)
v = df.TestFunction(V)
M = assemble_sparse_lil(u * v * df.dx)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertex_to_dof)
u0 = nonlinear_equation_IC(a1, a2, dx, nodes, vertex_to_dof)

if not target_file.exists():
    raise FileNotFoundError(
        "Expected target snapshot file '{}' to exist. Transfer the precomputed "
        "target file to the HPC data directory before running.".format(target_file)
    )

uhat_T_re, uhat_T = import_data_final(target_file, nodes, vertex_to_dof)

vec_length = (num_steps + 1) * nodes
ck = np.zeros(vec_length)

uk = np.zeros(vec_length)
uk[:nodes] = u0
uk, _ = solve_nonlinear_equation(ck, uk, None, V, nodes, num_steps, dt, dof_neighbors)

pk = np.zeros(vec_length)
pk = solve_adjoint_nonlinear_equation(uk, uhat_T, pk, V, nodes, num_steps, dt, dof_neighbors)

cost_fun_old = cost_functional(uk, uhat_T, ck, num_steps, dt, M, beta, optim)
cost_fun_new = (2.0 + tol) * cost_fun_old
stop_crit = np.inf
cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)

it = 0
cost_fun_vals = [float(cost_fun_old)]
cost_fidel_vals = []
cost_c_vals = []
armijo_its = []
cost_stop_vals = [float(cost_stop_crit)]
control_stop_vals = []

run_start_time = time.time()

while stop_crit >= tol and it < max_iter_GD:
    print("\nIteration: {}".format(it))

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

    pk = solve_adjoint_nonlinear_equation(uk, uhat_T, pk, V, nodes, num_steps, dt, dof_neighbors)

    if iters == max_iter_armijo:
        print("Armijo line search failed to find an acceptable step. Exiting...")
        break

    cost_fun_new = cost_functional(uk, uhat_T, ck, num_steps, dt, M, beta, optim)
    cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)
    control_norm_sq = l2_norm_sq_q(ck_old, num_steps, dt, M, "right")
    if control_norm_sq > 0:
        stop_crit = np.sqrt(
            l2_norm_sq_q(ck - ck_old, num_steps, dt, M, "right") / control_norm_sq
        )
    else:
        stop_crit = np.inf

    eval_sim = (1.0 / T_optim) * (1.0 / ((a2 - a1) ** 2)) * l2_norm_sq_q(
        ck, num_steps, dt, M, "right"
    )

    print("cost_fun_new={}".format(cost_fun_new))
    print("eval_sim={}".format(eval_sim))
    print("control stop_crit={}".format(stop_crit))
    print("cost stop_crit={}".format(cost_stop_crit))
    print("PGD stop criterion after iteration {}: {}".format(it, stop_crit))

    cost_fun_vals.append(float(cost_fun_new))
    cost_fidel_vals.append(
        float(l2_norm_sq_omega(uk[num_steps * nodes :] - uhat_T, M))
    )
    cost_c_vals.append(float(l2_norm_sq_q(ck, num_steps, dt, M, "right")))
    armijo_its.append(int(iters))
    cost_stop_vals.append(float(cost_stop_crit))
    control_stop_vals.append(float(stop_crit))

    it += 1
    cost_fun_old = cost_fun_new

wall_seconds = time.time() - run_start_time

eval_sim = (1.0 / T_optim) * (1.0 / ((a2 - a1) ** 2)) * l2_norm_sq_q(
    ck, num_steps, dt, M, "right"
)
misfit_norm = float(l2_norm_sq_omega(uk[num_steps * nodes :] - uhat_T, M))

source_fun = get_target_source_expression()
source_vector = df.interpolate(source_fun, V).vector().get_local()
source_vector_td = np.tile(source_vector, num_steps + 1)
reg_c_true = float(beta / 2.0 * l2_norm_sq_q(source_vector_td, num_steps, dt, M, "right"))
reg_c_num = float(beta / 2.0 * l2_norm_sq_q(ck, num_steps, dt, M, "right"))

u_ctrue, _ = solve_nonlinear_equation(
    np.zeros(vec_length),
    uk,
    None,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    control_fun=source_fun,
)

jtilde_true = float(
    cost_functional(
        u_ctrue,
        uhat_T,
        source_vector_td,
        num_steps,
        dt,
        M,
        beta,
        optim,
    )
)

print(
    "Cost functional with c_true over [0,{}], T_data={}, beta={}: {}".format(
        T_optim, T_data, beta, jtilde_true
    )
)

print("Armijo iterations: {}".format(armijo_its))
print("Solutions saved to: {}".format(run_out_dir))
print("||u(T_optim) - uhat(T_data)|| in L^2(Omega)^2 : {}".format(misfit_norm))
print("Average control in L^2(Q)^2: {}".format(eval_sim))
print("Final cost functional value for Omega x [0,{}]: {}".format(T_optim, cost_fun_new))
print("beta/2 * ||c_num||^2 over Omega x [0,{}]: {}".format(T_optim, reg_c_num))
print("beta/2 * ||c_true||^2 over Omega x [0,{}]: {}".format(T_optim, reg_c_true))
print("Mesh Peclet number: {}".format(peclet_number))

params = {
    "a1": a1,
    "a2": a2,
    "dx": dx,
    "intervals": intervals,
    "dt": dt,
    "T_optim": T_optim,
    "T_data": T_data,
    "num_steps": num_steps,
    "beta": beta,
    "c_lower": c_lower,
    "c_upper": c_upper,
    "d_u": d_u,
    "speed": speed,
    "peclet_number": peclet_number,
    "tol": tol,
    "max_iter_armijo": max_iter_armijo,
    "max_iter_GD": max_iter_GD,
    "optim": optim,
    "nodes": nodes,
}

summary = {
    "stop_crit": float(stop_crit),
    "cost_stop_crit": float(cost_stop_crit),
    "pgd_iterations": int(it),
    "armijo_iters": armijo_its,
    "armijo_min": int(min(armijo_its)) if armijo_its else None,
    "armijo_max": int(max(armijo_its)) if armijo_its else None,
    "armijo_mean": float(np.mean(armijo_its)) if armijo_its else None,
    "armijo_total": int(sum(armijo_its)) if armijo_its else None,
    "final_cost": float(cost_fun_new),
    "misfit_norm": float(misfit_norm),
    "reg_c_num": reg_c_num,
    "reg_c_true": reg_c_true,
    "jtilde_true": jtilde_true,
    "diff_J": float(jtilde_true - cost_fun_new),
    "mean_control_l2q_sq": float(eval_sim),
    "peclet_number": peclet_number,
    "wall_seconds": float(wall_seconds),
    "out_folder_name": run_name,
}

arrays = {
    "uk": uk,
    "ck": ck,
    "pk": pk,
    "uhat_T": uhat_T,
    "uhat_T_re": uhat_T_re,
    "u0": u0,
    "cost_fun_vals": np.asarray(cost_fun_vals),
    "cost_fidel_vals": np.asarray(cost_fidel_vals),
    "cost_c_vals": np.asarray(cost_c_vals),
    "armijo_iters": np.asarray(armijo_its),
    "cost_stop_vals": np.asarray(cost_stop_vals),
    "control_stop_vals": np.asarray(control_stop_vals),
    "source_vector_td": source_vector_td,
    "u_ctrue": u_ctrue,
}

save_hpc_outputs(run_out_dir, params, summary, arrays)
