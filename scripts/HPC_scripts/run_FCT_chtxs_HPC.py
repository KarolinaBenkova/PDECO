from pathlib import Path
import argparse
import faulthandler
import json
import sys
import time
import traceback

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the chemotaxis FCT-PGD PDECO problem on HPC."
    )
    parser.add_argument("--dx", type=float, default=0.025, help="Spatial mesh size.")
    parser.add_argument("--dt", type=float, default=0.001, help="Time step size.")
    parser.add_argument("--T-optim", type=float, default=0.1, help="Optimization horizon.")
    parser.add_argument(
        "--T-data",
        type=float,
        default=5.0,
        help="Final time label of the precomputed all-time target trajectory.",
    )
    parser.add_argument(
        "--optim",
        choices=["alltime", "finaltime"],
        default="alltime",
        help="Optimization target type.",
    )
    parser.add_argument("--beta", type=float, default=1e-3, help="Regularization parameter.")
    parser.add_argument("--c-lower", type=float, default=0.0, help="Lower control bound.")
    parser.add_argument("--c-upper", type=float, default=20.0, help="Upper control bound.")
    parser.add_argument("--tol", type=float, default=1e-4, help="PGD stopping tolerance.")
    parser.add_argument("--max-iter-armijo", type=int, default=5, help="Maximum Armijo iterations.")
    parser.add_argument("--max-iter-gd", type=int, default=50, help="Maximum PGD iterations.")
    parser.add_argument("--armijo-gamma", type=float, default=1e-4, help="Armijo decrease parameter.")
    parser.add_argument("--armijo-s0", type=float, default=1.0, help="Initial Armijo step size.")
    parser.add_argument("--rescaling", type=float, default=1.0 / 10.0, help="Control rescaling.")
    return parser.parse_args()


def format_time_label(value):
    return "{:g}".format(value)


def save_hpc_outputs(run_out_dir, params, summary, arrays):
    with open(str(run_out_dir / "parameters.json"), "w") as f:
        json.dump(params, f, indent=2, sort_keys=True)
    with open(str(run_out_dir / "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    for name, array in arrays.items():
        np.save(str(run_out_dir / "{}.npy".format(name)), array)


def install_crash_logger(run_out_dir):
    crash_file = run_out_dir / "crash_traceback.txt"
    fault_file = open(str(run_out_dir / "fault_traceback.txt"), "w")
    faulthandler.enable(file=fault_file, all_threads=True)

    def log_exception(exc_type, exc_value, exc_traceback):
        try:
            formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
            with open(str(crash_file), "w") as f:
                f.write(formatted)
        except Exception:
            pass
        try:
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
        except Exception:
            pass

    sys.excepthook = log_exception
    return fault_file


def write_stage(run_out_dir, message):
    with open(str(run_out_dir / "last_stage.txt"), "w") as f:
        f.write(message + "\n")


def save_solution_checkpoint(run_out_dir, uk, vk, ck, pk, qk):
    np.save(str(run_out_dir / "uk.npy"), uk)
    np.save(str(run_out_dir / "vk.npy"), vk)
    np.save(str(run_out_dir / "ck.npy"), ck)
    np.save(str(run_out_dir / "pk.npy"), pk)
    np.save(str(run_out_dir / "qk.npy"), qk)


def load_target_data(target_file, nodes, vertex_to_dof, num_steps, optim):
    if optim == "alltime":
        return import_data_final(
            target_file, nodes, vertex_to_dof, num_steps=num_steps, time_dep=True
        )
    return import_data_final(
        target_file, nodes, vertex_to_dof, num_steps=num_steps, time_dep=False
    )


def compute_misfit_norms(uk, vk, uhat, vhat, optim, nodes, num_steps, dt, M):
    if optim == "alltime":
        return (
            float(l2_norm_sq_q(uk - uhat, num_steps, dt, M, "left")),
            float(l2_norm_sq_q(vk - vhat, num_steps, dt, M, "left")),
        )
    return (
        float(l2_norm_sq_omega(uk[num_steps * nodes :] - uhat, M)),
        float(l2_norm_sq_omega(vk[num_steps * nodes :] - vhat, M)),
    )


args = parse_args()

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
sys.path.insert(0, str(project_dir / "src"))

import dolfin as df

from chemotaxis.parameters import get_parameters as get_chtxs_sys_params
from chemotaxis.solver import chtxs_sys_IC, solve_adjoint_chtxs_system, solve_chtxs_system
from fct.algorithm import find_node_neighbours
from shared.assembly import assemble_sparse_lil
from shared.data import import_data_final
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q
from shared.objective import cost_functional
from shared.optimization_HPC import armijo_line_search_ref

a1 = 0.0
a2 = 1.0
dx = args.dx
intervals = round((a2 - a1) / dx)

dt = args.dt
T_optim = args.T_optim
T_data = args.T_data
num_steps = round(T_optim / dt)
optim = args.optim
optim_tag = "AT" if optim == "alltime" else "FT"

beta = args.beta
c_lower = args.c_lower
c_upper = args.c_upper
tol = args.tol
max_iter_armijo = args.max_iter_armijo
max_iter_GD = args.max_iter_gd
armijo_gamma = args.armijo_gamma
armijo_s0 = args.armijo_s0
rescaling = args.rescaling

delta, Dm, Df, chi, true_control, eta = get_chtxs_sys_params()
true_control *= rescaling
peclet_number = float(chi * dx / (2.0 * Dm))

data_folder_name = "Chtxs_data_dx{}_dt{}".format(dx, dt)
target_data_path = project_dir / "data" / data_folder_name
target_time_label = format_time_label(T_data)
target_file_u = target_data_path / "chtxs_m_t{}.csv".format(target_time_label)
target_file_v = target_data_path / "chtxs_f_t{}.csv".format(target_time_label)

out_root = project_dir / "outputs" / "chtxs_FCT_PDECO_hpc"
out_root.mkdir(parents=True, exist_ok=True)
run_name = "Chtxs_FCT_{}_T{}_Tdata{}_b{}_c{}_to{}_tol{}".format(
    optim_tag, T_optim, T_data, beta, c_lower, c_upper, tol
)
run_name = run_name.replace(".", "p")
run_out_dir = out_root / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)
fault_log_file = install_crash_logger(run_out_dir)
write_stage(run_out_dir, "created output directory")

print(
    "dx={}, dt={}, T_optim={}, T_data={}, optim={}, beta={}, c_lower={}, c_upper={}".format(
        dx, dt, T_optim, T_data, optim, beta, c_lower, c_upper
    )
)
print("Dm={}, Df={}, delta={}, chi={}, eta={}, rescaling={}".format(Dm, Df, delta, chi, eta, rescaling))
print("Mesh Peclet proxy chi*dx/(2*Dm): {}".format(peclet_number))
print(
    "tol={}, max_iter_GD={}, max_iter_armijo={}, armijo_gamma={}, armijo_s0={}".format(
        tol, max_iter_GD, max_iter_armijo, armijo_gamma, armijo_s0
    )
)

if not target_file_u.exists() or not target_file_v.exists():
    raise FileNotFoundError(
        "Expected target trajectory files '{}' and '{}' to exist. Transfer the "
        "precomputed target files to the HPC data directory before running.".format(
            target_file_u, target_file_v
        )
    )

write_stage(run_out_dir, "building mesh and function space")
mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
vertex_to_dof = df.vertex_to_dof_map(V)
vec_length = (num_steps + 1) * nodes

u = df.TrialFunction(V)
w = df.TestFunction(V)
M = assemble_sparse_lil(u * w * df.dx)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertex_to_dof)
write_stage(run_out_dir, "building initial conditions")
u0, v0 = chtxs_sys_IC(a1, a2, dx, nodes, vertex_to_dof)

write_stage(run_out_dir, "loading target data")
uhat_re, uhat = load_target_data(target_file_u, nodes, vertex_to_dof, num_steps, optim)
vhat_re, vhat = load_target_data(target_file_v, nodes, vertex_to_dof, num_steps, optim)
expected_target_shape = (vec_length,) if optim == "alltime" else (nodes,)
if uhat.shape != expected_target_shape or vhat.shape != expected_target_shape:
    raise ValueError(
        "Expected target shape {} for optim='{}', got uhat={}, vhat={}.".format(
            expected_target_shape, optim, uhat.shape, vhat.shape
        )
    )


def solve_chtxs_system_with_rescaling(control, var1, var2, V, nodes, num_steps, dt, dof_neighbors):
    def progress_callback(step, message):
        write_stage(run_out_dir, "{} at time step {}".format(message, step))

    return solve_chtxs_system(
        control,
        var1,
        var2,
        V,
        nodes,
        num_steps,
        dt,
        dof_neighbors,
        progress_callback=progress_callback,
        rescaling=rescaling,
    )


ck = np.zeros(vec_length)

uk = np.zeros(vec_length)
vk = np.zeros(vec_length)
uk[:nodes] = u0
vk[:nodes] = v0
write_stage(run_out_dir, "initial state solve")
uk, vk = solve_chtxs_system_with_rescaling(ck, uk, vk, V, nodes, num_steps, dt, dof_neighbors)

pk = np.zeros(vec_length)
qk = np.zeros(vec_length)
write_stage(run_out_dir, "initial adjoint solve")
pk, qk = solve_adjoint_chtxs_system(
    uk,
    vk,
    uhat,
    vhat,
    pk,
    qk,
    ck,
    T_optim,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    optim,
    rescaling=rescaling,
)
save_solution_checkpoint(run_out_dir, uk, vk, ck, pk, qk)

cost_fun_old = cost_functional(
    uk, uhat, ck, num_steps, dt, M, beta, optim, var2=vk, var2_target=vhat
)
cost_fun_new = (2.0 + tol) * cost_fun_old
stop_crit = np.inf
cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)

it = 0
cost_fun_vals = [float(cost_fun_old)]
cost_fidel_vals_u = []
cost_fidel_vals_v = []
cost_c_vals = []
armijo_its = []
cost_stop_vals = [float(cost_stop_crit)]
control_stop_vals = []

run_start_time = time.time()

while stop_crit >= tol and it < max_iter_GD:
    write_stage(run_out_dir, "PGD iteration {}: descent direction and Armijo".format(it))
    print("\nIteration: {}".format(it))

    ck_old = ck.copy()
    dk = -(beta * ck - qk * uk / rescaling)
    dk[:nodes] = 0.0

    print("Starting Armijo line search...")
    uk, vk, ck, iters, armijo_accepted = armijo_line_search_ref(
        uk,
        ck,
        dk,
        uhat,
        num_steps,
        dt,
        c_lower,
        c_upper,
        beta,
        cost_fun_old,
        nodes,
        optim,
        V,
        dof_neighbors=dof_neighbors,
        M=M,
        var2=vk,
        var2_target=vhat,
        pde_solver=solve_chtxs_system_with_rescaling,
        max_iter=max_iter_armijo,
        gam=armijo_gamma,
        s0=armijo_s0,
        return_accepted=True,
    )

    if not armijo_accepted:
        print("Armijo line search failed to find an acceptable step. Exiting...")
        break

    write_stage(run_out_dir, "PGD iteration {}: adjoint solve".format(it))
    pk, qk = solve_adjoint_chtxs_system(
        uk,
        vk,
        uhat,
        vhat,
        pk,
        qk,
        ck,
        T_optim,
        V,
        nodes,
        num_steps,
        dt,
        dof_neighbors,
        optim,
        rescaling=rescaling,
    )

    cost_fun_new = cost_functional(
        uk, uhat, ck, num_steps, dt, M, beta, optim, var2=vk, var2_target=vhat
    )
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
    misfit_u, misfit_v = compute_misfit_norms(uk, vk, uhat, vhat, optim, nodes, num_steps, dt, M)
    cost_fidel_vals_u.append(float(misfit_u))
    cost_fidel_vals_v.append(float(misfit_v))
    cost_c_vals.append(float(l2_norm_sq_q(ck, num_steps, dt, M, "right")))
    armijo_its.append(int(iters))
    cost_stop_vals.append(float(cost_stop_crit))
    control_stop_vals.append(float(stop_crit))
    save_solution_checkpoint(run_out_dir, uk, vk, ck, pk, qk)

    it += 1
    cost_fun_old = cost_fun_new

write_stage(run_out_dir, "postprocessing true-control diagnostics")
wall_seconds = time.time() - run_start_time

eval_sim = (1.0 / T_optim) * (1.0 / ((a2 - a1) ** 2)) * l2_norm_sq_q(
    ck, num_steps, dt, M, "right"
)
misfit_norm_u, misfit_norm_v = compute_misfit_norms(
    uk, vk, uhat, vhat, optim, nodes, num_steps, dt, M
)

control_as_td_vector = true_control * np.ones(vec_length)
true_control_norm = l2_norm_sq_q(control_as_td_vector, num_steps, dt, M, "right")
reg_c_true = float(beta / 2.0 * true_control_norm)
reg_c_num = float(beta / 2.0 * l2_norm_sq_q(ck, num_steps, dt, M, "right"))

u_true = np.zeros(vec_length)
v_true = np.zeros(vec_length)
u_true[:nodes] = u0
v_true[:nodes] = v0
u_true, v_true = solve_chtxs_system_with_rescaling(
    control_as_td_vector, u_true, v_true, V, nodes, num_steps, dt, dof_neighbors
)
cost_fun_true = float(
    cost_functional(
        u_true,
        uhat,
        control_as_td_vector,
        num_steps,
        dt,
        M,
        beta,
        optim,
        var2=v_true,
        var2_target=vhat,
    )
)

print("Armijo iterations: {}".format(armijo_its))
print("Solutions saved to: {}".format(run_out_dir))
if optim == "alltime":
    print("||u - uhat|| in L^2(Q)^2 : {}".format(misfit_norm_u))
    print("||v - vhat|| in L^2(Q)^2 : {}".format(misfit_norm_v))
else:
    print("||u(T_optim) - uhat(T_optim)|| in L^2(Omega)^2 : {}".format(misfit_norm_u))
    print("||v(T_optim) - vhat(T_optim)|| in L^2(Omega)^2 : {}".format(misfit_norm_v))
print("Average control in L^2(Q)^2: {}".format(eval_sim))
print("Final cost functional value for Omega x [0,{}]: {}".format(T_optim, cost_fun_new))
print("beta/2 * ||c_num||^2 over Omega x [0,{}]: {}".format(T_optim, reg_c_num))
print("beta/2 * ||c_true||^2 over Omega x [0,{}]: {}".format(T_optim, reg_c_true))
print("J(c_true) over Omega x [0,{}]: {}".format(T_optim, cost_fun_true))

params = {
    "a1": a1,
    "a2": a2,
    "dx": dx,
    "intervals": intervals,
    "dt": dt,
    "T_optim": T_optim,
    "T_data": T_data,
    "target_time_label": target_time_label,
    "num_steps": num_steps,
    "optim": optim,
    "beta": beta,
    "c_lower": c_lower,
    "c_upper": c_upper,
    "delta": delta,
    "Dm": Dm,
    "Df": Df,
    "chi": chi,
    "eta": eta,
    "rescaling": rescaling,
    "true_control_scaled": true_control,
    "peclet_number": peclet_number,
    "tol": tol,
    "max_iter_armijo": max_iter_armijo,
    "max_iter_GD": max_iter_GD,
    "armijo_gamma": armijo_gamma,
    "armijo_s0": armijo_s0,
    "nodes": nodes,
    "target_file_u": str(target_file_u),
    "target_file_v": str(target_file_v),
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
    "misfit_norm_u": float(misfit_norm_u),
    "misfit_norm_v": float(misfit_norm_v),
    "reg_c_num": reg_c_num,
    "reg_c_true": reg_c_true,
    "jtilde_true": cost_fun_true,
    "diff_J": float(cost_fun_true - cost_fun_new),
    "mean_control_l2q_sq": float(eval_sim),
    "peclet_number": peclet_number,
    "wall_seconds": float(wall_seconds),
    "out_folder_name": run_name,
}

arrays = {
    "uk": uk,
    "vk": vk,
    "ck": ck,
    "pk": pk,
    "qk": qk,
    "uhat": uhat,
    "vhat": vhat,
    "uhat_re": uhat_re,
    "vhat_re": vhat_re,
    "u0": u0,
    "v0": v0,
    "cost_fun_vals": np.asarray(cost_fun_vals),
    "cost_fidel_vals_u": np.asarray(cost_fidel_vals_u),
    "cost_fidel_vals_v": np.asarray(cost_fidel_vals_v),
    "cost_c_vals": np.asarray(cost_c_vals),
    "armijo_iters": np.asarray(armijo_its),
    "cost_stop_vals": np.asarray(cost_stop_vals),
    "control_stop_vals": np.asarray(control_stop_vals),
    "control_true_td": control_as_td_vector,
    "u_true": u_true,
    "v_true": v_true,
}

save_hpc_outputs(run_out_dir, params, summary, arrays)
write_stage(run_out_dir, "completed")
fault_log_file.close()
