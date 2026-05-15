from pathlib import Path
from datetime import datetime
import csv
import time

import dolfin as df
import matplotlib.pyplot as plt
import numpy as np

from chemotaxis.parameters import get_parameters as get_chtxs_sys_params
from chemotaxis.solver import chtxs_sys_IC, solve_adjoint_chtxs_system, solve_chtxs_system
from fct.algorithm import find_node_neighbours
from shared.assembly import assemble_sparse_lil
from shared.data import import_data_final
from shared.fenics_utils import reorder_vector_from_dof
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q
from shared.objective import cost_functional
from shared.optimization import armijo_line_search_ref
from shared.plotting import plot_progress

# ----------------------------------------------------------------------------
# Script to solve the PDECO problem with a chemotaxis system (all-time optim.)
# (uses the variable names u,v instead of m,f, respectively)
# ----------------------------------------------------------------------------

"""
Solves the PDECO problem below with projected gradient descent method and FCT.
Cost functional:
J(c) = 1/2*||u - uhat||^2 + 1/2*||v - vhat||^2 + beta/2*||c||^2
(misfit and regularization: L^2-norm over Omega x [0,T])

min_c J(c)
subject to:
  du/dt + div(-Dm*grad(u) + chi*u*exp(-eta*u)*grad(v)) = 0           in Omega x [0,T]
  dv/dt + div(-Df*grad(v)) + delta*v = c*(u/r)                       in Omega x [0,T]
  (-Dm*grad(u) + chi*u*exp(-eta*u)*grad(v)) dot n = 0               on boundary
  grad(v) dot n = 0                                                  on boundary
  u(0) = u0(x), v(0) = v0(x), c in [ca, cb]

Additional optimality conditions:
  -dp/dt + div(-Dm*grad(p)) - chi*(1 - eta*u)*exp(-eta*u)*grad(p)·grad(v)
      = uhat - u + c*(q/r)                                           in Omega x [0,T]
  -dq/dt + div(-Df*grad(q) + chi*u*exp(-eta*u)*grad(p)) + delta*q
      = vhat - v                                                     in Omega x [0,T]
  p(T) = q(T) = 0                                                    in Omega
  beta*c - q*u/r = 0                                                 in Omega x [0,T]
"""

def plot_two_var_solution(
    uk,
    vk,
    pk,
    qk,
    ck,
    uhat_re,
    vhat_re,
    T_data,
    it,
    nodes,
    num_steps,
    dt,
    out_folder,
    vertex_to_dof,
    optim,
    step_freq=20,
):
    """
    Local plotting helper kept in-script until the old two-variable plotting
    utility is migrated into `src/shared`.
    """
    valid_options = ["alltime", "finaltime"]
    if optim not in valid_options:
        raise ValueError(f"Invalid value for 'optim': '{optim}'. Must be one of {valid_options}.")

    sqnodes = round(np.sqrt(nodes))
    uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertex_to_dof)
    vk_re = reorder_vector_from_dof(vk, num_steps + 1, nodes, vertex_to_dof)
    ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertex_to_dof)
    pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertex_to_dof)
    qk_re = reorder_vector_from_dof(qk, num_steps + 1, nodes, vertex_to_dof)

    for i in range(num_steps):
        start_p = i * nodes
        end_p = (i + 1) * nodes
        t_p = i * dt

        start_u = (i + 1) * nodes
        end_u = (i + 2) * nodes
        t_u = (i + 1) * dt

        u_re = uk_re[start_u:end_u].reshape((sqnodes, sqnodes))
        v_re = vk_re[start_u:end_u].reshape((sqnodes, sqnodes))
        c_re = ck_re[start_p:end_p].reshape((sqnodes, sqnodes))
        p_re = pk_re[start_p:end_p].reshape((sqnodes, sqnodes))
        q_re = qk_re[start_p:end_p].reshape((sqnodes, sqnodes))

        if optim == "alltime":
            uhat_t_re = uhat_re[start_u:end_u].reshape((sqnodes, sqnodes))
            vhat_t_re = vhat_re[start_u:end_u].reshape((sqnodes, sqnodes))
        else:
            uhat_t_re = uhat_re
            vhat_t_re = vhat_re

        if i % step_freq != 0 and i != num_steps - 1:
            continue

        fig = plt.figure(figsize=(20, 10))
        axes = [fig.add_subplot(2, 4, j + 1) for j in range(7)]
        images = [
            axes[0].imshow(uhat_t_re),
            axes[1].imshow(u_re),
            axes[2].imshow(p_re),
            axes[3].imshow(c_re),
            axes[4].imshow(vhat_t_re),
            axes[5].imshow(v_re),
            axes[6].imshow(q_re),
        ]
        colorbars = [fig.colorbar(image, ax=ax) for image, ax in zip(images, axes)]

        if optim == "alltime":
            axes[0].set_title(f"it={it}, target u at t={round(t_u, 5)}")
            axes[4].set_title(f"it={it}, target v at t={round(t_u, 5)}")
        else:
            axes[0].set_title(f"it={it}, target u at t={T_data}")
            axes[4].set_title(f"it={it}, target v at t={T_data}")
        axes[1].set_title(f"state u at t={round(t_u, 5)}")
        axes[2].set_title(f"adjoint p at t={round(t_p, 5)}")
        axes[3].set_title(f"control c at t={round(t_p, 5)}")
        axes[5].set_title(f"state v at t={round(t_u, 5)}")
        axes[6].set_title(f"adjoint q at t={round(t_p, 5)}")

        fig.tight_layout(pad=3.0)
        plt.savefig(out_folder / f"it_{it}_plot_{i:03}.png")
        for cb in colorbars:
            cb.remove()
        fig.clf()
        plt.close(fig)

def compute_misfit_norms(uk, vk, uhat, vhat, optim, nodes, num_steps, dt, M):
    if optim == "alltime":
        return (
            l2_norm_sq_q(uk - uhat, num_steps, dt, M, "left"),
            l2_norm_sq_q(vk - vhat, num_steps, dt, M, "left"),
        )
    return (
        l2_norm_sq_omega(uk[num_steps * nodes :] - uhat, M),
        l2_norm_sq_omega(vk[num_steps * nodes :] - vhat, M),
    )


def load_target_data(target_file, nodes, vertex_to_dof, num_steps, optim):
    if optim == "alltime":
        return import_data_final(target_file, nodes, vertex_to_dof, num_steps=num_steps, time_dep=True)
    try:
        return import_data_final(target_file, nodes, vertex_to_dof, num_steps=num_steps, time_dep=False)
    except ValueError as exc:
        data_size = np.atleast_1d(np.genfromtxt(target_file, delimiter=",")).reshape(-1).size
        if data_size != nodes:
            raise exc
        return import_data_final(target_file, nodes, vertex_to_dof, time_dep=False)


def solve_chtxs_system_with_rescaling(control, var1, var2, V, nodes, num_steps, dt, dof_neighbors):
    return solve_chtxs_system(
        control,
        var1,
        var2,
        V,
        nodes,
        num_steps,
        dt,
        dof_neighbors,
        rescaling=rescaling,
    )


# ---------------------------- General Parameters ----------------------------
a1, a2 = 0, 1
dx = 0.025
intervals = round((a2 - a1) / dx)

dt = 0.001
T = 10*dt #round(200 * dt, 2)
num_steps = round(T / dt)

produce_plots = True
optim = "alltime"
optim_tag = "AT" if optim == "alltime" else "FT"

# ---------------------------- PDECO parameters ------------------------------
beta = 1e-3
c_lower = 0
c_upper = 20

delta, Dm, Df, chi, true_control, eta = get_chtxs_sys_params()
rescaling = 1 / 10
true_control *= rescaling

# --------------------- Gradient descent parameters --------------------------
tol = 1e-4
max_iter_armijo = 5
max_iter_GD = 50
armijo_gamma = 1e-4
armijo_s0 = 2

# ----------------------- Input & Output file paths --------------------------
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    script_dir = Path.cwd() / "scripts" / "FCT"

repo_dir = script_dir.parent.parent
data_dir = repo_dir / "data" / f"Chtxs_data_dx{dx}_dt{dt}"
target_file_u = data_dir / "chtxs_m_t5.csv"
target_file_v = data_dir / "chtxs_f_t5.csv"

out_folder_name = f"Chtx_{optim_tag}_T{T}_dt{dt}_beta{beta}_Ca{c_lower}_Cb{c_upper}_tol{tol}"
out_folder_name = out_folder_name.replace(".", "p")
out_folder = repo_dir / "outputs" / out_folder_name
out_folder.mkdir(parents=True, exist_ok=True)

if not target_file_u.exists() or not target_file_v.exists():
    raise FileNotFoundError(
        "Chemotaxis target-state files were not found. Expected "
        f"{target_file_u} and {target_file_v}."
    )

print(f"dx={dx}, dt={dt}, T={T}, beta={beta}, c_lower={c_lower}, c_upper={c_upper}")
print(f"Dm={Dm}, Df={Df}, delta={delta}, chi={chi}, eta={eta}")
print(
    f"tol={tol}, max_iter_GD={max_iter_GD}, max_iter_armijo={max_iter_armijo}, "
    f"armijo_gamma={armijo_gamma}, armijo_s0={armijo_s0}"
)
print(f"rescaling={rescaling}")


# ------------------------------ Initialization ------------------------------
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

u0, v0 = chtxs_sys_IC(a1, a2, dx, nodes, vertex_to_dof)
uhat_re, uhat = load_target_data(target_file_u, nodes, vertex_to_dof, num_steps, optim)
vhat_re, vhat = load_target_data(target_file_v, nodes, vertex_to_dof, num_steps, optim)

if optim == "alltime":
    expected_target_shape = (vec_length,)
else:
    expected_target_shape = (nodes,)
if uhat.shape != expected_target_shape or vhat.shape != expected_target_shape:
    raise ValueError(
        f"Expected target shape {expected_target_shape} for optim='{optim}', "
        f"got uhat={uhat.shape}, vhat={vhat.shape}."
    )

# ----------------- Initialize gradient descent variables --------------------
ck = np.zeros(vec_length)

uk = np.zeros(vec_length)
vk = np.zeros(vec_length)
uk[:nodes] = u0
vk[:nodes] = v0
uk, vk = solve_chtxs_system(
    ck,
    uk,
    vk,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    rescaling=rescaling,
)

pk = np.zeros(vec_length)
qk = np.zeros(vec_length)
pk, qk = solve_adjoint_chtxs_system(
    uk,
    vk,
    uhat,
    vhat,
    pk,
    qk,
    ck,
    T,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    optim,
    mesh=mesh,
    deltax=dx,
    vertex_to_dof=vertex_to_dof,
    rescaling=rescaling,
)

cost_fun_old = cost_functional(
    uk, uhat, ck, num_steps, dt, M, beta, optim, var2=vk, var2_target=vhat
)
cost_fun_new = (2 + tol) * cost_fun_old
stop_crit = np.inf
cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)

it = 0
cost_fun_vals, cost_fidel_vals_u, cost_fidel_vals_v, cost_c_vals, armijo_its = (
    [] for _ in range(5)
)
cost_fun_vals.append(cost_fun_old)

start_time = time.time()

##############################################################################
# ------------------------ PROJECTED GRADIENT DESCENT ------------------------
##############################################################################
while stop_crit >= tol and it < max_iter_GD:
    print(f"\nit={it}")

    # Gradient equation: beta*c - q*u/rescaling = 0.
    ck_old = ck.copy()
    dk = -(beta * ck - qk * uk / rescaling)
    # The first control slice is not used by the time-marching state solve.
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

    pk, qk = solve_adjoint_chtxs_system(
        uk,
        vk,
        uhat,
        vhat,
        pk,
        qk,
        ck,
        T,
        V,
        nodes,
        num_steps,
        dt,
        dof_neighbors,
        optim,
        mesh=mesh,
        deltax=dx,
        vertex_to_dof=vertex_to_dof,
        rescaling=rescaling,
    )

    cost_fun_new = cost_functional(
        uk, uhat, ck, num_steps, dt, M, beta, optim, var2=vk, var2_target=vhat
    )
    cost_stop_crit = abs(cost_fun_new - cost_fun_old) / max(abs(cost_fun_old), 1e-14)
    control_norm_sq = l2_norm_sq_q(ck_old, num_steps, dt, M, "right")
    if control_norm_sq > 0:
        stop_crit = np.sqrt(
            l2_norm_sq_q(ck - ck_old, num_steps, dt, M, "right")
            / control_norm_sq
        )
    else:
        stop_crit = np.inf
    eval_sim = (1 / T) * (1 / ((a2 - a1) ** 2)) * l2_norm_sq_q(ck, num_steps, dt, M, "right")

    print(f"cost_fun_new={cost_fun_new}")
    print(f"eval_sim={eval_sim}")
    print(f"control stop_crit={stop_crit}")
    print(f"cost stop_crit={cost_stop_crit}")
    print(f"PGD stop criterion after iteration {it}: {stop_crit}")

    cost_fun_vals.append(cost_fun_new)
    misfit_u, misfit_v = compute_misfit_norms(uk, vk, uhat, vhat, optim, nodes, num_steps, dt, M)
    cost_fidel_vals_u.append(misfit_u)
    cost_fidel_vals_v.append(misfit_v)
    cost_c_vals.append(l2_norm_sq_q(ck, num_steps, dt, M, "right"))
    armijo_its.append(iters)

    if produce_plots:
        plot_two_var_solution(
            uk,
            vk,
            pk,
            qk,
            ck,
            uhat_re,
            vhat_re,
            T,
            it,
            nodes,
            num_steps,
            dt,
            out_folder,
            vertex_to_dof,
            optim,
            step_freq=2,
        )

    plot_progress(
        cost_fun_vals,
        cost_fidel_vals_u,
        cost_c_vals,
        it,
        str(out_folder),
        cost_fidel_vals2=cost_fidel_vals_v,
        v1_name="u",
        v2_name="v",
        data_fidelity_title=(
            "Data fidelity norms in L2(Q)^2"
            if optim == "alltime"
            else "Data fidelity norms in L2(Omega)^2"
        ),
    )

    it += 1
    cost_fun_old = cost_fun_new

# --------------------------- Save results -----------------------------------
end_time = time.time()
simulation_duration = end_time - start_time

eval_sim = (1 / T) * (1 / ((a2 - a1) ** 2)) * l2_norm_sq_q(ck, num_steps, dt, M, "right")
misfit_norm_u, misfit_norm_v = compute_misfit_norms(uk, vk, uhat, vhat, optim, nodes, num_steps, dt, M)
control_as_td_vector = true_control * np.ones(vec_length)
true_control_norm = l2_norm_sq_q(control_as_td_vector, num_steps, dt, M, "right")
reg_c_true = beta / 2 * true_control_norm
u_true = np.zeros(vec_length)
v_true = np.zeros(vec_length)
u_true[:nodes] = u0
v_true[:nodes] = v0
u_true, v_true = solve_chtxs_system(
    control_as_td_vector,
    u_true,
    v_true,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    rescaling=rescaling,
)
cost_fun_true = cost_functional(
    u_true, uhat, control_as_td_vector, num_steps, dt, M, beta, optim, var2=v_true, var2_target=vhat
)

uk.tofile(str(out_folder / "Chtxs_u.csv"), sep=",")
vk.tofile(str(out_folder / "Chtxs_v.csv"), sep=",")
ck.tofile(str(out_folder / "Chtxs_c.csv"), sep=",")
pk.tofile(str(out_folder / "Chtxs_p.csv"), sep=",")
qk.tofile(str(out_folder / "Chtxs_q.csv"), sep=",")

data = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "Sim. duration": round(simulation_duration, 2),
    "optim": optim,
    "T": T,
    "beta": beta,
    "tol": tol,
    "GD its": it,
    "Armijo its": armijo_its,
    "C_ad": f"[{c_lower}, {c_upper}]",
    "Mean c. in L^2(Q)^2": eval_sim,
    "Misfit norm u": misfit_norm_u,
    "Misfit norm v": misfit_norm_v,
    "reg_c_true": reg_c_true,
    "J(c_true)": cost_fun_true,
    "J_final_it": cost_fun_new,
    "J_diff": cost_fun_true - cost_fun_new,
    "out_folder_name": out_folder_name,
}

csv_file_path = repo_dir / "Chtx_AT_simulation_results.csv"
file_exists = csv_file_path.exists()

with csv_file_path.open(mode="a", newline="") as csv_file:
    fieldnames = [
        "timestamp",
        "Sim. duration",
        "optim",
        "T",
        "beta",
        "tol",
        "GD its",
        "Armijo its",
        "C_ad",
        "Mean c. in L^2(Q)^2",
        "Misfit norm u",
        "Misfit norm v",
        "reg_c_true",
        "J(c_true)",
        "J_final_it",
        "J_diff",
        "out_folder_name",
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

    if not file_exists:
        writer.writeheader()

    writer.writerow(data)

print(f"\nExit:\nFinal stopping criterion: {stop_crit} \nIterations: {it}")
print("Armijo iterations:", armijo_its)
print("Solutions saved to:", out_folder)
if optim == "alltime":
    print("||u - uhat|| in L^2(Q)^2 :", misfit_norm_u)
    print("||v - vhat|| in L^2(Q)^2 :", misfit_norm_v)
else:
    print("||u(T) - uhat_T|| in L^2(Omega)^2 :", misfit_norm_u)
    print("||v(T) - vhat_T|| in L^2(Omega)^2 :", misfit_norm_v)
print("Average control in L^2(Q)^2:", eval_sim)
print(f"Final cost functional value for Omega x [0,{T}]:", cost_fun_new)
print(f"beta/2 * ||c_true|| in L^2-norm^2 over Omega x [0,{T}]:", reg_c_true)
print(f"J(c_true) over Omega x [0,{T}]:", cost_fun_true)
