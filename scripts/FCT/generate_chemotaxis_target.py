from pathlib import Path

import dolfin as df
import matplotlib.pyplot as plt
import numpy as np

from chemotaxis.parameters import get_parameters as get_chtxs_sys_params
from chemotaxis.solver import chtxs_sys_IC, solve_chtxs_system
from fct.algorithm import find_node_neighbours
from shared.fenics_utils import reorder_vector_from_dof


def time_label(t):
    return f"{t:.6g}"

# ---------------------------- General Parameters ----------------------------
a1, a2 = 0, 1
dx = 0.025
intervals = round((a2 - a1) / dx)

dt = 0.001
T = 5
num_steps = round(T / dt)

# Plotting adjustments
plot_frequency = 10 # Show/save plots every N time steps. Use 0 to disable plotting.
show_plots  = True   # Display plot windows while target data is being generated
save_plots = True   # Save plotted snapshots under the target data directory
produce_plots = plot_frequency > 0 and (show_plots or save_plots)

# ---------------------------- PDE parameters --------------------------------
delta, Dm, Df, chi, true_control, eta = get_chtxs_sys_params()
rescaling = 1 / 10
true_control *= rescaling

# ----------------------- Input & Output file paths --------------------------
script_dir = Path(__file__).resolve().parent
repo_dir = script_dir.parent.parent
data_dir = repo_dir / "data" / f"Chtxs_data_dx{dx}_dt{dt}"
data_dir.mkdir(parents=True, exist_ok=True)
plot_dir = data_dir / "plots"
if produce_plots and save_plots:
    plot_dir.mkdir(parents=True, exist_ok=True)

if (show_plots or save_plots) and plot_frequency <= 0:
    raise ValueError("Use a positive --plot-frequency when --show-plots or --save-plots is enabled.")

target_file_u = data_dir / f"chtxs_m_t{time_label(T)}.csv"
target_file_v = data_dir / f"chtxs_f_t{time_label(T)}.csv"
target_file_u_T = data_dir / f"chtxs_m_T{time_label(T)}.csv"
target_file_v_T = data_dir / f"chtxs_f_T{time_label(T)}.csv"

print(f"Generating chemotaxis target data in {data_dir}")
print(f"dx={dx}, dt={dt}, T={T}, num_steps={num_steps}")
print(f"Dm={Dm}, Df={Df}, delta={delta}, chi={chi}, eta={eta}, rescaling={rescaling}")
print(f"true_control={true_control}")
print(
    "plots="
    f"{produce_plots}, plot_frequency={plot_frequency}, "
    f"show_plots={show_plots}, save_plots={save_plots}"
)

# ------------------------------ Initialization ------------------------------
mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
vertex_to_dof = df.vertex_to_dof_map(V)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertex_to_dof)

vec_length = (num_steps + 1) * nodes
control = true_control * np.ones(vec_length)

u0, v0 = chtxs_sys_IC(a1, a2, dx, nodes, vertex_to_dof)
u_target = np.zeros(vec_length)
v_target = np.zeros(vec_length)
u_target[:nodes] = u0
v_target[:nodes] = v0


def plot_target_step(step, t, u_step, v_step):
    if not produce_plots:
        return
    if step % plot_frequency != 0 and step != num_steps:
        return

    sqnodes = round(np.sqrt(nodes))
    u_plot = reorder_vector_from_dof(u_step, 1, nodes, vertex_to_dof).reshape((sqnodes, sqnodes))
    v_plot = reorder_vector_from_dof(v_step, 1, nodes, vertex_to_dof).reshape((sqnodes, sqnodes))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    im_u = axes[0].imshow(u_plot, origin="lower")
    axes[0].set_title(f"u target, t={time_label(t)}")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(im_u, ax=axes[0])

    im_v = axes[1].imshow(v_plot, origin="lower")
    axes[1].set_title(f"v target, t={time_label(t)}")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.colorbar(im_v, ax=axes[1])

    if save_plots:
        fig.savefig(plot_dir / f"target_t{step:04d}.png", dpi=150)
    if show_plots:
        plt.show(block=False)
        plt.pause(0.1)
    plt.close(fig)


u_target, v_target = solve_chtxs_system(
    control,
    u_target,
    v_target,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    step_callback=plot_target_step if produce_plots else None,
    rescaling=rescaling,
)

# u_target.tofile(str(target_file_u), sep=",")
# v_target.tofile(str(target_file_v), sep=",")
# u_target[num_steps * nodes :].tofile(str(target_file_u_T), sep=",")
# v_target[num_steps * nodes :].tofile(str(target_file_v_T), sep=",")

# print(f"Saved full u trajectory to {target_file_u}")
# print(f"Saved full v trajectory to {target_file_v}")
# print(f"Saved final u snapshot to {target_file_u_T}")
# print(f"Saved final v snapshot to {target_file_v_T}")
