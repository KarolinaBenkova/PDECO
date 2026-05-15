from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import dolfin as df


script_dir = Path.cwd().resolve().parent
project_dir = script_dir.parent.parent
sys.path.insert(0, str(project_dir / "src"))

from shared.assembly import assemble_sparse_lil
from shared.fenics_utils import reorder_vector_from_dof
from shared.norms import l2_norm_sq_q



# ------------------------------ User Input ----------------------------------
run_folder = "NL_FCT_FT_T1p0_Tdata1p0_b1e-07_c-1p5_to1p5_tol0p001"
step_freq = 100
output_subdir = "thesis_plots"


def load_json(path):
    with open(str(path), "r") as handle:
        return json.load(handle)


def load_npy_checked(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Missing array file '{}'.".format(path))
    file_size = path.stat().st_size
    if file_size <= 128:
        raise ValueError(
            "Array file '{}' is suspiciously small ({} bytes). "
            "It may be empty or truncated.".format(path, file_size)
        )
    try:
        return np.load(str(path))
    except ValueError as exc:
        raise ValueError(
            "Failed to load '{}'. File size is {} bytes. "
            "This usually means the .npy file is truncated or corrupted.".format(
                path, file_size
            )
        ) from exc


def make_vertex_to_dof(dx, a1=0.0, a2=1.0):
    intervals = round((a2 - a1) / dx)
    mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
    V = df.FunctionSpace(mesh, "CG", 1)
    return V, V.dim(), df.vertex_to_dof_map(V)


def as_vertex_grid(vec_dof, nodes, vertex_to_dof):
    sqnodes = int(round(np.sqrt(nodes)))
    vec_re = reorder_vector_from_dof(vec_dof, 1, nodes, vertex_to_dof)
    return vec_re.reshape((sqnodes, sqnodes))


def plot_scalar_field(ax, field, title):
    im = ax.imshow(field, origin="lower", cmap="viridis")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def save_initial_condition(u0, nodes, vertex_to_dof, output_dir):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = plot_scalar_field(ax, as_vertex_grid(u0, nodes, vertex_to_dof), "Initial Condition")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(str(output_dir / "initial_condition.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_time_slice_plots(uk, ck, pk, nodes, num_steps, dt, vertex_to_dof, output_dir, step_freq):
    sample_steps = list(range(0, num_steps + 1, step_freq))
    if sample_steps[-1] != num_steps:
        sample_steps.append(num_steps)

    for step in sample_steps:
        start = step * nodes
        end = (step + 1) * nodes
        time_value = step * dt

        u_grid = as_vertex_grid(uk[start:end], nodes, vertex_to_dof)
        c_grid = as_vertex_grid(ck[start:end], nodes, vertex_to_dof)
        p_grid = as_vertex_grid(pk[start:end], nodes, vertex_to_dof)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        im1 = plot_scalar_field(axes[0], u_grid, "State $u$ at $t={:.3f}$".format(time_value))
        im2 = plot_scalar_field(axes[1], c_grid, "Control $c$ at $t={:.3f}$".format(time_value))
        im3 = plot_scalar_field(axes[2], p_grid, "Adjoint $p$ at $t={:.3f}$".format(time_value))

        fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            str(output_dir / "slice_step_{:04d}.png".format(step)),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def save_final_comparison(u0, uk, ck, pk, uhat_T_re, nodes, num_steps, dt, vertex_to_dof, output_dir):
    final_start = num_steps * nodes
    final_end = (num_steps + 1) * nodes
    final_time = num_steps * dt

    u0_grid = as_vertex_grid(u0, nodes, vertex_to_dof)
    u_final_grid = as_vertex_grid(uk[final_start:final_end], nodes, vertex_to_dof)
    c_final_grid = as_vertex_grid(ck[final_start:final_end], nodes, vertex_to_dof)
    p_final_grid = as_vertex_grid(pk[final_start:final_end], nodes, vertex_to_dof)
    target_grid = np.asarray(uhat_T_re)

    fig, axes = plt.subplots(1, 5, figsize=(24, 4.5))
    im1 = plot_scalar_field(axes[0], u0_grid, "Initial Condition")
    im2 = plot_scalar_field(axes[1], target_grid, "Target State")
    im3 = plot_scalar_field(axes[2], u_final_grid, "State $u$ at $t={:.3f}$".format(final_time))
    im4 = plot_scalar_field(axes[3], p_final_grid, "Adjoint $p$ at $t={:.3f}$".format(final_time))
    im5 = plot_scalar_field(axes[4], c_final_grid, "Control $c$ at $t={:.3f}$".format(final_time))

    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    fig.colorbar(im4, ax=axes[3], fraction=0.046, pad=0.04)
    fig.colorbar(im5, ax=axes[4], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(str(output_dir / "final_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_cost_history(run_dir, output_dir):
    cost_path = run_dir / "cost_fun_vals.npy"
    if not cost_path.exists():
        return

    cost_fun_vals = load_npy_checked(cost_path)
    if cost_fun_vals.size == 0:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        np.arange(cost_fun_vals.size),
        cost_fun_vals,
        marker="o",
        markersize=3,
        linewidth=1.5,
    )
    ax.set_xlabel("PGD iteration")
    ax.set_ylabel("Cost functional")
    ax.set_title("Cost Functional Evolution")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(output_dir / "cost_functional_evolution.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_stationary_source_plot(output_dir, dx, a1=0.0, a2=1.0):
    x = np.arange(a1, a2 + dx, dx)
    y = np.arange(a1, a2 + dx, dx)
    X, Y = np.meshgrid(x, y)
    source_grid = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = plot_scalar_field(ax, source_grid, "Stationary Source Function")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(str(output_dir / "stationary_source_function.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_target_state_plot(uhat_T_re, output_dir):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = plot_scalar_field(ax, np.asarray(uhat_T_re), "Target State")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(str(output_dir / "target_state.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_final_state_plot(uk, nodes, num_steps, dt, vertex_to_dof, output_dir):
    final_start = num_steps * nodes
    final_end = (num_steps + 1) * nodes
    final_time = num_steps * dt
    u_final_grid = as_vertex_grid(uk[final_start:final_end], nodes, vertex_to_dof)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = plot_scalar_field(ax, u_final_grid, "State $u$ at $t={:.3f}$".format(final_time))
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(str(output_dir / "final_state.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_control_snapshots(ck, nodes, num_steps, dt, vertex_to_dof, output_dir):
    selected_steps = [
        1,
        int(round(num_steps / 3.0)),
        int(round(2.0 * num_steps / 3.0)),
        num_steps,
    ]
    selected_steps = list(dict.fromkeys(selected_steps))

    for step in selected_steps:
        start = step * nodes
        end = (step + 1) * nodes
        time_value = step * dt
        c_grid = as_vertex_grid(ck[start:end], nodes, vertex_to_dof)

        fig, ax = plt.subplots(figsize=(5, 4))
        im = plot_scalar_field(ax, c_grid, "")# "Control $c$ at $t={:.3f}$".format(time_value))
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(
            str(output_dir / "control_step_{:04d}.png".format(step)),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def save_control_error_metrics(run_dir, output_dir, dt, num_steps, M):
    ck = load_npy_checked(run_dir / "ck.npy")
    source_vector_td = load_npy_checked(run_dir / "source_vector_td.npy")

    if ck.shape != source_vector_td.shape:
        raise ValueError(
            "Control vector and true-control vector shapes do not match: {} vs {}.".format(
                ck.shape, source_vector_td.shape
            )
        )

    control_error_l2_sq = float(
        l2_norm_sq_q(ck - source_vector_td, num_steps, dt, M, "right")
    )
    control_true_l2_sq = float(
        l2_norm_sq_q(source_vector_td, num_steps, dt, M, "right")
    )
    control_error_l2 = float(np.sqrt(control_error_l2_sq))
    relative_control_error_l2 = float(
        control_error_l2 / max(np.sqrt(control_true_l2_sq), 1e-14)
    )

    metrics = {
        "control_error_l2q": control_error_l2,
        "relative_control_error_l2q": relative_control_error_l2,
        "num_steps": int(num_steps),
        "dt": float(dt),
    }

    with (output_dir / "postprocess_metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)

    print("||c_num - c_true|| in L^2(Q): {}".format(control_error_l2))
    print("Relative control error in L^2(Q): {}".format(relative_control_error_l2))


run_dir = script_dir.parent /  "outputs" / "NL_FCT_HPC" / "nonlinear_FCT_PDECO_hpc"/ run_folder

if not run_dir.exists():
    raise FileNotFoundError("Run directory '{}' does not exist.".format(run_dir))

params = load_json(run_dir / "parameters.json")
nodes = int(params["nodes"])
num_steps = int(params["num_steps"])
dt = float(params["dt"])
dx = float(params["dx"])

V, nodes_from_mesh, vertex_to_dof = make_vertex_to_dof(dx)
if nodes_from_mesh != nodes:
    raise ValueError(
        "Saved nodes={} but reconstructed mesh has nodes={} for dx={}.".format(
            nodes, nodes_from_mesh, dx
        )
    )

u = df.TrialFunction(V)
v = df.TestFunction(V)
M = assemble_sparse_lil(u * v * df.dx)

uk = load_npy_checked(run_dir / "uk.npy")
ck = load_npy_checked(run_dir / "ck.npy")
pk = load_npy_checked(run_dir / "pk.npy")
u0 = load_npy_checked(run_dir / "u0.npy")
uhat_T_re = load_npy_checked(run_dir / "uhat_T_re.npy")

output_dir = run_dir / output_subdir
output_dir.mkdir(parents=True, exist_ok=True)

save_initial_condition(u0, nodes, vertex_to_dof, output_dir)
save_time_slice_plots(
    uk, ck, pk, nodes, num_steps, dt, vertex_to_dof, output_dir, step_freq
)
save_final_comparison(
    u0, uk, ck, pk, uhat_T_re, nodes, num_steps, dt, vertex_to_dof, output_dir
)
save_cost_history(run_dir, output_dir)
save_stationary_source_plot(output_dir, dx)
save_target_state_plot(uhat_T_re, output_dir)
save_final_state_plot(uk, nodes, num_steps, dt, vertex_to_dof, output_dir)
save_control_snapshots(ck, nodes, num_steps, dt, vertex_to_dof, output_dir)
save_control_error_metrics(run_dir, output_dir, dt, num_steps, M)

print("Saved plots to {}".format(output_dir))
