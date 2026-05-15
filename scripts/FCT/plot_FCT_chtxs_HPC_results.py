from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import dolfin as df


project_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_dir / "src"))

from shared.assembly import assemble_sparse_lil
from shared.fenics_utils import reorder_vector_from_dof
from shared.norms import l2_norm_sq_q


# ------------------------------ User Input ----------------------------------
# Edit these values and run the script in Spyder.

run_folder = "Chtxs_FCT_FT_T2p0_Tdata5p0_b1e-05_c0p0_to20p0_tol0p05"
output_root = project_dir / "outputs" / "chtxs_FCT_PDECO_hpc"
step_freq = 50
output_subdir = "thesis_plots"
cmap = "viridis"


def resolve_run_dir(folder, root):
    folder = Path(folder).expanduser()
    if folder.is_absolute():
        candidates = [folder]
    else:
        candidates = [
            Path.cwd() / folder,
            Path(root) / folder,
            Path(root) / "chtxs_outputs" / folder,
        ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    searched = "\n".join("  {}".format(candidate) for candidate in candidates)
    raise FileNotFoundError("Run directory not found. Searched:\n{}".format(searched))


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


def make_mesh_objects(params):
    a1 = float(params.get("a1", 0.0))
    a2 = float(params.get("a2", 1.0))
    intervals = int(params.get("intervals", round((a2 - a1) / float(params["dx"]))))
    mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
    V = df.FunctionSpace(mesh, "CG", 1)
    vertex_to_dof = df.vertex_to_dof_map(V)
    return V, V.dim(), vertex_to_dof


def reorder_space_time(values, num_steps, nodes, vertex_to_dof):
    return reorder_vector_from_dof(values, num_steps + 1, nodes, vertex_to_dof)


def as_vertex_grid(vec_dof, nodes, vertex_to_dof):
    sqnodes = int(round(np.sqrt(nodes)))
    vec_re = reorder_vector_from_dof(vec_dof, 1, nodes, vertex_to_dof)
    return vec_re.reshape((sqnodes, sqnodes))


def slice_grid(values_re, step, nodes):
    sqnodes = int(round(np.sqrt(nodes)))
    start = step * nodes
    end = (step + 1) * nodes
    return values_re[start:end].reshape((sqnodes, sqnodes))


def target_slice_grid(target_re, step, params, nodes):
    sqnodes = int(round(np.sqrt(nodes)))
    if (
        params.get("optim", "alltime") == "alltime"
        and np.asarray(target_re).size == (int(params["num_steps"]) + 1) * nodes
    ):
        return slice_grid(target_re, step, nodes)
    return np.asarray(target_re).reshape((sqnodes, sqnodes))


def image_limits(*arrays):
    values = np.concatenate([np.asarray(array).ravel() for array in arrays])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None, None
    return float(values.min()), float(values.max())


def plot_scalar_field(ax, field, title, vmin=None, vmax=None):
    im = ax.imshow(field, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def save_initial_conditions(u0, v0, nodes, vertex_to_dof, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fields = [
        (as_vertex_grid(u0, nodes, vertex_to_dof), "Initial $u$"),
        (as_vertex_grid(v0, nodes, vertex_to_dof), "Initial $v$"),
    ]
    for ax, (field, title) in zip(axes, fields):
        im = plot_scalar_field(ax, field, title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(str(output_dir / "initial_conditions.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_time_slice_plots(arrays, params, nodes, output_dir):
    num_steps = int(params["num_steps"])
    dt = float(params["dt"])
    steps = list(range(0, num_steps + 1, step_freq))
    if steps[-1] != num_steps:
        steps.append(num_steps)

    for step in steps:
        time_value = step * dt
        u = slice_grid(arrays["uk_re"], step, nodes)
        v = slice_grid(arrays["vk_re"], step, nodes)
        c = slice_grid(arrays["ck_re"], step, nodes)
        p = slice_grid(arrays["pk_re"], step, nodes)
        q = slice_grid(arrays["qk_re"], step, nodes)
        u_target = target_slice_grid(arrays["uhat_re"], step, params, nodes)
        v_target = target_slice_grid(arrays["vhat_re"], step, params, nodes)

        u_vmin, u_vmax = image_limits(u, u_target)
        v_vmin, v_vmax = image_limits(v, v_target)
        p_vmin, p_vmax = image_limits(p, q)

        fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
        axes = axes.ravel()
        panels = [
            (u_target, "$u$ target, $t={:.3f}$".format(time_value), u_vmin, u_vmax),
            (u, "$u$, $t={:.3f}$".format(time_value), u_vmin, u_vmax),
            (v_target, "$v$ target, $t={:.3f}$".format(time_value), v_vmin, v_vmax),
            (v, "$v$, $t={:.3f}$".format(time_value), v_vmin, v_vmax),
            (c, "$c$, $t={:.3f}$".format(time_value), None, None),
            (p, "$p$, $t={:.3f}$".format(time_value), p_vmin, p_vmax),
            (q, "$q$, $t={:.3f}$".format(time_value), p_vmin, p_vmax),
        ]

        for ax, (field, title, vmin, vmax) in zip(axes, panels):
            im = plot_scalar_field(ax, field, title, vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        axes[-1].axis("off")

        fig.suptitle("Step {} / {}".format(step, num_steps))
        fig.savefig(
            str(output_dir / "slice_step_{:04d}.png".format(step)),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def save_final_comparison(arrays, params, nodes, output_dir):
    final_step = int(params["num_steps"])
    final_time = final_step * float(params["dt"])
    u = slice_grid(arrays["uk_re"], final_step, nodes)
    v = slice_grid(arrays["vk_re"], final_step, nodes)
    c = slice_grid(arrays["ck_re"], final_step, nodes)
    u_target = target_slice_grid(arrays["uhat_re"], final_step, params, nodes)
    v_target = target_slice_grid(arrays["vhat_re"], final_step, params, nodes)

    u_vmin, u_vmax = image_limits(u, u_target)
    v_vmin, v_vmax = image_limits(v, v_target)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6), constrained_layout=True)
    panels = [
        (u_target, "$u$ target", u_vmin, u_vmax),
        (u, "$u$ at $t={:.3f}$".format(final_time), u_vmin, u_vmax),
        (v_target, "$v$ target", v_vmin, v_vmax),
        (v, "$v$ at $t={:.3f}$".format(final_time), v_vmin, v_vmax),
        (c, "$c$ at $t={:.3f}$".format(final_time), None, None),
    ]
    for ax, (field, title, vmin, vmax) in zip(axes, panels):
        im = plot_scalar_field(ax, field, title, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(str(output_dir / "final_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_cost_history(run_dir, output_dir):
    series = [
        ("cost_fun_vals", "Cost functional", "cost_functional_evolution.png"),
        ("cost_fidel_vals_u", "$u$ misfit", "u_misfit_evolution.png"),
        ("cost_fidel_vals_v", "$v$ misfit", "v_misfit_evolution.png"),
        ("cost_c_vals", "$||c||^2_{L^2(Q)}$", "control_norm_evolution.png"),
        ("control_stop_vals", "Control stop criterion", "control_stop_evolution.png"),
        ("cost_stop_vals", "Cost stop criterion", "cost_stop_evolution.png"),
    ]

    for name, ylabel, filename in series:
        path = run_dir / "{}.npy".format(name)
        if not path.exists() or path.stat().st_size <= 128:
            continue
        values = load_npy_checked(path)
        if values.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(np.arange(values.size), values, marker="o", markersize=3, linewidth=1.5)
        ax.set_xlabel("PGD iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(str(output_dir / filename), dpi=200, bbox_inches="tight")
        plt.close(fig)


def save_control_snapshots(ck, nodes, num_steps, dt, vertex_to_dof, output_dir):
    selected_steps = [
        0,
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
        im = plot_scalar_field(ax, c_grid, "Control $c$ at $t={:.3f}$".format(time_value))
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
    c_true = load_npy_checked(run_dir / "control_true_td.npy")

    if ck.shape != c_true.shape:
        raise ValueError(
            "Control vector and true-control vector shapes do not match: {} vs {}.".format(
                ck.shape, c_true.shape
            )
        )

    control_error_l2_sq = float(l2_norm_sq_q(ck - c_true, num_steps, dt, M, "right"))
    control_true_l2_sq = float(l2_norm_sq_q(c_true, num_steps, dt, M, "right"))
    control_error_l2 = float(np.sqrt(control_error_l2_sq))
    control_true_l2 = float(np.sqrt(control_true_l2_sq))
    relative_control_error_l2 = float(control_error_l2 / max(control_true_l2, 1e-14))

    metrics = {
        "control_error_l2q": control_error_l2,
        "control_true_l2q": control_true_l2,
        "relative_control_error_l2q": relative_control_error_l2,
        "num_steps": int(num_steps),
        "dt": float(dt),
    }

    with (output_dir / "postprocess_metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)

    print("||c_num - c_true|| in L^2(Q): {}".format(control_error_l2))
    print("||c_true|| in L^2(Q): {}".format(control_true_l2))
    print("Relative control error in L^2(Q): {}".format(relative_control_error_l2))
    return metrics


run_dir = resolve_run_dir(run_folder, output_root)
params = load_json(run_dir / "parameters.json")
nodes = int(params["nodes"])
num_steps = int(params["num_steps"])
dt = float(params["dt"])

V, nodes_from_mesh, vertex_to_dof = make_mesh_objects(params)
if nodes_from_mesh != nodes:
    raise ValueError(
        "Saved nodes={} but reconstructed mesh has nodes={}.".format(
            nodes, nodes_from_mesh
        )
    )

u_trial = df.TrialFunction(V)
v_test = df.TestFunction(V)
M = assemble_sparse_lil(u_trial * v_test * df.dx)

uk = load_npy_checked(run_dir / "uk.npy")
vk = load_npy_checked(run_dir / "vk.npy")
ck = load_npy_checked(run_dir / "ck.npy")
pk = load_npy_checked(run_dir / "pk.npy")
qk = load_npy_checked(run_dir / "qk.npy")
u0 = load_npy_checked(run_dir / "u0.npy")
v0 = load_npy_checked(run_dir / "v0.npy")
uhat_re = load_npy_checked(run_dir / "uhat_re.npy")
vhat_re = load_npy_checked(run_dir / "vhat_re.npy")

expected_size = (num_steps + 1) * nodes
for name, values in [("uk", uk), ("vk", vk), ("ck", ck), ("pk", pk), ("qk", qk)]:
    if values.size != expected_size:
        raise ValueError(
            "{} has size {}, expected {} for num_steps={} and nodes={}.".format(
                name, values.size, expected_size, num_steps, nodes
            )
        )

arrays = {
    "uk_re": reorder_space_time(uk, num_steps, nodes, vertex_to_dof),
    "vk_re": reorder_space_time(vk, num_steps, nodes, vertex_to_dof),
    "ck_re": reorder_space_time(ck, num_steps, nodes, vertex_to_dof),
    "pk_re": reorder_space_time(pk, num_steps, nodes, vertex_to_dof),
    "qk_re": reorder_space_time(qk, num_steps, nodes, vertex_to_dof),
    "uhat_re": uhat_re,
    "vhat_re": vhat_re,
}

output_dir = run_dir / output_subdir
output_dir.mkdir(parents=True, exist_ok=True)

save_initial_conditions(u0, v0, nodes, vertex_to_dof, output_dir)
save_time_slice_plots(arrays, params, nodes, output_dir)
save_final_comparison(arrays, params, nodes, output_dir)
save_cost_history(run_dir, output_dir)
save_control_snapshots(ck, nodes, num_steps, dt, vertex_to_dof, output_dir)
save_control_error_metrics(run_dir, output_dir, dt, num_steps, M)

print("Saved chemotaxis plots to {}".format(output_dir))
