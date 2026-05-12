from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import dolfin as df


PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from shared.fenics_utils import reorder_vector_from_dof


DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "chtxs_FCT_PDECO_hpc"


# ------------------------------ User settings --------------------------------
# Edit these values and run the script in Spyder.

RUN_FOLDER = "Chtxs_FCT_AT_T1p0_Tdata5p0_b0p1_c0p0_to20p0_tol0p05"
OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
STEP_FREQ =5
CMAP = "viridis"
INCLUDE_FINAL_STEP = True


def resolve_run_dir(folder, output_root):
    folder = Path(folder).expanduser()
    candidates = []
    if folder.is_absolute():
        candidates.append(folder)
    else:
        candidates.extend(
            [
                Path.cwd() / folder,
                output_root / folder,
                output_root / "chtxs_outputs" / folder,
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    searched = "\n".join("  {}".format(candidate) for candidate in candidates)
    raise FileNotFoundError("Could not find run folder. Searched:\n{}".format(searched))


def load_json(path):
    with open(str(path), "r") as handle:
        return json.load(handle)


def load_npy(run_dir, name):
    path = run_dir / "{}.npy".format(name)
    if not path.exists():
        raise FileNotFoundError("Missing required file: {}".format(path))
    return np.load(str(path))


def make_vertex_to_dof(params):
    a1 = float(params.get("a1", 0.0))
    a2 = float(params.get("a2", 1.0))
    intervals = int(params.get("intervals", round((a2 - a1) / float(params["dx"]))))
    mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals, intervals)
    V = df.FunctionSpace(mesh, "CG", 1)
    return df.vertex_to_dof_map(V)


def to_reordered_space_time(values, n_steps, nodes, vertex_to_dof):
    return reorder_vector_from_dof(values, n_steps + 1, nodes, vertex_to_dof)


def slice_grid(values_reordered, step, nodes, sqnodes):
    start = step * nodes
    end = (step + 1) * nodes
    return values_reordered[start:end].reshape((sqnodes, sqnodes))


def target_grid(target_reordered, step, params, nodes, sqnodes):
    if params.get("optim", "alltime") == "alltime" and target_reordered.size == (params["num_steps"] + 1) * nodes:
        return slice_grid(target_reordered, step, nodes, sqnodes)
    return np.asarray(target_reordered).reshape((sqnodes, sqnodes))


def image_limits(*arrays):
    finite_values = np.concatenate([np.asarray(array).ravel() for array in arrays])
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return None, None
    return float(finite_values.min()), float(finite_values.max())


def add_panel(ax, field, title, cmap, vmin=None, vmax=None):
    im = ax.imshow(field, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def plot_step(step, params, arrays, cmap):
    nodes = params["nodes"]
    sqnodes = int(round(np.sqrt(nodes)))
    time_value = step * params["dt"]

    u = slice_grid(arrays["uk_re"], step, nodes, sqnodes)
    v = slice_grid(arrays["vk_re"], step, nodes, sqnodes)
    c = slice_grid(arrays["ck_re"], step, nodes, sqnodes)
    u_target = target_grid(arrays["uhat_re"], step, params, nodes, sqnodes)
    v_target = target_grid(arrays["vhat_re"], step, params, nodes, sqnodes)

    u_vmin, u_vmax = image_limits(u, u_target)
    v_vmin, v_vmax = image_limits(v, v_target)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6), constrained_layout=True)
    panels = [
        (u, "u at t={:.3f}".format(time_value), u_vmin, u_vmax),
        (u_target, "u target at t={:.3f}".format(time_value), u_vmin, u_vmax),
        (v, "v at t={:.3f}".format(time_value), v_vmin, v_vmax),
        (v_target, "v target at t={:.3f}".format(time_value), v_vmin, v_vmax),
        (c, "c at t={:.3f}".format(time_value), None, None),
    ]

    for ax, (field, title, vmin, vmax) in zip(axes, panels):
        im = add_panel(ax, field, title, cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Step {} / {} | {}".format(step, params["num_steps"], params.get("optim", "alltime")),
        y=1.03,
    )
    plt.show()


def main():
    if STEP_FREQ <= 0:
        raise ValueError("STEP_FREQ must be a positive integer.")

    run_dir = resolve_run_dir(RUN_FOLDER, Path(OUTPUT_ROOT))
    params = load_json(run_dir / "parameters.json")
    params["nodes"] = int(params["nodes"])
    params["num_steps"] = int(params["num_steps"])
    params["dt"] = float(params["dt"])

    nodes = params["nodes"]
    num_steps = params["num_steps"]
    vertex_to_dof = make_vertex_to_dof(params)

    arrays = {
        "uk_re": to_reordered_space_time(load_npy(run_dir, "uk"), num_steps, nodes, vertex_to_dof),
        "vk_re": to_reordered_space_time(load_npy(run_dir, "vk"), num_steps, nodes, vertex_to_dof),
        "ck_re": to_reordered_space_time(load_npy(run_dir, "ck"), num_steps, nodes, vertex_to_dof),
    }

    if (run_dir / "uhat_re.npy").exists():
        arrays["uhat_re"] = load_npy(run_dir, "uhat_re")
    else:
        arrays["uhat_re"] = to_reordered_space_time(
            load_npy(run_dir, "uhat"), num_steps, nodes, vertex_to_dof
        )

    if (run_dir / "vhat_re.npy").exists():
        arrays["vhat_re"] = load_npy(run_dir, "vhat_re")
    else:
        arrays["vhat_re"] = to_reordered_space_time(
            load_npy(run_dir, "vhat"), num_steps, nodes, vertex_to_dof
        )

    sample_steps = list(range(0, num_steps + 1, STEP_FREQ))
    if INCLUDE_FINAL_STEP and sample_steps[-1] != num_steps:
        sample_steps.append(num_steps)

    print("Run folder: {}".format(run_dir))
    print("Plotting steps: {}".format(sample_steps))
    for step in sample_steps:
        plot_step(step, params, arrays, CMAP)


if __name__ == "__main__":
    main()
