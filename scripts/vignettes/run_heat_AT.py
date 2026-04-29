from pathlib import Path
import json
import sys

import dolfin as df
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import block_diag, csr_matrix, hstack, identity, vstack
from scipy.sparse.linalg import spsolve

# repo_dir = Path(__file__).resolve().parent.parent
# sys.path.insert(0, str(repo_dir / "src"))

from shared.assembly import assemble_sparse_lil
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from shared.norms import l2_norm_sq_q, l2_norm_sq_omega

# ---------------------------------------------------------------------------
# PDE-constrained optimization problem for the heat equation (Neumann BC)
# All-time optimization
# ---------------------------------------------------------------------------
# min_{u,c} 1/2*||u-û||^2 + β/2*||c||^2  (norms in L^2(Q))
# subject to:
#   u_t - ∇^2 u = f + c   in Ω × (0,T]
#         ∂u/∂n = 0       on ∂Ω × [0,T]
#          u(0) = u_0     in Ω

# Optimality system:
#   u_t - ∇^2 u = f + c          in Ω × (0,T]
#  -p_t - ∇^2 p = û - u          in Ω × [0,T)
#             c = p / β          in Ω × [0,T)
#          u(0) = u_0            in Ω
#          p(T) = 0              in Ω
#         ∂u/∂n = ∂p/∂n = 0      on ∂Ω × [0,T]
#
# The analytical solution is
#   u(t,x,y) = exp(t) phi(x1,x2)),
#   p(t,x,y) = β * 2 π^2 * (exp(t) - exp(T)) phi(x1,x2),
# with phi(x1,x2) = cos(π x1) cos(π x2); 
# û defined accordingly to satisfy û - u = -p_t - ∇^2 p.
# ---------------------------------------------------------------------------

# Set domain and time interval  parameters
a1 = 0.0
a2 = 1.0
T = 0.1
deltax_values = [0.05] #[0.1, 0.05]

# Regularization parameter
beta = 0.1

# Show plots? 
show_plots = False

# script_dir = Path(__file__).resolve().parent
script_dir = Path.cwd()
out_dir = script_dir.parent / "outputs" / "vignette2_heat_AT"
out_dir.mkdir(parents=True, exist_ok=True)


def uex(t, X, Y):
    """
    Exact state solution on a meshgrid.
    """
    return np.exp(t) * np.cos(np.pi * X) * np.cos(np.pi * Y)


def pex(t, X, Y, T, beta):
    """
    Exact adjoint solution on a meshgrid.
    """
    return beta * (np.exp(t) - np.exp(T)) * 2 * np.pi**2 * np.cos(np.pi * X) * np.cos(np.pi * Y)


def uhat_ex(t, X, Y, T, beta):
    """
    Exact all-time target trajectory satisfying u_hat - u = -p_t - Delta p.
    """
    phi = np.cos(np.pi * X) * np.cos(np.pi * Y)
    rhs = beta * 2 * np.pi**2 * (2 * np.pi**2 * (np.exp(t) - np.exp(T)) - np.exp(t))
    return (np.exp(t) + rhs) * phi


def plot_solution_pair(
    exact_field,
    computed_field,
    title_exact,
    title_computed,
    extent,
    out_path,
    cmap="RdBu_r",
    show_plots=False,
):
    """
    Save a side-by-side exact/computed comparison plot.
    """
    vmin = min(np.amin(exact_field), np.amin(computed_field))
    vmax = max(np.amax(exact_field), np.amax(computed_field))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)

    im0 = axes[0].imshow(
        exact_field,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title(title_exact)

    axes[1].imshow(
        computed_field,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title(title_computed)

    for ax in axes:
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")

    fig.colorbar(im0, ax=axes, fraction=0.04, pad=0.03)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def build_system_alltime(num_steps, dt, beta, nodes, M, K):
    """
    Assemble the coupled block system for the backward-Euler all-time KKT solve.
    """
    state_diag_blocks = []
    control_blocks = []
    for _ in range(num_steps):
        state_diag_blocks.append(M + dt * K)
        control_blocks.append(dt / beta * M)

    block11 = block_diag(control_blocks)
    block12 = block_diag(state_diag_blocks)
    subdiag_blocks = [-M for _ in range(num_steps - 1)]
    subdiag_submatrix = block_diag(subdiag_blocks)
    z_top = csr_matrix((nodes, num_steps * nodes))
    z_side = csr_matrix(((num_steps - 1) * nodes, nodes))
    state_subdiag = vstack([z_top, hstack([subdiag_submatrix, z_side])])
    block12 += state_subdiag

    adj_diag_blocks = [M + dt * K for _ in range(num_steps - 1)] + [identity(nodes, format="csr")]
    block21 = block_diag(adj_diag_blocks)
    adj_supdiag = vstack([hstack([z_side, subdiag_submatrix]), z_top])
    block21 += adj_supdiag

    tracking_blocks = [-dt * M for _ in range(num_steps - 1)] + [csr_matrix((nodes, nodes))]
    block22 = block_diag(tracking_blocks)

    return vstack([hstack([block11, block12]), hstack([block21, block22])]).tocsr()


def solve_heat_test(deltax, beta, T, a1, a2, out_dir, show_plots=False):
    """
    Solve the heat control problem with analytical solution and save diagnostics.
    """
    dt = 2*deltax**2
    num_steps = round(T / dt)
    intervals_line = round((a2 - a1) / deltax)

    mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line)
    V = df.FunctionSpace(mesh, "CG", 1)
    nodes = V.dim()
    sqnodes = int(round(np.sqrt(nodes)))
    vertex_to_dof = df.vertex_to_dof_map(V)

    u = df.TrialFunction(V)
    v = df.TestFunction(V)

    X = np.arange(a1, a2 + deltax, deltax)
    Y = np.arange(a1, a2 + deltax, deltax)
    X, Y = np.meshgrid(X, Y)

    run_name = "dx{:g}_dt{:g}_T{:g}_beta{:g}".format(deltax, dt, T, beta).replace(".", "p")
    run_out_dir = out_dir / run_name
    run_out_dir.mkdir(parents=True, exist_ok=True)

    K = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    M = assemble_sparse_lil(u * v * df.dx)

    system_matrix = build_system_alltime(num_steps, dt, beta, nodes, M, K)

    u0 = uex(0, X, Y).reshape(nodes)
    u0_dof = reorder_vector_to_dof(u0, 1, nodes, vertex_to_dof)
    u0_fun = df.Function(V)
    u0_fun.vector().set_local(u0_dof)

    f = df.Expression(
        "(exp(tm) + exp(T) * 2 * pow(pi, 2)) * cos(pi * x[0]) * cos(pi * x[1])",
        tm=0,
        T=T,
        degree=4,
    )

    rhs = np.zeros(2 * num_steps * nodes)
    uhat = np.zeros(num_steps * nodes)
    for i in range(1, num_steps + 1):
        start = (i - 1) * nodes
        end = i * nodes
        shift = num_steps * nodes
        t = i * dt

        f.tm = t
        if i == 1:
            r1 = dt * f * v * df.dx + u0_fun * v * df.dx
        else:
            r1 = dt * f * v * df.dx
        rhs[start:end] = np.asarray(df.assemble(r1))

        uhat_slice = uhat_ex(t, X, Y, T, beta).reshape(nodes)
        uhat[start:end] = uhat_slice
        if i < num_steps:
            uhat_dof = reorder_vector_to_dof(uhat_slice, 1, nodes, vertex_to_dof)
            rhs[shift + start : shift + end] = -dt * (M @ uhat_dof)

    sol = spsolve(system_matrix, rhs)
    p_sol = -sol[: num_steps * nodes]
    u_sol = sol[num_steps * nodes :]
    c_sol = p_sol / beta

    time_points = np.arange(1, num_steps + 1) * dt
    u_ex = np.zeros(num_steps * nodes)
    p_ex = np.zeros(num_steps * nodes)
    c_ex = np.zeros(num_steps * nodes)
    for i, t in enumerate(time_points):
        start = i * nodes
        end = (i + 1) * nodes
        u_ex[start:end] = uex(t, X, Y).reshape(nodes)
        p_ex[start:end] = pex(t, X, Y, T, beta).reshape(nodes)
        c_ex[start:end] = p_ex[start:end] / beta

    u_ex_dof = reorder_vector_to_dof(u_ex, num_steps, nodes, vertex_to_dof)
    p_ex_dof = reorder_vector_to_dof(p_ex, num_steps, nodes, vertex_to_dof)
    c_ex_dof = reorder_vector_to_dof(c_ex, num_steps, nodes, vertex_to_dof)
    uhat_dof = reorder_vector_to_dof(uhat, num_steps, nodes, vertex_to_dof)

    u_re = reorder_vector_from_dof(u_sol, num_steps, nodes, vertex_to_dof)
    p_re = reorder_vector_from_dof(p_sol, num_steps, nodes, vertex_to_dof)
    c_re = reorder_vector_from_dof(c_sol, num_steps, nodes, vertex_to_dof)
    uhat_re = reorder_vector_from_dof(uhat_dof, num_steps, nodes, vertex_to_dof)

    abs_errs_u = []
    abs_errs_c = []
    abs_errs_p = []
    rel_errs_u = []
    rel_errs_c = []
    rel_errs_p = []
    for i in range(num_steps):
        start = i * nodes
        end = (i + 1) * nodes
        u_err = float(np.sqrt(l2_norm_sq_omega(u_ex_dof[start:end] - u_sol[start:end], M)))
        c_err = float(np.sqrt(l2_norm_sq_omega(c_ex_dof[start:end] - c_sol[start:end], M)))
        p_err = float(np.sqrt(l2_norm_sq_omega(p_ex_dof[start:end] - p_sol[start:end], M)))
        u_norm = float(np.sqrt(l2_norm_sq_omega(u_ex_dof[start:end], M)))
        c_norm = float(np.sqrt(l2_norm_sq_omega(c_ex_dof[start:end], M)))
        p_norm = float(np.sqrt(l2_norm_sq_omega(p_ex_dof[start:end], M)))

        abs_errs_u.append(u_err)
        abs_errs_c.append(c_err)
        abs_errs_p.append(p_err)
        rel_errs_u.append(u_err / u_norm if u_norm > 0 else np.nan)
        rel_errs_c.append(c_err / c_norm if c_norm > 0 else np.nan)
        rel_errs_p.append(p_err / p_norm if p_norm > 0 else np.nan)

    u_err_q = np.concatenate([np.zeros(nodes), u_ex_dof - u_sol])
    c_err_q = np.concatenate([np.zeros(nodes), c_ex_dof - c_sol])
    p_err_q = np.concatenate([p_ex_dof - p_sol, np.zeros(nodes)])

    u_ex_q = np.concatenate([np.zeros(nodes), u_ex_dof])
    c_ex_q = np.concatenate([np.zeros(nodes), c_ex_dof])
    p_ex_q = np.concatenate([p_ex_dof, np.zeros(nodes)])

    E_u = float(np.sqrt(l2_norm_sq_q(u_err_q, num_steps, dt, M, "right")))
    E_c = float(np.sqrt(l2_norm_sq_q(c_err_q, num_steps, dt, M, "right")))
    E_p = float(np.sqrt(l2_norm_sq_q(p_err_q, num_steps, dt, M, "left")))

    u_ex_norm = float(np.sqrt(l2_norm_sq_q(u_ex_q, num_steps, dt, M, "right")))
    c_ex_norm = float(np.sqrt(l2_norm_sq_q(c_ex_q, num_steps, dt, M, "right")))
    p_ex_norm = float(np.sqrt(l2_norm_sq_q(p_ex_q, num_steps, dt, M, "left")))

    RE_u = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
    RE_c = E_c / c_ex_norm if c_ex_norm > 0 else np.nan
    RE_p = E_p / p_ex_norm if p_ex_norm > 0 else np.nan

    state_misfit_q = np.concatenate([np.zeros(nodes), u_sol - uhat_dof])
    control_q = np.concatenate([np.zeros(nodes), c_sol])
    cost_state = 0.5 * l2_norm_sq_q(state_misfit_q, num_steps, dt, M, "right")
    cost_control = beta / 2 * l2_norm_sq_q(control_q, num_steps, dt, M, "right")
    cost_functional = float(cost_state + cost_control)

    final_start = (num_steps - 1) * nodes
    final_end = num_steps * nodes
    u_ex_final_grid = u_ex[final_start:final_end].reshape((sqnodes, sqnodes))
    c_ex_final_grid = c_ex[final_start:final_end].reshape((sqnodes, sqnodes))
    p_ex_final_grid = p_ex[final_start:final_end].reshape((sqnodes, sqnodes))
    uhat_final_grid = uhat_re[final_start:final_end].reshape((sqnodes, sqnodes))
    u_final_grid = u_re[final_start:final_end].reshape((sqnodes, sqnodes))
    c_final_grid = c_re[final_start:final_end].reshape((sqnodes, sqnodes))
    p_final_grid = p_re[final_start:final_end].reshape((sqnodes, sqnodes))

    extent = [a1, a2, a1, a2]
    plot_solution_pair(
        u_ex_final_grid,
        u_final_grid,
        r"Exact state $u(T)$",
        r"Computed state $u(T)$",
        extent,
        run_out_dir / "state_final_comparison.pdf",
        show_plots=show_plots,
    )
    plot_solution_pair(
        uhat_final_grid,
        u_final_grid,
        r"Target state $\hat{u}(T)$",
        r"Computed state $u(T)$",
        extent,
        run_out_dir / "target_state_final_comparison.pdf",
        show_plots=show_plots,
    )
    plot_solution_pair(
        c_ex_final_grid,
        c_final_grid,
        r"Exact control $c(T)$",
        r"Computed control $c(T)$",
        extent,
        run_out_dir / "control_final_comparison.pdf",
        show_plots=show_plots,
    )
    plot_solution_pair(
        p_ex_final_grid,
        p_final_grid,
        r"Exact adjoint $p(T)$",
        r"Computed adjoint $p(T)$",
        extent,
        run_out_dir / "adjoint_final_comparison.pdf",
        show_plots=show_plots,
    )

    fig = plt.figure(figsize=(8, 5))
    plt.plot(time_points, rel_errs_u, label="u")
    plt.plot(time_points, rel_errs_c, label="c")
    plt.plot(time_points, rel_errs_p, label="p")
    plt.xlabel("t")
    plt.ylabel(r"Relative $L^2(\Omega)$ error")
    plt.yscale("log")
    plt.title("Relative Error Evolution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(run_out_dir / "relative_error_evolution.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(time_points, abs_errs_u, label="u")
    plt.plot(time_points, abs_errs_c, label="c")
    plt.plot(time_points, abs_errs_p, label="p")
    plt.xlabel("t")
    plt.ylabel(r"Absolute $L^2(\Omega)$ error")
    plt.yscale("log")
    plt.title("Absolute Error Evolution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(run_out_dir / "absolute_error_evolution.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    params = {
        "a1": a1,
        "a2": a2,
        "deltax": deltax,
        "dt": dt,
        "T": T,
        "num_steps": num_steps,
        "intervals_line": intervals_line,
        "beta": beta,
        "nodes": nodes,
        "sqnodes": sqnodes,
        "show_plots": show_plots,
    }
    summary = {
        "err_u": E_u,
        "err_c": E_c,
        "err_p": E_p,
        "rel_err_u": float(RE_u),
        "rel_err_c": float(RE_c),
        "rel_err_p": float(RE_p),
        "cost_state": float(cost_state),
        "cost_control": float(cost_control),
        "cost_functional": cost_functional,
        "error_norm_rules": {
            "u": "right rectangle with zero initial error slice",
            "c": "right rectangle with zero initial error slice",
            "p": "left rectangle with zero terminal error slice",
        },
        "cost_norm_rules": {
            "state_misfit": "right rectangle with zero initial misfit slice",
            "control": "right rectangle with zero initial control slice",
        },
        "finaltime_abs_err_u": float(abs_errs_u[-1]),
        "finaltime_abs_err_c": float(abs_errs_c[-1]),
        "finaltime_abs_err_p": float(abs_errs_p[-1]),
        "finaltime_rel_err_u": float(rel_errs_u[-1]),
        "finaltime_rel_err_c": float(rel_errs_c[-1]) if not np.isnan(rel_errs_c[-1]) else None,
        "finaltime_rel_err_p": float(rel_errs_p[-1]) if not np.isnan(rel_errs_p[-1]) else None,
    }

    np.save(run_out_dir / "u_sol.npy", u_sol)
    np.save(run_out_dir / "c_sol.npy", c_sol)
    np.save(run_out_dir / "p_sol.npy", p_sol)
    np.save(run_out_dir / "u_re.npy", u_re)
    np.save(run_out_dir / "c_re.npy", c_re)
    np.save(run_out_dir / "p_re.npy", p_re)
    np.save(run_out_dir / "u_ex.npy", u_ex)
    np.save(run_out_dir / "c_ex.npy", c_ex)
    np.save(run_out_dir / "p_ex.npy", p_ex)
    np.save(run_out_dir / "uhat.npy", uhat)
    np.save(run_out_dir / "uhat_re.npy", uhat_re)
    np.save(run_out_dir / "u0.npy", u0)
    np.save(run_out_dir / "X.npy", X)
    np.save(run_out_dir / "Y.npy", Y)
    np.save(run_out_dir / "time_points.npy", time_points)
    np.save(run_out_dir / "rel_errs_u.npy", np.asarray(rel_errs_u))
    np.save(run_out_dir / "rel_errs_c.npy", np.asarray(rel_errs_c))
    np.save(run_out_dir / "rel_errs_p.npy", np.asarray(rel_errs_p))
    np.save(run_out_dir / "abs_errs_u.npy", np.asarray(abs_errs_u))
    np.save(run_out_dir / "abs_errs_c.npy", np.asarray(abs_errs_c))
    np.save(run_out_dir / "abs_errs_p.npy", np.asarray(abs_errs_p))
    np.save(run_out_dir / "errors_mixed_rectangle.npy", np.asarray([E_u, E_c, E_p, RE_u, RE_c, RE_p]))

    with open(run_out_dir / "parameters.json", "w") as f_out:
        json.dump(params, f_out, indent=2)
    with open(run_out_dir / "summary.json", "w") as f_out:
        json.dump(summary, f_out, indent=2)

    print("\nHeat exact solution problem, all-time optimization")
    print("Saved outputs to {}".format(run_out_dir))
    print("dx={}, dt={}, T={}, nodes={}, num_steps={}".format(deltax, dt, T, nodes, num_steps))
    print("\nRelative L2(Q) errors, mixed rectangle rules")
    print("u:", RE_u)
    print("c:", RE_c)
    print("p:", RE_p)
    print("\nAbsolute L2(Q) errors, mixed rectangle rules")
    print("u:", E_u)
    print("c:", E_c)
    print("p:", E_p)
    print("\nCost functional")
    print("state term:", float(cost_state))
    print("control term:", float(cost_control))
    print("total:", cost_functional)

    return summary

######## SOLVE #####################################################################################

for deltax in deltax_values:
    summary = solve_heat_test(
        deltax=deltax,
        beta=beta,
        T=T,
        a1=a1,
        a2=a2,
        out_dir=out_dir,
        show_plots=show_plots,
    )
