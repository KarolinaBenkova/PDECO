from pathlib import Path
import json

import dolfin as df
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from poisson.solver import (
    build_poisson_dirichlet_operators,
    solve_poisson_adjoint,
    solve_poisson_state_dirichlet,
)
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from shared.norms import l2_norm_sq_omega

# ---------------------------------------------------------------------------
### PDE-constrained optimisation problem for the Poisson equation
# min_{u,c} 1/2*||u-\hat{u}||^2 + beta/2*||c||^2  (norms in L^2(Omega))
# subject to:
#       - grad^2 u = c + f         in Omega
#                  u = g           on boundary
#
# Optimality conditions:
#  - grad^2 u = c + f                    in Omega
#  - grad^2 p = \hat{u} - u              in Omega
#           c = proj_[c_lower,c_upper] (1/beta * p)
#                  u = g, p = 0          on boundary
# ---------------------------------------------------------------------------


def boundary(_, on_boundary):
    return on_boundary


def cost_functional_stationary(state, target, control, beta, M):
    """
    Stationary L2(Omega) cost functional.
    """
    return 0.5 * (
        l2_norm_sq_omega(state - target, M) + beta * l2_norm_sq_omega(control, M)
    )


def solve_state_for_armijo(control, forcing, K, M, boundary_nodes_dof):
    """
    Small wrapper so the stationary Armijo helper can recompute the state after
    projection becomes active.
    """
    return solve_poisson_state_dirichlet(
        K,
        M,
        control,
        forcing,
        boundary_nodes_dof,
        boundary_value=u_boundary_value,
    )


def armijo_line_search_stationary(
    state,
    control,
    direction,
    target,
    beta,
    M,
    c_lower,
    c_upper,
    costfun_init,
    pde_solver,
    gam=1e-4,
    max_iter=10,
    s0=1.0,
):
    """
    Projected Armijo line search for the stationary Poisson control problem.
    This is adapted from the general function armijo_line_search suitable for
    time-evolving problems.
    """
    s = s0
    armijo = float("inf")
    control_dif_l2 = 1.0

    for k in range(max_iter):
        print(f"{k=}")
        c_unprojected = control + s * direction
        c_trial = np.clip(c_unprojected, c_lower, c_upper)
        state_trial = pde_solver(c_trial)

        costfun_trial = cost_functional_stationary(state_trial, target, c_trial, beta, M)
        armijo = costfun_trial - costfun_init
        control_dif_l2 = l2_norm_sq_omega(c_trial - control, M)
        s_last = s

        print(f"Updated cost={costfun_trial}, Orig. cost={costfun_init}")
        print(f"Cost difference={armijo}")
        print(f"Threshold value: {-gam / s * control_dif_l2=}")

        if armijo <= -gam / s * control_dif_l2:
            print(f"Converged in {k + 1} iterations: Armijo condition satisfied.")
            break
        s /= 2.0

    if armijo > -gam / s_last * control_dif_l2:
        print(f"Stopped: Maximum number of iterations reached ({max_iter}).")

    return state_trial, c_trial, costfun_trial, k + 1, s_last


def plot_solution_pair(
    exact_field,
    computed_field,
    title_exact,
    title_computed,
    extent,
    out_path,
    cmap="Greys",
    center_zero=False,
    show_plots=False,
):
    """
    Save a thesis-quality side-by-side comparison plot.
    """
    vmin = min(np.amin(exact_field), np.amin(computed_field))
    vmax = max(np.amax(exact_field), np.amax(computed_field))
    use_centered_norm = center_zero and vmin < 0.0 and vmax > 0.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax) if use_centered_norm else None

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)

    im0 = axes[0].imshow(
        exact_field,
        origin="lower",
        extent=extent,
        cmap=cmap,
        norm=norm,
        vmin=None if norm else vmin,
        vmax=None if norm else vmax,
    )
    axes[0].set_title(title_exact)

    axes[1].imshow(
        computed_field,
        origin="lower",
        extent=extent,
        cmap=cmap,
        norm=norm,
        vmin=None if norm else vmin,
        vmax=None if norm else vmax,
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


# Set output locations relative to this file
script_dir = Path(__file__).resolve().parent
out_dir = script_dir.parent / "outputs" / "example2_poisson_projectedGD"
out_dir.mkdir(parents=True, exist_ok=True)

# Select benchmark
benchmark = "example_projected"
# benchmark = "vignette1"

if benchmark == "example_projected":
    a1 = 0
    a2 = 1
    c_lower = 0.0
    c_upper = 0.5
    k1 = 2
    k2 = 3
    const = 1.0
    u_boundary_value = 0.0
    beta = 0.1
    deltax = 0.05
elif benchmark == "vignette1":
    a1 = -1
    a2 = 1
    c_lower = -10.0
    c_upper = 10.0
    k1 = 1
    k2 = 1
    const = 4.0
    u_boundary_value = 1.0
    beta = 0.001
    deltax = 0.025
else:
    raise ValueError("Unknown benchmark '{}'".format(benchmark))

intervals_line = round((a2 - a1) / deltax)

tol = 1e-5
max_pgd_iters = 1000
show_plots = False

mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
sqnodes = int(round(np.sqrt(nodes)))
vertex_to_dof = df.vertex_to_dof_map(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X, Y)

run_name = f"{benchmark}_dx{deltax}_beta{beta}_k1{k1}_k2{k2}".replace(".", "p")
run_out_dir = out_dir / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)


def uex(X, Y):
    if benchmark == "example_projected":
        return 1 / (2 * (k1 * np.pi) ** 2) * np.sin(k1 * np.pi * X) * np.sin(k1 * np.pi * Y)
    if benchmark == "vignette1":
        return const / (2 * np.pi**2) * np.sin(np.pi * X) * np.sin(np.pi * Y) + 1
    raise ValueError("Unknown benchmark '{}'".format(benchmark))


def pex(X, Y):
    if benchmark == "example_projected":
        return beta * np.sin(k2 * np.pi * X) * np.sin(k2 * np.pi * Y)
    if benchmark == "vignette1":
        return const * beta * np.sin(np.pi * X) * np.sin(np.pi * Y)
    raise ValueError("Unknown benchmark '{}'".format(benchmark))


def cex(X, Y):
    if benchmark == "example_projected":
        control_exact = np.sin(k2 * np.pi * X) * np.sin(k2 * np.pi * Y)
    elif benchmark == "vignette1":
        control_exact = const * np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        raise ValueError("Unknown benchmark '{}'".format(benchmark))
    return np.clip(control_exact, c_lower, c_upper)


def fex(X, Y):
    if benchmark == "example_projected":
        return np.sin(k1 * np.pi * X) * np.sin(k1 * np.pi * Y) - cex(X, Y)
    if benchmark == "vignette1":
        # This reuses the [-1,1]^2 sinusoidal benchmark structure from
        # run_poisson.py while keeping the homogeneous Dirichlet formulation
        # used by the projected-GD script.
        return np.zeros_like(X)
    raise ValueError("Unknown benchmark '{}'".format(benchmark))


def uhat(X, Y):
    if benchmark == "example_projected":
        return uex(X, Y) + 2 * (k2 * np.pi) ** 2 * pex(X, Y)
    if benchmark == "vignette1":
        return const * (2 * np.pi**2 * beta + 1 / (2 * np.pi**2)) * np.sin(np.pi * X) * np.sin(np.pi * Y) + 1
    raise ValueError("Unknown benchmark '{}'".format(benchmark))


boundary_nodes = []
for n in range(nodes):
    if n % sqnodes in [0, sqnodes - 1] or n < sqnodes or n >= nodes - sqnodes:
        boundary_nodes.append(n)
boundary_nodes = np.array(boundary_nodes)
boundary_nodes_dof = [int(vertex_to_dof[i]) for i in boundary_nodes]

zero_dbc = df.Constant(0.0)
bc_zero = df.DirichletBC(V, zero_dbc, boundary)
M, K = build_poisson_dirichlet_operators(V, bc_zero)

uhat_orig = uhat(X, Y).reshape(nodes)
f_orig = fex(X, Y).reshape(nodes)
u_ex = uex(X, Y).reshape(nodes)
c_ex = cex(X, Y).reshape(nodes)
p_ex = pex(X, Y).reshape(nodes)

uhat_vec = reorder_vector_to_dof(uhat_orig, 1, nodes, vertex_to_dof)
f_vec = reorder_vector_to_dof(f_orig, 1, nodes, vertex_to_dof)
u_ex_dof = reorder_vector_to_dof(u_ex, 1, nodes, vertex_to_dof)
c_ex_dof = reorder_vector_to_dof(c_ex, 1, nodes, vertex_to_dof)
p_ex_dof = reorder_vector_to_dof(p_ex, 1, nodes, vertex_to_dof)

params = {
    "benchmark": benchmark,
    "a1": a1,
    "a2": a2,
    "deltax": deltax,
    "intervals_line": intervals_line,
    "beta": beta,
    "c_upper": c_upper,
    "c_lower": c_lower,
    "k1": k1,
    "k2": k2,
    "u_boundary_value": u_boundary_value,
    "tol": tol,
    "max_pgd_iters": max_pgd_iters,
    "nodes": nodes,
    "sqnodes": sqnodes,
    "show_plots": show_plots,
}

# cn = 0.1 * np.ones(nodes)
# cn = np.ones(nodes)
cn = np.zeros(nodes)

un = solve_poisson_state_dirichlet(
    K,
    M,
    cn,
    f_vec,
    boundary_nodes_dof,
    boundary_value=u_boundary_value,
)
pn = np.zeros(nodes)
dn = np.zeros(nodes)
pn = solve_poisson_adjoint(
    K,
    M,
    un,
    uhat_vec,
    boundary_nodes_dof,
)

cost_fun_n = cost_functional_stationary(un, uhat_vec, cn, beta, M)
cost_fun_vals = []
armijo_iters = []
step_sizes = []
gradient_norms = []

stop_crit = np.inf
it = 0

print(f"dx={deltax}, {beta=}")
print("Starting projected gradient descent method...")

while (stop_crit >= tol) and it < max_pgd_iters:

    it += 1
    print(f"\n{it=}")

    dn = -(beta * cn - pn)

    print("Starting Armijo line search...")
    unp1, cnp1, cost_fun_np1, armijo_iter, step_size = armijo_line_search_stationary(
        un,
        cn,
        dn,
        uhat_vec,
        beta,
        M,
        c_lower,
        c_upper,
        cost_fun_n,
        lambda c_trial: solve_state_for_armijo(c_trial, f_vec, K, M, boundary_nodes_dof),
        gam=1e-4,
        max_iter=10,
        s0=1.0,
    )
    armijo_iters.append(armijo_iter)
    step_sizes.append(step_size)

    control_norm_sq = l2_norm_sq_omega(cn, M)
    if control_norm_sq > 0:
        stop_crit = np.sqrt(l2_norm_sq_omega(cnp1 - cn, M) / control_norm_sq)
    else:
        stop_crit = np.inf

    cost_fun_n = cost_fun_np1
    cn = cnp1
    un = unp1
    print("Solving adjoint equation...")
    pn = solve_poisson_adjoint(
        K,
        M,
        un,
        uhat_vec,
        boundary_nodes_dof,
    )

    gradient_norm = np.sqrt(l2_norm_sq_omega(beta * cn - pn, M))
    gradient_norms.append(float(gradient_norm))
    cost_fun_vals.append(float(cost_fun_np1))

    print(f"{stop_crit=}")

    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(cost_fun_vals) + 1), cost_fun_vals)
    plt.xlabel("PGD iteration")
    plt.ylabel("Cost functional")
    plt.title("Cost Functional Evolution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_out_dir / "cost_functional_evolution.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

final_gradient_norm = float(np.sqrt(l2_norm_sq_omega(beta * cn - pn, M)))

u_re = reorder_vector_from_dof(un, 1, nodes, vertex_to_dof)
c_re = reorder_vector_from_dof(cn, 1, nodes, vertex_to_dof)
p_re = reorder_vector_from_dof(pn, 1, nodes, vertex_to_dof)
uhat_re = reorder_vector_from_dof(uhat_vec, 1, nodes, vertex_to_dof)
f_re = reorder_vector_from_dof(f_vec, 1, nodes, vertex_to_dof)

E_u = float(np.sqrt(l2_norm_sq_omega(u_ex_dof - un, M)))
E_c = float(np.sqrt(l2_norm_sq_omega(c_ex_dof - cn, M)))
E_p = float(np.sqrt(l2_norm_sq_omega(p_ex_dof - pn, M)))

u_ex_norm = float(np.sqrt(l2_norm_sq_omega(u_ex_dof, M)))
c_ex_norm = float(np.sqrt(l2_norm_sq_omega(c_ex_dof, M)))
p_ex_norm = float(np.sqrt(l2_norm_sq_omega(p_ex_dof, M)))

RE_u = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
RE_c = E_c / c_ex_norm if c_ex_norm > 0 else np.nan
RE_p = E_p / p_ex_norm if p_ex_norm > 0 else np.nan

u_ex_grid = u_ex.reshape((sqnodes, sqnodes))
c_ex_grid = c_ex.reshape((sqnodes, sqnodes))
p_ex_grid = p_ex.reshape((sqnodes, sqnodes))
u_re_grid = u_re.reshape((sqnodes, sqnodes))
c_re_grid = c_re.reshape((sqnodes, sqnodes))
p_re_grid = p_re.reshape((sqnodes, sqnodes))

extent = [a1, a2, a1, a2]
plot_solution_pair(
    u_ex_grid,
    u_re_grid,
    r"Exact state $u$",
    r"Computed state $u$",
    extent,
    run_out_dir / "state_comparison.pdf",
    cmap="RdBu_r",
    show_plots=show_plots,
)
plot_solution_pair(
    c_ex_grid,
    c_re_grid,
    r"Exact control $c$",
    r"Computed control $c$",
    extent,
    run_out_dir / "control_comparison.pdf",
    cmap="Greys",
    center_zero=True,
    show_plots=show_plots,
)
plot_solution_pair(
    p_ex_grid,
    p_re_grid,
    r"Exact adjoint $p$",
    r"Computed adjoint $p$",
    extent,
    run_out_dir / "adjoint_comparison.pdf",
    cmap="RdBu_r",
    center_zero=True,
    show_plots=show_plots,
)

plot_solution_pair(
    u_ex_grid,
    u_re_grid,
    "",
    "",
    extent,
    run_out_dir / "state_comparison_notitle.pdf",
    cmap="RdBu_r",
    show_plots=show_plots,
)
plot_solution_pair(
    c_ex_grid,
    c_re_grid,
    "",
    "",
    extent,
    run_out_dir / "control_comparison_notitle.pdf",
    cmap="Greys",
    center_zero=True,
    show_plots=show_plots,
)
plot_solution_pair(
    p_ex_grid,
    p_re_grid,
    "",
    "",
    extent,
    run_out_dir / "adjoint_comparison_notitle.pdf",
    cmap="RdBu_r",
    center_zero=True,
    show_plots=show_plots,
)


np.save(run_out_dir / "un.npy", un)
np.save(run_out_dir / "cn.npy", cn)
np.save(run_out_dir / "pn.npy", pn)
np.save(run_out_dir / "dn.npy", dn)
np.save(run_out_dir / "uhat_vec.npy", uhat_vec)
np.save(run_out_dir / "f_vec.npy", f_vec)
np.save(run_out_dir / "u_re.npy", u_re)
np.save(run_out_dir / "c_re.npy", c_re)
np.save(run_out_dir / "p_re.npy", p_re)
np.save(run_out_dir / "uhat_re.npy", uhat_re)
np.save(run_out_dir / "f_re.npy", f_re)
np.save(run_out_dir / "u_ex.npy", u_ex)
np.save(run_out_dir / "c_ex.npy", c_ex)
np.save(run_out_dir / "p_ex.npy", p_ex)
np.save(run_out_dir / "X.npy", X)
np.save(run_out_dir / "Y.npy", Y)
np.save(run_out_dir / "cost_fun_vals.npy", np.asarray(cost_fun_vals))
np.save(run_out_dir / "armijo_iters.npy", np.asarray(armijo_iters))
np.save(run_out_dir / "step_sizes.npy", np.asarray(step_sizes))
np.save(run_out_dir / "gradient_norms.npy", np.asarray(gradient_norms))

summary = {
    "stop_crit": float(stop_crit),
    "pgd_iterations": int(it),
    "armijo_iters": armijo_iters,
    "armijo_min": int(min(armijo_iters)) if armijo_iters else None,
    "armijo_max": int(max(armijo_iters)) if armijo_iters else None,
    "armijo_mean": float(np.mean(armijo_iters)) if armijo_iters else None,
    "armijo_total": int(sum(armijo_iters)) if armijo_iters else None,
    "final_cost": float(cost_fun_n),
    "final_step_size": float(step_sizes[-1]) if step_sizes else None,
    "final_gradient_norm": final_gradient_norm,
    "err_u": E_u,
    "err_c": E_c,
    "err_p": E_p,
    "rel_err_u": float(RE_u),
    "rel_err_c": float(RE_c),
    "rel_err_p": float(RE_p),
}

with open(run_out_dir / "parameters.json", "w") as f:
    json.dump(params, f, indent=2)

with open(run_out_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nThe script has finished running.\n")
print(f"Saved outputs to {run_out_dir}")
print(
    f"SC1 (c): {stop_crit}\n"
    f"PGD iterations: {it}\n"
    f"dx={deltax}\n"
)
print(f"Armijo iterations per PGD iteration: {armijo_iters}")
if armijo_iters:
    print(
        "Armijo summary: min={}, max={}, mean={:.2f}, total={}".format(
            min(armijo_iters),
            max(armijo_iters),
            np.mean(armijo_iters),
            sum(armijo_iters),
        )
    )
print(f"{beta=}")
print("\nRelative errors")
print("u:", RE_u)
print("c:", RE_c)
print("p:", RE_p)
print("\nAbsolute L2(Omega) errors")
print("u:", E_u)
print("c:", E_c)
print("p:", E_p)
print("Final gradient norm:", final_gradient_norm)
print("Final cost:", cost_fun_n)
