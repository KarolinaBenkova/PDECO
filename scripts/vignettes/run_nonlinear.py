from pathlib import Path
import json
from timeit import default_timer as timer

import dolfin as df
import matplotlib.pyplot as plt
import numpy as np
import pyamg
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, minres, spsolve

from shared.assembly import assemble_sparse
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from shared.iterative_solvers import MinresCounter, chebyshev_semi_iter
from shared.norms import l2_norm_sq_q

# ----------------------------------------------------------------------------
# Script to solve the PDECO problem with nonlinear equation
# ----------------------------------------------------------------------------
# Solves the PDECO problem below all-at-once with MINRES
# min_c 1/2*||u(T) - û_T||² + β/2*||c||² (L²-norms over Ω and Ω × [0,T])
# subject to:
#   du/dt + D_u ∇^2 u - u + (1/3)*u³ = c      in Ω × [0,T]
#                              ∂u/∂n = 0      on ∂Ω × [0,T]
#                               u(0) = u0(x)  in Ω

# Additional optimality conditions:
# - Adjoint equation, BC and final-time condition
#   -dp/dt + D_p ∇^2 p - p + u²*p = 0           in Ω × [0,T]
#                           ∂p/∂n = 0           on ∂Ω × [0,T]
#                            p(T) = û_T - u(T)  in Ω
# - Gradient equation:    β*c - p = 0           in Ω × [0,T]
# ---------------------------------------------------------------------------


def exact_state(t, X, Y):
    return np.exp(t) * np.cos(np.pi * X) * np.cos(np.pi * Y)


def exact_adjoint(t, X, Y, T, beta):
    phi = np.cos(np.pi * X) * np.cos(np.pi * Y)
    coeff = 2 * np.pi**2 * beta * (np.exp(t) - np.exp(T))
    return coeff * phi


def exact_target(t, X, Y, T, beta):
    phi = np.cos(np.pi * X) * np.cos(np.pi * Y)
    a = 2 * np.pi**2 * (2 * np.pi**2 - 1) * beta * (np.exp(t) - np.exp(T))
    a += np.exp(t) * (1 - 2 * np.pi**2 * beta)
    b = 2 * np.pi**2 * beta * (np.exp(t) - np.exp(T)) * np.exp(2 * t)
    return a * phi + b * phi**3


def relative_error(new, reference):
    ref_norm = np.linalg.norm(reference)
    if ref_norm == 0:
        return 0.0 if np.linalg.norm(new) == 0 else np.inf
    return np.linalg.norm(new - reference) / ref_norm


def system_matrix(B11, B12s, block_diag_12, block_diag_22, num_steps, nodes):
    n = 2 * (num_steps - 1) * nodes

    def mv(vec):
        m = n // 2
        z1 = vec[:m]
        z2 = vec[m:]
        x1 = np.zeros(m)
        x2 = np.zeros(m)
        a = nodes

        x1[:a] = B11 * z1[:a] + block_diag_12[0] * z2[:a]

        for i in range(2, num_steps):
            x1[(i - 1) * a : i * a] = (
                B11 * z1[(i - 1) * a : i * a]
                + B12s * z2[(i - 2) * a : (i - 1) * a]
                + block_diag_12[i - 1] * z2[(i - 1) * a : i * a]
            )

        for i in range(1, num_steps - 1):
            s_i = (i - 1) * a
            e_i = i * a
            x2[s_i:e_i] = (
                block_diag_12[i - 1] * z1[s_i:e_i]
                + B12s * z1[e_i : (i + 1) * a]
                + block_diag_22[i - 1] * z2[s_i:e_i]
            )

        x2[(num_steps - 2) * a :] = (
            block_diag_12[num_steps - 2] * z1[(num_steps - 2) * a :]
            + block_diag_22[num_steps - 2] * z2[(num_steps - 2) * a :]
        )
        return np.concatenate((x1, x2))

    return LinearOperator((n, n), matvec=mv, dtype=np.float64)


def preconditioner_matrix(B11, B12s, schur_solvers, num_steps, nodes):
    n = 2 * (num_steps - 1) * nodes
    B11diag = B11.diagonal()

    def mv(vec):
        m = n // 2
        z1 = vec[:m]
        z2 = vec[m:]
        x1 = np.zeros(m)
        x2 = np.zeros(m)
        y_aux = np.zeros(m)
        a = nodes

        for i in range(1, num_steps):
            x1[(i - 1) * a : i * a] = chebyshev_semi_iter(
                z1[(i - 1) * a : i * a], B11, B11diag, 20, 0.5, 2
            )

        y_aux[(num_steps - 2) * a :] = schur_solvers[-1].solve(
            z2[(num_steps - 2) * a :], tol=0.0, maxiter=6, cycle="V"
        )

        for i in reversed(range(1, num_steps - 1)):
            rhs = z2[(i - 1) * a : i * a] - B12s * y_aux[i * a : (i + 1) * a]
            y_aux[(i - 1) * a : i * a] = schur_solvers[i - 1].solve(
                rhs, tol=0.0, maxiter=6, cycle="V"
            )

        x2[:a] = schur_solvers[0].solve(
            B11 * y_aux[:a], tol=0.0, maxiter=6, cycle="V"
        )

        for i in range(1, num_steps - 1):
            rhs = B11 * y_aux[i * a : (i + 1) * a] - B12s * x2[(i - 1) * a : i * a]
            x2[i * a : (i + 1) * a] = schur_solvers[i].solve(
                rhs, tol=0.0, maxiter=6, cycle="V"
            )

        return np.concatenate((x1, x2))

    return LinearOperator((n, n), matvec=mv, dtype=np.float64)


def plot_final_pair(exact_field, computed_field, title_exact, title_computed, out_path):
    vmin = min(np.amin(exact_field), np.amin(computed_field))
    vmax = max(np.amax(exact_field), np.amax(computed_field))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
    im = axes[0].imshow(exact_field, origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[0].set_title(title_exact)
    axes[1].imshow(computed_field, origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[1].set_title(title_computed)
    for ax in axes:
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")
    fig.colorbar(im, ax=axes, fraction=0.04, pad=0.03)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def solve_nonlinear_test(
    deltax,
    beta,
    T,
    a1,
    a2,
    out_dir,
    show_plots=False,
    tol_newton=1e-6,
    tol_minres=1e-7,
):
    dt = 2 * deltax**2
    num_steps = round(T / dt)
    intervals_line = round((a2 - a1) / deltax)

    mesh = df.UnitSquareMesh(intervals_line, intervals_line)
    V = df.FunctionSpace(mesh, "CG", 1)
    nodes = V.dim()
    sqnodes = round(np.sqrt(nodes))
    vertex_to_dof = df.vertex_to_dof_map(V)

    u = df.TrialFunction(V)
    p = df.TrialFunction(V)
    v1 = df.TestFunction(V)
    v2 = df.TestFunction(V)

    X = np.arange(a1, a2 + deltax, deltax)
    Y = np.arange(a1, a2 + deltax, deltax)
    X, Y = np.meshgrid(X, Y)
    time_points = np.linspace(0.0, T, num_steps + 1)

    run_name = "dx{:g}_dt{:g}_T{:g}_beta{:g}".format(deltax, dt, T, beta).replace(".", "p")
    run_out_dir = out_dir / run_name
    run_out_dir.mkdir(parents=True, exist_ok=True)

    start_time = timer()

    M = assemble_sparse(u * v1 * df.dx)
    K = assemble_sparse(df.dot(df.grad(u), df.grad(v1)) * df.dx)
    M_sub = -M
    M_br = -dt * M
    M_prec = (dt / beta) * M
    A_state_base = (1 - dt) * M + dt * K
    A_reaction_base = (1 / dt - 1) * M + K
    E_block = (dt / np.sqrt(beta)) * M

    u0_vertex = exact_state(0.0, X, Y).reshape(nodes)
    u0_dof = reorder_vector_to_dof(u0_vertex, 1, nodes, vertex_to_dof)

    u0_fun = df.Function(V)
    u0_fun.vector().set_local(u0_dof)
    u_old_fun = df.Function(V)
    p_old_fun = df.Function(V)
    p_old_0_fun = df.Function(V)
    u_old_N_fun = df.Function(V)

    f_expr = df.Expression(
        "2*pow(pi,2)*exp(T)*cos(pi*x[0])*cos(pi*x[1]) + exp(3*tm)/3*pow(cos(pi*x[0])*cos(pi*x[1]),3)",
        tm=0.0,
        T=T,
        degree=4,
    )
    uhat_expr = df.Expression(
        "(c1*(exp(tm)-exp(T)) + c2*exp(tm)) * cos(pi*x[0])*cos(pi*x[1]) + c3*(exp(tm)-exp(T)) * exp(2*tm) * pow(cos(pi*x[0])*cos(pi*x[1]),3)",
        tm=0.0,
        T=T,
        c1=2 * np.pi**2 * (2 * np.pi**2 - 1) * beta,
        c2=1 - 2 * np.pi**2 * beta,
        c3=2 * np.pi**2 * beta,
        degree=4,
    )

    p_old_times = np.zeros((num_steps - 1) * nodes)
    u_old_times = np.zeros((num_steps - 1) * nodes)
    u_old_N = reorder_vector_to_dof(exact_state(T, X, Y).reshape(nodes), 1, nodes, vertex_to_dof)
    p_old_0 = reorder_vector_to_dof(exact_adjoint(0.0, X, Y, T, beta).reshape(nodes), 1, nodes, vertex_to_dof)

    M_usq0 = assemble_sparse((u0_fun**2) * u * v1 * df.dx)

    max_newton = 25
    rel_err_u = rel_err_p = 10.0
    minres_iterations = []
    minres_info = []
    newton_history = []
    it = 0

    while (
        (rel_err_u > tol_newton or rel_err_p > tol_newton)
        and it < max_newton
    ):
        UR_BL_diag = []
        BR_diag = []
        rhs_vec = np.zeros(2 * (num_steps - 1) * nodes)

        for n in range(1, num_steps):
            start = (n - 1) * nodes
            end = n * nodes
            shift = (num_steps - 1) * nodes

            u_old = u_old_times[start:end]
            p_old = p_old_times[start:end]
            u_old_fun.vector().set_local(u_old)
            p_old_fun.vector().set_local(p_old)

            t = n * dt
            f_expr.tm = t
            uhat_expr.tm = t

            if n == 1:
                rhs_u = dt * (2.0 / 3.0 * u_old_fun**3 * v1 * df.dx + f_expr * v1 * df.dx) + u0_fun * v1 * df.dx
            else:
                rhs_u = dt * (2.0 / 3.0 * u_old_fun**3 * v1 * df.dx + f_expr * v1 * df.dx)
            rhs_p = dt * (uhat_expr * v2 * df.dx + 2 * u_old_fun**2 * p_old_fun * v2 * df.dx)

            rhs_vec[start:end] = np.asarray(df.assemble(rhs_u))
            rhs_vec[shift + start : shift + end] = -np.asarray(df.assemble(rhs_p))

            M_up = assemble_sparse(u_old_fun * p_old_fun * u * v1 * df.dx)
            M_usq = assemble_sparse((u_old_fun**2) * u * v1 * df.dx)
            UR_BL_diag.append(A_state_base + dt * M_usq)
            BR_diag.append(M_br - 2 * dt * M_up)

        counter = MinresCounter()
        C_op = system_matrix(M_prec, M_sub, UR_BL_diag, BR_diag, num_steps, nodes)
        schur_solvers = [
            pyamg.smoothed_aggregation_solver((E_block + block).tocsr()) for block in UR_BL_diag
        ]
        P_op = preconditioner_matrix(M_prec, M_sub, schur_solvers, num_steps, nodes)
        sol, info = minres(C_op, rhs_vec, tol=tol_minres, M=P_op, callback=counter)
        minres_iterations.append(counter.num_iterations)
        minres_info.append(info)
        if info < 0:
            raise RuntimeError(f"MINRES failed with info={info}")

        p_new_times = -sol[: (num_steps - 1) * nodes]
        u_new_times = sol[(num_steps - 1) * nodes :]

        p1 = p_new_times[:nodes]
        p_old_0_fun.vector().set_local(p_old_0)
        M_up0 = assemble_sparse(u0_fun * p_old_0_fun * u * v1 * df.dx)
        Mat = 2 * M_up0 + M
        Dp = A_reaction_base + M_usq0
        uhat_expr.tm = 0.0
        rhs_p0 = np.asarray(df.assemble(uhat_expr * v1 * df.dx + 2 * u0_fun**2 * p_old_0_fun * v1 * df.dx))
        rhs_p0 = rhs_p0 - Mat * u0_dof + (1 / dt) * M * p1
        p_new_0 = spsolve(Dp, rhs_p0)

        u_old_N_fun.vector().set_local(u_old_N)
        M_usqN = assemble_sparse((u_old_N_fun**2) * u * v1 * df.dx)
        Du = A_reaction_base + M_usqN
        f_expr.tm = T
        rhs_uN = np.asarray(df.assemble((2.0 / 3.0) * u_old_N_fun**3 * v1 * df.dx + f_expr * v1 * df.dx))
        rhs_uN = rhs_uN + (1 / dt) * M * u_new_times[(num_steps - 2) * nodes :]
        u_new_N = spsolve(Du, rhs_uN)

        u_new_all = np.concatenate((u_new_times, u_new_N))
        u_old_all = np.concatenate((u_old_times, u_old_N))
        p_new_all = np.concatenate((p_new_0, p_new_times))
        p_old_all = np.concatenate((p_old_0, p_old_times))
        rel_err_u = relative_error(u_new_all, u_old_all)
        rel_err_p = relative_error(p_new_all, p_old_all)
        newton_history.append(
            {
                "iter": it + 1,
                "rel_err_u": rel_err_u,
                "rel_err_p": rel_err_p,
                "minres_iterations": counter.num_iterations,
                "minres_info": info,
            }
        )

        u_old_times = u_new_times
        p_old_times = p_new_times
        u_old_N = u_new_N
        p_old_0 = p_new_0
        it += 1

    cpu_time = timer() - start_time

    u_sol_dof = np.zeros((num_steps + 1) * nodes)
    p_sol_dof = np.zeros((num_steps + 1) * nodes)
    u_sol_dof[:nodes] = u0_dof
    u_sol_dof[nodes : num_steps * nodes] = u_new_times
    u_sol_dof[num_steps * nodes :] = u_new_N
    p_sol_dof[:nodes] = p_new_0
    p_sol_dof[nodes : num_steps * nodes] = p_new_times
    c_sol_dof = p_sol_dof / beta

    u_re = reorder_vector_from_dof(u_sol_dof, num_steps + 1, nodes, vertex_to_dof)
    p_re = reorder_vector_from_dof(p_sol_dof, num_steps + 1, nodes, vertex_to_dof)
    c_re = reorder_vector_from_dof(c_sol_dof, num_steps + 1, nodes, vertex_to_dof)

    t_grid = time_points[:, None, None]
    X_grid = X[None, :, :]
    Y_grid = Y[None, :, :]
    u_ex_grid = exact_state(t_grid, X_grid, Y_grid)
    p_ex_grid = exact_adjoint(t_grid, X_grid, Y_grid, T, beta)
    c_ex_grid = p_ex_grid / beta
    uhat_grid = exact_target(t_grid, X_grid, Y_grid, T, beta)

    u_ex = u_ex_grid.reshape(num_steps + 1, nodes).reshape(-1)
    p_ex = p_ex_grid.reshape(num_steps + 1, nodes).reshape(-1)
    c_ex = c_ex_grid.reshape(num_steps + 1, nodes).reshape(-1)
    uhat_vec = uhat_grid.reshape(num_steps + 1, nodes).reshape(-1)

    u_ex_dof = reorder_vector_to_dof(u_ex, num_steps + 1, nodes, vertex_to_dof)
    p_ex_dof = reorder_vector_to_dof(p_ex, num_steps + 1, nodes, vertex_to_dof)
    c_ex_dof = reorder_vector_to_dof(c_ex, num_steps + 1, nodes, vertex_to_dof)

    rel_errs_u = []
    rel_errs_p = []
    rel_errs_c = []
    for i in range(num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes
        rel_errs_u.append(relative_error(u_re[start:end], u_ex[start:end]))
        rel_errs_p.append(relative_error(p_re[start:end], p_ex[start:end]))
        rel_errs_c.append(relative_error(c_re[start:end], c_ex[start:end]))

    E_u = float(np.sqrt(l2_norm_sq_q(u_sol_dof - u_ex_dof, num_steps, dt, M, "right")))
    E_p = float(np.sqrt(l2_norm_sq_q(p_sol_dof - p_ex_dof, num_steps, dt, M, "left")))
    E_c = float(np.sqrt(l2_norm_sq_q(c_sol_dof - c_ex_dof, num_steps, dt, M, "right")))

    u_ex_norm = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "right")))
    p_ex_norm = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "left")))
    c_ex_norm = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "right")))

    RE_u_Q = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
    RE_p_Q = E_p / p_ex_norm if p_ex_norm > 0 else np.nan
    RE_c_Q = E_c / c_ex_norm if c_ex_norm > 0 else np.nan

    E_u_trapezoidal = float(np.sqrt(l2_norm_sq_q(u_sol_dof - u_ex_dof, num_steps, dt, M, "trapezoidal")))
    E_p_trapezoidal = float(np.sqrt(l2_norm_sq_q(p_sol_dof - p_ex_dof, num_steps, dt, M, "trapezoidal")))
    E_c_trapezoidal = float(np.sqrt(l2_norm_sq_q(c_sol_dof - c_ex_dof, num_steps, dt, M, "trapezoidal")))

    u_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "trapezoidal")))
    p_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "trapezoidal")))
    c_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "trapezoidal")))

    RE_u_trapezoidal = E_u_trapezoidal / u_ex_norm_trapezoidal if u_ex_norm_trapezoidal > 0 else np.nan
    RE_p_trapezoidal = E_p_trapezoidal / p_ex_norm_trapezoidal if p_ex_norm_trapezoidal > 0 else np.nan
    RE_c_trapezoidal = E_c_trapezoidal / c_ex_norm_trapezoidal if c_ex_norm_trapezoidal > 0 else np.nan

    params = {
        "a1": a1,
        "a2": a2,
        "deltax": deltax,
        "dt": dt,
        "T": T,
        "num_steps": num_steps,
        "beta": beta,
        "nodes": nodes,
        "elements": int(mesh.num_cells()),
        "show_plots": bool(show_plots),
        "tol_newton": tol_newton,
        "tol_minres": tol_minres,
        "solver": "minres",
        "endpoint_solver": "spsolve",
        "preconditioner_state_block": "chebyshev_semi_iter",
        "preconditioner_schur_block": "pyamg_smoothed_aggregation",
    }
    summary = {
        "cpu_time_sec": cpu_time,
        "newton_iterations": it,
        "newton_converged": bool(rel_err_u <= tol_newton and rel_err_p <= tol_newton),
        "max_newton_iterations": max_newton,
        "minres_iterations_per_newton": minres_iterations,
        "minres_iterations_total": int(sum(minres_iterations)),
        "minres_info_per_newton": minres_info,
        "err_u": E_u,
        "err_p": E_p,
        "err_c": E_c,
        "rel_error_u_Q": float(RE_u_Q),
        "rel_error_p_Q": float(RE_p_Q),
        "rel_error_c_Q": float(RE_c_Q),
        "error_norm_rules": {
            "u": "right",
            "c": "right",
            "p": "left",
            "trapezoidal_saved_separately": True,
        },
        "err_u_trapezoidal": E_u_trapezoidal,
        "err_p_trapezoidal": E_p_trapezoidal,
        "err_c_trapezoidal": E_c_trapezoidal,
        "rel_err_u_trapezoidal": float(RE_u_trapezoidal),
        "rel_err_p_trapezoidal": float(RE_p_trapezoidal),
        "rel_err_c_trapezoidal": float(RE_c_trapezoidal),
        "max_rel_error_u_time": float(np.nanmax(rel_errs_u)),
        "max_rel_error_p_time": float(np.nanmax(rel_errs_p[:-1])),
        "max_rel_error_c_time": float(np.nanmax(rel_errs_c[:-1])),
        "rel_error_p0": float(rel_errs_p[0]),
        "rel_error_uT": float(rel_errs_u[-1]),
    }

    np.save(run_out_dir / "u_sol.npy", u_sol_dof)
    np.save(run_out_dir / "p_sol.npy", p_sol_dof)
    np.save(run_out_dir / "c_sol.npy", c_sol_dof)
    np.save(run_out_dir / "u_re.npy", u_re)
    np.save(run_out_dir / "p_re.npy", p_re)
    np.save(run_out_dir / "c_re.npy", c_re)
    np.save(run_out_dir / "u_ex.npy", u_ex)
    np.save(run_out_dir / "p_ex.npy", p_ex)
    np.save(run_out_dir / "c_ex.npy", c_ex)
    np.save(run_out_dir / "uhat.npy", uhat_vec)
    np.save(run_out_dir / "X.npy", X)
    np.save(run_out_dir / "Y.npy", Y)
    np.save(run_out_dir / "time_points.npy", time_points)
    np.save(run_out_dir / "rel_errs_u.npy", np.asarray(rel_errs_u))
    np.save(run_out_dir / "rel_errs_p.npy", np.asarray(rel_errs_p))
    np.save(run_out_dir / "rel_errs_c.npy", np.asarray(rel_errs_c))
    np.save(run_out_dir / "errors_rectangle.npy", np.asarray([E_u, E_c, E_p, RE_u_Q, RE_c_Q, RE_p_Q]))
    np.save(
        run_out_dir / "errors_trapezoidal.npy",
        np.asarray(
            [
                E_u_trapezoidal,
                E_c_trapezoidal,
                E_p_trapezoidal,
                RE_u_trapezoidal,
                RE_c_trapezoidal,
                RE_p_trapezoidal,
            ]
        ),
    )
    np.save(run_out_dir / "newton_history.npy", np.asarray(newton_history, dtype=object), allow_pickle=True)

    with open(run_out_dir / "parameters.json", "w") as f_out:
        json.dump(params, f_out, indent=2)
    with open(run_out_dir / "summary.json", "w") as f_out:
        json.dump(summary, f_out, indent=2)

    if show_plots:
        uN_ex = u_ex_grid[-1]
        p0_ex = p_ex_grid[0]
        plot_final_pair(uN_ex, u_re[num_steps * nodes :].reshape((sqnodes, sqnodes)),
                        r"Exact state $u(T)$", r"Numerical state $u(T)$",
                        run_out_dir / "state_final_comparison.pdf")
        plot_final_pair(
            (p0_ex / beta),
            c_re[:nodes].reshape((sqnodes, sqnodes)),
            r"Exact control $c(0)$",
            r"Numerical control $c(0)$",
            run_out_dir / "control_initial_comparison.pdf",
        )

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(time_points, rel_errs_u, label=r"$u$")
        ax.plot(time_points, rel_errs_p, label=r"$p$")
        ax.plot(time_points, rel_errs_c, label=r"$c$")
        ax.set_xlabel("t")
        ax.set_ylabel("relative error")
        ax.set_title("Relative error evolution")
        ax.legend()
        fig.savefig(run_out_dir / "relative_error_evolution.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("Saved outputs to {}".format(run_out_dir))
    print(
        "dx={}, dt={}, T={}, beta={}\n"
        "tol_newton={}, tol_minres={}\n"
        "CPU time: {:.3f}s\n"
        "Newton iterations: {}\n"
        "MINRES iterations per Newton step: {}\n"
        "Absolute L2(Q) errors, mixed rectangle rules: u={:.6e}, p={:.6e}, c={:.6e}\n"
        "Relative L2(Q) errors, mixed rectangle rules: u={:.6e}, p={:.6e}, c={:.6e}\n"
        "Absolute L2(Q) errors, trapezoidal: u={:.3e}, p={:.6e}, c={:.6e}\n"
        "Relative L2(Q) errors, trapezoidal: u={:.3e}, p={:.6e}, c={:.6e}".format(
            deltax,
            dt,
            T,
            beta,
            tol_newton,
            tol_minres,
            cpu_time,
            it,
            minres_iterations,
            E_u,
            E_p,
            E_c,
            RE_u_Q,
            RE_p_Q,
            RE_c_Q,
            E_u_trapezoidal,
            E_p_trapezoidal,
            E_c_trapezoidal,
            RE_u_trapezoidal,
            RE_p_trapezoidal,
            RE_c_trapezoidal,
        )
    )

    return params, summary


if __name__ == "__main__":
    script_dir = Path.cwd()
    out_dir = script_dir.parent / "outputs" / "vignette3_nonlinear"
    out_dir.mkdir(parents=True, exist_ok=True)

    a1 = 0.0
    a2 = 1.0
    T = 0.1
    deltax = 0.1
    beta = 0.1
    show_plots = False
    tol_newton = 1e-8
    tol_minres = 1e-9

    solve_nonlinear_test(
        deltax=deltax,
        beta=beta,
        T=T,
        a1=a1,
        a2=a2,
        out_dir=out_dir,
        show_plots=show_plots,
        tol_newton=tol_newton,
        tol_minres=tol_minres,
    )
