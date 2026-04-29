from pathlib import Path
import json
import sys
from timeit import default_timer as timer

import dolfin as df
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyamg
from scipy.sparse.linalg import minres, spsolve

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent
sys.path.insert(0, str(project_dir / "src"))

import scripts.vignettes.run_nonlinear as rn
from shared.assembly import assemble_sparse
from shared.fenics_utils import reorder_vector_to_dof
from shared.iterative_solvers import MinresCounter


def dense_from_operator(op):
    n = op.shape[0]
    eye = np.eye(n)
    cols = [op.matvec(eye[:, j]) for j in range(n)]
    return np.column_stack(cols)


def plot_spectrum(ax, eigvals, title):
    ax.scatter(eigvals.real, eigvals.imag, s=10, alpha=0.8)
    ax.axhline(0.0, color="0.6", linewidth=0.8)
    ax.axvline(0.0, color="0.6", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")


def main():
    a1 = 0.0
    a2 = 1.0
    T = 0.1
    deltax = 0.1
    beta = 0.1
    tol_newton = 1e-8
    tol_minres = 1e-9

    dt = 2 * deltax**2
    num_steps = round(T / dt)
    intervals_line = round((a2 - a1) / deltax)

    mesh = df.UnitSquareMesh(intervals_line, intervals_line)
    V = df.FunctionSpace(mesh, "CG", 1)
    nodes = V.dim()
    vertex_to_dof = df.vertex_to_dof_map(V)

    u = df.TrialFunction(V)
    p = df.TrialFunction(V)
    v1 = df.TestFunction(V)
    v2 = df.TestFunction(V)

    X = np.arange(a1, a2 + deltax, deltax)
    Y = np.arange(a1, a2 + deltax, deltax)
    X, Y = np.meshgrid(X, Y)

    M = assemble_sparse(u * v1 * df.dx)
    K = assemble_sparse(df.dot(df.grad(u), df.grad(v1)) * df.dx)
    M_sub = -M
    M_br = -dt * M
    M_prec = (dt / beta) * M
    A_state_base = (1 - dt) * M + dt * K
    A_reaction_base = (1 / dt - 1) * M + K
    E_block = (dt / np.sqrt(beta)) * M

    u0_vertex = rn.exact_state(0.0, X, Y).reshape(nodes)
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
    u_old_N = reorder_vector_to_dof(rn.exact_state(T, X, Y).reshape(nodes), 1, nodes, vertex_to_dof)
    p_old_0 = reorder_vector_to_dof(rn.exact_adjoint(0.0, X, Y, T, beta).reshape(nodes), 1, nodes, vertex_to_dof)
    M_usq0 = assemble_sparse((u0_fun**2) * u * v1 * df.dx)

    rel_err_u = rel_err_p = 10.0
    max_newton = 25
    it = 0

    final_A_op = None
    final_P_op = None

    start = timer()
    while (rel_err_u > tol_newton or rel_err_p > tol_newton) and it < max_newton:
        UR_BL_diag = []
        BR_diag = []
        rhs_vec = np.zeros(2 * (num_steps - 1) * nodes)

        for n in range(1, num_steps):
            start_idx = (n - 1) * nodes
            end_idx = n * nodes
            shift = (num_steps - 1) * nodes

            u_old = u_old_times[start_idx:end_idx]
            p_old = p_old_times[start_idx:end_idx]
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

            rhs_vec[start_idx:end_idx] = np.asarray(df.assemble(rhs_u))
            rhs_vec[shift + start_idx : shift + end_idx] = -np.asarray(df.assemble(rhs_p))

            M_up = assemble_sparse(u_old_fun * p_old_fun * u * v1 * df.dx)
            M_usq = assemble_sparse((u_old_fun**2) * u * v1 * df.dx)
            UR_BL_diag.append(A_state_base + dt * M_usq)
            BR_diag.append(M_br - 2 * dt * M_up)

        counter = MinresCounter()
        A_op = rn.system_matrix(M_prec, M_sub, UR_BL_diag, BR_diag, num_steps, nodes)
        schur_solvers = [
            pyamg.smoothed_aggregation_solver((E_block + block).tocsr()) for block in UR_BL_diag
        ]
        P_op = rn.preconditioner_matrix(M_prec, M_sub, schur_solvers, num_steps, nodes)
        sol, info = minres(A_op, rhs_vec, tol=tol_minres, M=P_op, callback=counter)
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
        rel_err_u = rn.relative_error(u_new_all, u_old_all)
        rel_err_p = rn.relative_error(p_new_all, p_old_all)

        u_old_times = u_new_times
        p_old_times = p_new_times
        u_old_N = u_new_N
        p_old_0 = p_new_0
        final_A_op = A_op
        final_P_op = P_op
        it += 1

    if final_A_op is None or final_P_op is None:
        raise RuntimeError("No operator was assembled.")

    A_dense = dense_from_operator(final_A_op)
    PA_dense = np.column_stack([final_P_op.matvec(A_dense[:, j]) for j in range(A_dense.shape[1])])

    eig_A = np.linalg.eigvals(A_dense)
    eig_PA = np.linalg.eigvals(PA_dense)
    elapsed = timer() - start

    out_dir = project_dir / "outputs" / "vignette3_nonlinear" / "spectrum_dx0p1"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    plot_spectrum(axes[0], eig_A, r"Eigenvalues of $A$")
    plot_spectrum(axes[1], eig_PA, r"Eigenvalues of $P^{-1}A$")
    fig.savefig(out_dir / "eigenvalues_A_and_preconditioned.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    np.save(out_dir / "eigvals_A.npy", eig_A)
    np.save(out_dir / "eigvals_PinvA.npy", eig_PA)

    summary = {
        "dx": deltax,
        "dt": dt,
        "T": T,
        "beta": beta,
        "nodes": nodes,
        "num_steps": num_steps,
        "matrix_size": int(A_dense.shape[0]),
        "newton_iterations": it,
        "final_rel_err_u": float(rel_err_u),
        "final_rel_err_p": float(rel_err_p),
        "elapsed_seconds": elapsed,
        "A_real_min": float(np.min(eig_A.real)),
        "A_real_max": float(np.max(eig_A.real)),
        "A_imag_max_abs": float(np.max(np.abs(eig_A.imag))),
        "PinvA_real_min": float(np.min(eig_PA.real)),
        "PinvA_real_max": float(np.max(eig_PA.real)),
        "PinvA_imag_max_abs": float(np.max(np.abs(eig_PA.imag))),
    }

    with open(out_dir / "spectrum_summary.json", "w") as f_out:
        json.dump(summary, f_out, indent=2)

    print(f"Saved spectrum plot to {out_dir / 'eigenvalues_A_and_preconditioned.png'}")
    print(f"Saved eigenvalues to {out_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
