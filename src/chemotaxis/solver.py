import dolfin as df
import numpy as np
from scipy.sparse.linalg import spsolve

from chemotaxis.parameters import get_parameters
from fct.algorithm import fct_solve, row_lump
from shared.assembly import assemble_sparse, assemble_sparse_lil
from shared.fenics_utils import reorder_vector_to_dof, vec_to_function


def chtxs_sys_IC(a1, a2, deltax, nodes, vertex_to_dof):
    """
    Build the initial condition for the chemotaxis system on a square mesh.
    """
    sqnodes = int(round(np.sqrt(nodes)))
    if sqnodes * sqnodes != nodes:
        raise ValueError(
            "Expected a square nodal grid for the chemotaxis initial condition, "
            "but nodes={} is not a perfect square.".format(nodes)
        )
    np.random.seed(5)
    u_init = 1.5 + 0.1 * (0.5 - np.random.rand(sqnodes, sqnodes))
    u_init_dof = reorder_vector_to_dof(u_init.reshape(-1), 1, nodes, vertex_to_dof)
    v_init_dof = u_init_dof.copy()
    return u_init_dof, v_init_dof


def solve_chtxs_system(
    control,
    var1,
    var2,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    control_fun=None,
    step_callback=None,
    progress_callback=None,
    rescaling=1/10,
):
    """
    Solve the chemotaxis state system:
        u_t + div(-Dm grad(u) + chi*u*exp(-eta*u)*grad(v)) = 0,
        v_t + div(-Df grad(v)) + delta*v = c*u/r.
    """
    delta, Dm, Df, chi, _, eta = get_parameters()

    u = df.TrialFunction(V)
    v = df.TestFunction(V)
    M = assemble_sparse_lil(u * v * df.dx)
    M_lumped = row_lump(M, nodes)
    K = assemble_sparse(df.dot(df.grad(u), df.grad(v)) * df.dx)
    Mat_var2 = M + dt * (Df * K + delta * M)

    state_u = var1.copy()
    state_v = var2.copy()
    state_u[nodes:] = 0.0
    state_v[nodes:] = 0.0

    print("Solving the system of chemotaxis state equations...")
    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes
        if progress_callback is not None:
            progress_callback(i, "state step start")
        print("t = ", round(i * dt, 4), flush=True)

        u_n = state_u[start - nodes : start]
        v_n = state_v[start - nodes : start]
        u_n_fun = vec_to_function(u_n, V)
        v_n_fun = vec_to_function(v_n, V)
        control_t_fun = control_fun if control_fun is not None else vec_to_function(control[start:end], V)

        var2_rhs = np.asarray(
            df.assemble(v_n_fun * v * df.dx + dt * control_t_fun * u_n_fun / rescaling * v * df.dx)
        )
        if progress_callback is not None:
            progress_callback(i, "state v solve")
        v_np1 = spsolve(Mat_var2, var2_rhs)
        state_v[start:end] = v_np1

        if progress_callback is not None:
            progress_callback(i, "state u FCT assembly")
        v_np1_fun = vec_to_function(v_np1, V)
        A_cross = assemble_sparse(
            df.exp(-eta * u_n_fun) * df.dot(df.grad(v_np1_fun), df.grad(v)) * u * df.dx
        )
        rhs_u = np.zeros(nodes)
        if progress_callback is not None:
            progress_callback(i, "state u FCT solve")
        # state_u[start:end] = fct_solve(
        #     Dm * K,
        #     -chi * A_cross,
        #     rhs_u,
        #     u_n,
        #     dt,
        #     nodes,
        #     M,
        #     M_lumped,
        #     dof_neighbors,
        # )
        A_u = M + dt * (Dm * K - chi * A_cross)
        state_u[start:end] = spsolve(A_u, M @ u_n + dt * rhs_u)

        if progress_callback is not None:
            progress_callback(i, "state step complete")

        if step_callback is not None:
            step_callback(i, i * dt, state_u[start:end], state_v[start:end])

    return state_u, state_v


def solve_adjoint_chtxs_system(
    uk,
    vk,
    uhat,
    vhat,
    pk,
    qk,
    control,
    T,
    V,
    nodes,
    num_steps,
    dt,
    dof_neighbors,
    optim,
    mesh=None,
    deltax=None,
    vertex_to_dof=None,
    rescaling=1/10,
):
    """
    Solve the chemotaxis adjoint system backward in time.
    """
    del T, mesh, deltax, vertex_to_dof

    valid_options = ["alltime", "finaltime"]
    if optim not in valid_options:
        raise ValueError(f"Invalid value for 'optim': '{optim}'. Must be one of {valid_options}.")

    delta, Dm, Df, chi, _, eta = get_parameters()

    p = df.TrialFunction(V)
    w = df.TestFunction(V)
    M = assemble_sparse_lil(p * w * df.dx)
    M_lumped = row_lump(M, nodes)
    K = assemble_sparse(df.dot(df.grad(p), df.grad(w)) * df.dx)

    adj_p = pk.copy()
    adj_q = qk.copy()
    if optim == "finaltime":
        adj_p[num_steps * nodes :] = uhat - uk[num_steps * nodes :]
        adj_q[num_steps * nodes :] = vhat - vk[num_steps * nodes :]
    else:
        adj_p[num_steps * nodes :] = 0.0
        adj_q[num_steps * nodes :] = 0.0

    print("\nSolving adjoint equation...")
    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes
        print("t = ", round(i * dt, 4), flush=True)

        q_np1 = adj_q[end : end + nodes]
        p_np1 = adj_p[end : end + nodes]

        u_n_fun = vec_to_function(uk[start:end], V)
        v_n_fun = vec_to_function(vk[start:end], V)
        q_np1_fun = vec_to_function(q_np1, V)
        control_fun = vec_to_function(control[start:end], V)

        A_cross = assemble_sparse(
            (1 - eta * u_n_fun) * df.exp(-eta * u_n_fun) * df.dot(df.grad(p), df.grad(v_n_fun)) * w * df.dx
        )
        rhs_p = np.asarray(df.assemble(control_fun * q_np1_fun / rescaling * w * df.dx))
        if optim == "alltime":
            rhs_p += M @ (uhat[start:end] - uk[start:end])

        adj_p[start:end] = fct_solve(
            Dm * K,
            -chi * A_cross,
            rhs_p,
            p_np1,
            dt,
            nodes,
            M,
            M_lumped,
            dof_neighbors,
        )

        p_n_fun = vec_to_function(adj_p[start:end], V)
        rhs_q = np.asarray(
            df.assemble(
                chi * u_n_fun * df.exp(-eta * u_n_fun) * df.dot(df.grad(p_n_fun), df.grad(w)) * df.dx
            )
        )
        if optim == "alltime":
            rhs_q += M @ (vhat[start:end] - vk[start:end])

        Mat_q = M + dt * (Df * K + delta * M)
        adj_q[start:end] = spsolve(Mat_q, M @ q_np1 + dt * rhs_q)

    return adj_p, adj_q
