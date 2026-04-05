import numpy as np
import dolfin as df
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_matrix

from shared.assembly import assemble_sparse


def build_poisson_dirichlet_operators(V, bc_zero):
    """
    Assemble sparse mass and stiffness matrices for the Dirichlet Poisson problem.
    """
    trial = df.TrialFunction(V)
    test = df.TestFunction(V)

    M = assemble_sparse(trial * test * df.dx).tocsr()

    K_dolfin = df.assemble(df.dot(df.grad(trial), df.grad(test)) * df.dx)
    bc_zero.apply(K_dolfin)
    K_mat = df.as_backend_type(K_dolfin).mat()
    K = csr_matrix(K_mat.getValuesCSR()[::-1], shape=K_mat.size).tocsr()

    return M, K


def solve_poisson_state(K, M, control, forcing, boundary_nodes_dof=None):
    """
    Solve -Delta y = control + forcing with homogeneous Dirichlet boundary data.
    """
    rhs = M @ (control + forcing)
    if boundary_nodes_dof is not None:
        rhs = np.asarray(rhs).copy()
        rhs[boundary_nodes_dof] = 0.0
    return spsolve(K, rhs)


def solve_poisson_state_dirichlet(
    K,
    M,
    control,
    forcing,
    boundary_nodes_dof=None,
    boundary_value=0.0,
):
    """
    Solve -Delta y = control + forcing with constant Dirichlet boundary data.
    """
    rhs = M @ (control + forcing)
    if boundary_nodes_dof is not None:
        rhs = np.asarray(rhs).copy()
        rhs[boundary_nodes_dof] = boundary_value
    return spsolve(K, rhs)


def solve_poisson_adjoint(K, M, state, target, boundary_nodes_dof=None):
    """
    Solve -Delta p = target - state with homogeneous Dirichlet boundary data.
    """
    rhs = M @ (target - state)
    if boundary_nodes_dof is not None:
        rhs = np.asarray(rhs).copy()
        rhs[boundary_nodes_dof] = 0.0
    return spsolve(K, rhs)


def solve_poisson_increment(K, M, direction, boundary_nodes_dof=None):
    """
    Solve -Delta w = direction with homogeneous Dirichlet boundary data.
    """
    rhs = M @ direction
    if boundary_nodes_dof is not None:
        rhs = np.asarray(rhs).copy()
        rhs[boundary_nodes_dof] = 0.0
    return spsolve(K, rhs)
