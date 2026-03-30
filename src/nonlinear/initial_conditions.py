import numpy as np
from shared.fenics_utils import reorder_vector_to_dof

def get_initial_conditon(a1, a2, deltax, nodes, vertex_to_dof):
    """
    Computes the initial condition for a nonlinear equation on a 2D square mesh grid.

    Parameters
    ----------
    a1 : float 
        Left endpoint of the spatial domain [a1,a2]x[a1,a2].
    a2 : float 
        Right endpoint of the spatial domain [a1,a2]x[a1,a2].
    deltax : float 
        Grid spacing in both X and Y directions.
    nodes : int
        Number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray 
        Mapping from vertex indices to DoF indices.

    Returns
    -------
    init_condition_dof : numpy.ndarray
        Flattened 2D array representing the initial condition over the mesh grid.
    """
    X = np.arange(a1, a2 + deltax, deltax)
    Y = np.arange(a1, a2 + deltax, deltax)
    X, Y = np.meshgrid(X,Y)
    
    kk = 4
    init_condition = 5*Y*(Y-1)*X*(X-1)*np.sin(kk*X*np.pi)
    init_condition_dof = reorder_vector_to_dof(
        init_condition.reshape(nodes), 1, nodes, vertex_to_dof)
    return init_condition_dof