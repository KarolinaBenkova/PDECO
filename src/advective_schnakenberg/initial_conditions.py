import numpy as np
from advective_schnakenberg.parameters import get_parameters
from shared.fenics_utils import reorder_vector_to_dof

def schnak_sys_IC(a1, a2, deltax, nodes, vertex_to_dof):
    """
    Computes the initial condition for the advective Schnakenberg system on a 2D square mesh grid.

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
    u_init_dof, v_init_dof : tuple (numpy.ndarray, numpy.ndarray)
        Tuple of flattened 2D arrays representing the initial condition of each
        variable over the mesh grid.
    """
    X = np.arange(a1, a2 + deltax, deltax)
    Y = np.arange(a1, a2 + deltax, deltax)
    X, Y = np.meshgrid(X,Y)
    
    _, _, c_a, c_b, _, _, _, _ = get_parameters()

    con = 0.1
    u_init = c_a + c_b + con * np.cos(2 * np.pi * (X + Y)) + \
    0.01 * (sum(np.cos(2 * np.pi * X * i) for i in range(1, 9)))

    v_init = c_b / pow(c_a + c_b, 2) + con * np.cos(2 * np.pi * (X + Y)) + \
    0.01 * (sum(np.cos(2 * np.pi * X * i) for i in range(1, 9)))                  
    
    u_init_dof = reorder_vector_to_dof(
        u_init.reshape(nodes), 1, nodes, vertex_to_dof)
    v_init_dof = reorder_vector_to_dof(
        v_init.reshape(nodes), 1, nodes, vertex_to_dof)
    return u_init_dof, v_init_dof