import dolfin as df
import numpy as np

def reorder_vector_to_dof(vec, num_steps, nodes, vertex_to_dof):
    """
    Reorders a time-dependent vector to match the DoF ordering in FEniCS for each time step.

    Parameters
    ----------
    vec : numpy.ndarray
        Input vector of size (num_steps * nodes).
    num_steps : int 
        Number of time steps.
    nodes : int
        Number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.

    Returns
    -------
    vec_dof : numpy.ndarray
        Reordered vector with values corresponding to DoF ordering for all time steps.
    """
    vec_dof = np.zeros(vec.shape)
    for n in range(num_steps):
        temp = vec[n*nodes:(n+1)*nodes]
        for i in range(nodes):
            j = int(vertex_to_dof[i])
            vec_dof[n*nodes + j] = temp[i] 
    return vec_dof

def reorder_vector_from_dof(vec_dof, num_steps, nodes, vertex_to_dof):
    """
    Reorders a time-dependent vector from the DoF ordering back to the node ordering.

    Parameters
    ----------
    vec_dof : numpy.ndarray 
        Input vector of size (num_steps * nodes) in DoF order.
    num_steps : int
        Number of time steps.
    nodes : int 
        Number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray 
        Mapping from vertex indices to DoF indices.

    Returns
    -------
    vec : numpy.ndarray
        Reordered vector with values corresponding to the node ordering for all time steps.
    """
    vec = np.zeros(vec_dof.shape)
    for n in range(num_steps):
        temp = vec_dof[n*nodes:(n+1)*nodes]
        for i in range(nodes):
            j = int(vertex_to_dof[i])
            vec[n*nodes + i] = temp[j] 
    return vec

def vec_to_function(vec, V):
    """
    Converts a numpy vector to a FEniCS Function.

    Parameters
    ----------
    vec : numpy.ndarray
        Input vector containing the DoF values.
    V : dolfin.FunctionSpace
        Function space to define the output Function.

    Returns
    -------
    out : dolfin.Function
        FEniCS Function with values set from the input vector.
    """
    out = df.Function(V)
    out.vector().set_local(vec)
    return out