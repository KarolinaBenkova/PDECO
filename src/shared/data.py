import os
import numpy as np

from shared.fenics_utils import reorder_vector_from_dof


def import_data_final(file_path, nodes, vertex_to_dof, num_steps=0,
                      time_dep=False):
    """
    Parameters
    ----------
    file_path : str
        Path to data file.
    nodes : int 
        Number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.
    num_steps : int [optional, default=0]
        Number of time steps.
    time_dep : bool, default False
        If True, the function assumes the data should be extracted for 
        target states in all-time optimization (num_steps must be specified).
        If False, use default value for num_steps for use with final-time
        optimization problems.
        
    Returns
    -------
    data_re, data : touple (numpy.ndarray, numpy.ndarray)
        data_re: data in vertex ordering given as 2D array (for plotting).
        data: data in DoF ordering as 1D array (for computations).
    """        
    sqnodes = int(round(np.sqrt(nodes)))
    data = np.genfromtxt(file_path, delimiter=",")
    data = np.atleast_1d(data).reshape(-1)

    if data.size == 0 or np.all(np.isnan(data)):
        raise ValueError(
            "No usable numeric data found in '{}'. Expected at least {} entries."
            .format(file_path, nodes if not time_dep else (num_steps + 1) * nodes)
        )

    if time_dep: # for use with all-time optimization
        # Subset the data
        expected_size = (num_steps + 1) * nodes
        if data.size < expected_size:
            raise ValueError(
                "Target trajectory '{}' has {} entries, but {} are required "
                "for num_steps={} and nodes={}.".format(
                    file_path, data.size, expected_size, num_steps, nodes
                )
            )
        data = data[:(num_steps + 1) * nodes]
        data_re = reorder_vector_from_dof(data, num_steps + 1, nodes, vertex_to_dof)

    if not time_dep: # only loads one frame for final-time target state
        expected_size = (num_steps + 1) * nodes
        if data.size < expected_size:
            raise ValueError(
                "Target snapshot '{}' has {} entries, but at least {} are required "
                "for num_steps={} and nodes={}.".format(
                    file_path, data.size, expected_size, num_steps, nodes
                )
            )
        data = data[num_steps * nodes : (num_steps + 1) * nodes]
        data_re = reorder_vector_from_dof(data, 1, nodes, vertex_to_dof)
        data_re = data_re.reshape((sqnodes,sqnodes))
        
    return data_re, data

def extract_data(file_path, file_name, T, dt, nodes, vertex_to_dof):
    """
    Extracts the solution vector at a specific time step from a CSV file and 
    saves it as a new CSV file.
    
    The input CSV file contains the solution vector over the time interval [0, T], 
    with dimensions ((Nt + 1) * Nx), where Nt is the number of time steps and Nx 
    is the number of spatial nodes. The function extracts the solution at time T 
    and saves it separately.
    
    Parameters
    ----------
    file_path : str
        Directory containing the input CSV file.
    file_name : str
        Name of the input CSV file (without extension).
    T : float
        Time at which the solution is extracted.
    dt : float 
        Time step size.
    nodes : int
        Number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.

    Returns
    -------
    None : 
        Saves the extracted data as a new CSV file.
    """
    
    idx = round(T / dt)
    start_col = idx * nodes
    end_col = (idx + 1) * nodes
    
    input_file = os.path.join(file_path, "{}.csv".format(file_name))
    output_file = os.path.join(file_path, "{}_T{}.csv".format(file_name, T))
    
    data = np.genfromtxt(input_file, delimiter=",")
    data = data[start_col:end_col]

    np.savetxt(output_file, data.flatten(), delimiter=",")
    print("Extracted data at T={} into {}.".format(T, output_file))
    return None
