import dolfin as df
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse import triu, tril
from shared.iterative_solvers import chebyshev_semi_iter

def sparse_nonzero(H):
    """
    Extracts nonzero elements and their indices from a sparse matrix.

    Parameters
    ----------
    H : scipy.sparse.spmatrix 
        Input sparse matrix.

    Returns
    -------
    out : numpy.ndarray
        Array with rows [row_index, col_index, value, is_positive] 
        where is_positive is True for positive values.
    """
    Hx = H.tocoo()
    out = np.transpose(np.array([Hx.row, Hx.col, Hx.data, Hx.data > 0]))
    return out

def artificial_diffusion_mat(mat):
    """
    Constructs an artificial diffusion matrix to stabilize numerical schemes.
    
    Parameters
    ----------
    mat : scipy.sparse.lil_matrix 
        Input flux matrix.
    
    Returns
    -------
    D : scipy.sparse.lil_matrix
        Artificial diffusion matrix that cancels the negative off-diagonal coefficients of mat.
    """
    # Flip the sign of upper and lower part of mat, ignoring the diagonal
    neg_upper = triu(mat, k=1, format="lil")  
    neg_lower = tril(mat, k=-1, format="lil")
    neg_upper[:,:] = -neg_upper[:,:]
    neg_lower[:,:] = -neg_lower[:,:]

    # Only keep the entries that were originally negative
    D_upper = lil_matrix(mat.shape)
    D_lower = lil_matrix(mat.shape)

    D_upper[:,:] = neg_upper.maximum(0)[:,:]
    D_lower[:,:] = neg_lower.maximum(0)[:,:]

    # Form D by adding lower and upper parts together
    D = lil_matrix(mat.shape)
    D[:, :] = D_upper[:, :] + D_lower[:, :]

    # Ensure D is symmetric
    D[:,:] = D.maximum(D.transpose())[:,:]

    # Set the diagonal entries to negative row sums
    D.setdiag(-D.sum(axis=1)) 
    return D

def generate_boundary_nodes(nodes, vertex_to_dof):
    """
    Identifies boundary nodes in a square domain.
    
    Parameters
    ----------
    nodes : int 
        Total number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.
    
    Returns
    -------
    (boundary_nodes, boundary_nodes_dof) : tuple (list, list)
        boundary_nodes: Indices of boundary nodes in vertex ordering.
        boundary_nodes_dof: Indices of boundary nodes in DoF ordering.
   """
   
    sqnodes = round(np.sqrt(nodes))
    boundary_nodes = [
        n for n in range(nodes)
        if n % sqnodes in [0, sqnodes - 1] or n < sqnodes or n >= nodes - sqnodes
    ]
    boundary_nodes_dof = [int(vertex_to_dof[n]) for n in boundary_nodes]
        
    return boundary_nodes, boundary_nodes_dof

def find_node_neighbours(mesh, nodes, vertex_to_dof):
    """
    Finds neighbors for each node in the mesh.

    Parameters
    ----------
    mesh : dolfin.Mesh
        Computational mesh.
    nodes : int 
        Total number of nodes in the mesh.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.

    Returns
    -------
    dof_neighbors : list 
        List where entry "i" contains DoF indices of neighbors of node "i".
    """
    # Initialize an empty list to store neighbors for each node
    node_neighbors = [[] for _ in range(mesh.num_vertices())]
    for vx in df.vertices(mesh): # Loop over mesh vertices
        idx = vx.index()
        neighborhood = [df.Edge(mesh, i).entities(0) for i in vx.entities(1)]
        neighborhood = [node_index for sublist in neighborhood for node_index in sublist]

        # Remove own index from neighborhood as its included several times
        neighborhood = [node_index for node_index in neighborhood if node_index != idx]
        neighborhood.append(idx) # Add own index again
        # Add the neighborhood to the list for the current node
        node_neighbors[idx] = neighborhood

    # Convert node_neighbors to dof_neighbors
    dof_neighbors = [[] for _ in range(nodes)]
    for i in range(nodes):
        j = vertex_to_dof[i]
        dof_neighbors[j] = [vertex_to_dof[node] for node in node_neighbors[i]]
    return dof_neighbors

def row_lump(mat, nodes):
    """
    Applies row lumping to a matrix by summing its rows.
 
    Parameters
    ----------
    mat : scipy.sparse.lil_matrix 
        Input matrix.
    nodes : int 
        Number of nodes in the mesh.
 
    Returns
    -------
    lumped_matrix : scipy.sparse.lil_matrix
        Row-lumped diagonal matrix.
    """
    
    lumped_matrix = lil_matrix((nodes, nodes))
    lumped_matrix.setdiag(mat.sum(axis=1).A1)  
    return lumped_matrix



def fct_solve(A, rhs, u_n, dt, nodes, M, M_lumped, dof_neighbors, non_flux_mat=None,
                vertex_to_dof=None):
    """
    Applies the Flux Corrected Transport (FCT) algorithm with linearized fluxes
    to the equation
        [ M + dt*(A + non_flux_mat)] u^{n+1} = M u^n + dt*rhs.
    Uses antidiffusive fluxes and a correction factor matrix calculated with 
    Zalesak algorithm. The artificial diffusion matrix D cancelS the negative
    off-diagonal elements of the flux matrix "-A" in the "high-order" equation:
        M du/dt = -A u - non_flux_mat u + rhs.
    The "low-order" equation is:
        M_lumped du/dt = (D-A) u + rhs,
    from which we obtain the transported and diffused (low-order) solution.
    The flux is the residual between the low- and high-order equations:
        f = (M_lumped - M) du/dt - D u
    where the first term simplifies to 
        sum_{i\neq j} M_{ij} ( (du/dt)_j - (du/dt)_i)
    and the second term simplifies to
        sum_{i\neq j} D_{ij} (u_j - u_i)
    The derivative is approximated using the Chebyshev semi-iterative method 
    applied to the equation:
        M du/dt = -A u^{low} + rhs, where u^{low} is the low-order solution.
    The final solution is obtained by correcting the low-order solution explicitly:
        U^{n+1}_i = u^{low}_i + dt * Fbar_i
    where Fbar_i = sum_{j\neq i} α_{ij} f_{ij}.
    
    Parameters
    ----------
    A : scipy.sparse.spmatrix 
        The flux matrix (e.g., advection or diffusion).
    rhs : numpy.ndarray 
        The right-hand side (source) vector (not multiplied by dt).
    u_n : numpy.ndarray
        The solution vector at the current time step.
    dt : float
        The time step size.
    nodes : int
        Number of nodes in the mesh.
    M : scipy.sparse.lil_matrix 
        The mass matrix.
    M_lumped : scipy.sparse.spmatrix 
        The lumped mass matrix.
    dof_neighbors : list
        List where entry "i" contains DoF indices of neighbors of node "i".
    non_flux_mat : scipy.sparse.spmatrix [optional]
        Matrix terms that do not involve flux, from the RHS. Defaults to None.
    vertex_to_dof : numpy.ndarray [optional]
        Mapping from vertex indices to DoF indices.

    Returns
    -------
    u_np1 : numpy.ndarray
        The flux-corrected solution vector at the next time step.
    """
    D = artificial_diffusion_mat(-A)
    M_diag = M.diagonal()
    M_lumped_diag = M_lumped.diagonal()
    Mat_u_Low = csr_matrix(D.shape)
    
    ## 1. Calculate low-order solution u^{n+1} using previous time step solution
    Mat_u_Low = M_lumped + dt * (A - D)

    if non_flux_mat is not None:
        Mat_u_Low += dt * non_flux_mat

    rhs_u_Low = M_lumped @ u_n + dt * rhs
    
    u_Low = spsolve(Mat_u_Low, rhs_u_Low)
    
    # ---------------- Check the 3 M-matrix properties ----------------------
    ## 1. all diag. coefs are positive (prints True if correct)
    # diag_Mat_u_Low = Mat_u_Low.diagonal()
    # print("1:",np.all(diag_Mat_u_Low > 0))

    ## 2. no positive off-diagonal entries (prints True if correct)
    # diag_Mat_u_Low = spdiags(diag_Mat_u_Low, diags=0, m=nodes, n=nodes)
    # Mat_u_Low_nondiag = Mat_u_Low - diag_Mat_u_Low # get a matrix without a diagonal
    # Mat_u_Low_flat = Mat_u_Low_nondiag.todense().reshape(nodes**2)
    # print("2:", np.all(Mat_u_Low_flat <= 0))
        
    ## 3. diagonally dominant (prints True if correct, False if not along with bounds on dt)
    Mat_u_Low_rowsums = np.sum(Mat_u_Low.todense(), axis=1)
    # print("3:", np.all(Mat_u_Low_rowsums > 0))
    if np.all(Mat_u_Low_rowsums > 0) == False:
        print("3:", np.all(Mat_u_Low_rowsums > 0))
        lower_bounds_dt = []
        upper_bounds_dt = []
        row_sums_A = [ A[i, :].sum() for i in range(A.shape[0]) ]
        for i in range(len(row_sums_A)):
            if row_sums_A[i] < 0:
                upper_bounds_dt.append(-M_lumped_diag[i] / row_sums_A[i])
            elif row_sums_A[i] > 0:
                lower_bounds_dt.append(-M_lumped_diag[i] / row_sums_A[i])
        print("Upper bound on dt:", min(upper_bounds_dt))
        print("Lower bound on dt:", max(max(lower_bounds_dt), 0))
    # -----------------------------------------------------------------------

    ## 2. Calculate raw antidiffusive flux
    # approximate the derivative du/dt using Chebyshev semi-iterative method
    rhs_du_dt = np.squeeze(np.asarray(-A @ u_Low + rhs)) # flatten to vector array
    du_dt = chebyshev_semi_iter(rhs_du_dt, M, M_diag, 20, 0.5, 2)
        
    # corrected flux calculation(only use neighbouring nodes):
    F = lil_matrix((nodes, nodes))  # Use lil_matrix for efficient modifications
    for i in range(nodes):
        for j in dof_neighbors[i]: # flux from node j to node i, j is a neighbour of i
            F[i,j] = M[i, j] * (du_dt[i] - du_dt[j]) + D[i, j] * (u_Low[i] - u_Low[j])
    F.setdiag(0)
    
    ## 3. Calculate correction factor matrix Alpha 
    # ---------------------  Zalesak algorithm ------------------------------
    # (1) compute sum of pos/neg fluxes into node i (P)
    p_pos = np.ravel(F.maximum(0).sum(axis = 1))
    p_neg = np.ravel(F.minimum(0).sum(axis = 1))

    # (2) compute distance to local extremum of u_Low(Q) 
    u_Low_max = np.zeros(nodes)
    u_Low_min = np.zeros(nodes)
    for i in range(nodes):
        # Find the maximum value among the vector elements corresponding to 
        # the node and its neighbors
        max_value = max(u_Low[dof_index] for dof_index in dof_neighbors[i])
        min_value = min(u_Low[dof_index] for dof_index in dof_neighbors[i])
    
        u_Low_max[i] = max_value
        u_Low_min[i] = min_value
        
    q_pos = u_Low_max - u_Low
    q_neg = u_Low_min - u_Low
    
    # (3) compute nodal correction factors (R)
    r_pos = np.ones(nodes)
    r_neg = np.ones(nodes)
    r_pos[p_pos != 0] = np.minimum(1, M_lumped_diag[p_pos != 0]*q_pos[ p_pos!= 0]
                                  / (dt * p_pos[p_pos != 0]))
    r_neg[p_neg != 0] = np.minimum(1, M_lumped_diag[p_neg != 0]*q_neg[ p_neg!= 0]
                                  / (dt * p_neg[p_neg != 0]))
    
    
    # ## IDEA: reset r to 1 on boundary nodes (normally used with non-zero-flux BCs)
    # _, boundary_nodes_dof = generate_boundary_nodes(nodes, vertex_to_dof)
    # r_pos[boundary_nodes_dof] = 1
    # r_neg[boundary_nodes_dof] = 1

    # (4) limit the raw antidiffusive fluxes (calculate correction factors)    
    F_nz = sparse_nonzero(F)
    Fbar = np.zeros(nodes)
    for i in range(F_nz.shape[0]):
        flux_pos = min(r_pos[int(F_nz[i, 0])], r_neg[int(F_nz[i, 1])])*F_nz[i, 2]
        flux_neg = min(r_neg[int(F_nz[i, 0])], r_pos[int(F_nz[i, 1])]) * F_nz[i, 2]

        Fbar[int(F_nz[i, 0])] += F_nz[i, 3]*flux_pos + (1-F_nz[i,3])*flux_neg
    # -----------------------------------------------------------------------
    
    ## 4. Correct u_Low^{n+1} explicitly:
    u_np1 = u_Low + dt*Fbar/M_lumped_diag
    
    return u_np1 