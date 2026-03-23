import os
import dolfin as df
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from shared.assembly import assemble_sparse_lil, assemble_sparse
from fct.algorithm import row_lump, fct_alg_ref
from shared.fenics_utils import vec_to_function
from chemotaxis.parameters import get_parameters
from fenics_utils import reorder_vector_to_dof, reorder_vector_from_dof

def chtxs_sys_IC(a1, a2, deltax, nodes, vertex_to_dof):
    """
    Computes the initial condition for the chemotaxis system on a 2D square mesh grid.
    We get u(0)=v(0)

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
        Flattened 2D array representing the initial condition over the mesh grid.
    """
    X = np.arange(a1, a2 + deltax, deltax)
    Y = np.arange(a1, a2 + deltax, deltax)
    X, Y = np.meshgrid(X,Y)
    
    delta, Dm, Df, chi, gamma, eta = get_parameters()
    sqnodes = round(np.sqrt(nodes))
    np.random.seed(5)
    u_init = 1.5 + 0.1*(0.5 - np.random.rand(sqnodes,sqnodes))
    
    u_init_dof = reorder_vector_to_dof(
        u_init.reshape(nodes), 1, nodes, vertex_to_dof)
    v_init_dof = u_init_dof
    return u_init_dof, v_init_dof

def solve_chtxs_system(control, var1, var2, V, nodes, num_steps, dt, dof_neighbors,
                       control_fun=None, show_plots=False, vertex_to_dof=None,
                       generation_mode=False, output_dir=None, rescaling=1/10):
    """
    Solver for the chemotaxis system
    du/dt + ∇⋅(-Dm*∇u + χ*u*exp(-ηu)*∇v) = 0    in Ω × [0,T]
    dv/dt + ∇⋅(-Df*∇v) + δ*v = c*(u/r)          in Ω × [0,T]
    (-Dm*∇u + χ*u*exp(-ηu)*∇v)⋅n = 0            on ∂Ω × [0,T]
                            ∇v⋅n = 0            on ∂Ω × [0,T]
                            u(0) = u0(x)        in Ω
                            v(0) = v0(x)        in Ω

    Parameters
    ----------
    control : numpy.ndarray 
        Control variable.
    var1 : numpy.ndarray 
        The state variable u.
    var2 : numpy.ndarray 
        The second state variable, v, influenced by the control variable.
    V : FunctionSpace 
        Finite element function space.
    nodes : int
        Number of nodes in the mesh.
    num_steps : int
        Number of time steps.
    dt : float 
        Time step size.
    dof_neighbors : list
        List where entry "i" contains DoF indices of neighbors of node "i".
    control_fun : dolfin.Expression [optional]
         Control as a given expression, used to generate target data.
    show_plots : bool, default False
        Choose whether to plot the solution.
    vertex_to_dof : numpy.ndarray [optional]
        Mapping from vertex indices to DoF indices.
    generation_mode : bool, default False
        Used to generate target states when memory constrains the possible size 
        of the output vectors. If True, chooses short vectors of length "nodes" 
        for storage.
    output_dir : str [optional]
        Directory to save the output files when in generation mode.
    rescaling : float, default 1
        Parameter to rescale the control parameter.
    
    Returns
    -------
    var1, var2: tuple (numpy.ndarray,numpy.ndarray)
        Solutions for the state variables var1 and var2.
    """
    delta, Dm, Df, chi, c_gamma, eta = get_parameters()
    
    u = df.TrialFunction(V)
    v = df.TestFunction(V)
    sqnodes = round(np.sqrt(nodes))
    M = assemble_sparse_lil(u*v*df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse(df.dot(df.grad(u), df.grad(v)) * df.dx)
    Mat_var2 = M + dt * (Df * Ad + delta * M)

    # Reset variables but keep initial conditions
    if not generation_mode:
        var1[nodes :] = np.zeros(num_steps * nodes)
        var2[nodes :] = np.zeros(num_steps * nodes)
    else:
        if len(var1) != nodes or len(var2) != nodes or len(control) != nodes:
            raise ValueError(f"Generation mode, the input vectors should be of length {nodes}")
        var1_n = var1
        var2_n = var2
    t = 0
    print("Solving the system of chemotaxis state equations...")
    for i in range(1, num_steps + 1):  # Solve for var2(t_{n+1}), var1(t_{n+1})
        t += dt
        if i % 10 == 0:
            print("t = ", round(t, 4))

        if not generation_mode:
            start = i * nodes
            end = (i + 1) * nodes
                    
            var1_n = var1[start - nodes : start]
            var2_n = var2[start - nodes : start]
            if control_fun is None:
                control_fun = vec_to_function(control[start : end], V)
            
        var1_n_fun = vec_to_function(var1_n, V)
        var2_n_fun = vec_to_function(var2_n, V)
        
        # Solve R-D equation for the variable "v" with a direct solver
        var2_rhs = np.asarray(df.assemble(
            var2_n_fun * v * df.dx  + dt * control_fun * var1_n_fun / rescaling * v * df.dx))
        
        var2_np1 = spsolve(Mat_var2, var2_rhs)
        
        if not generation_mode:
            var2[start : end] = var2_np1
            
        var2_np1_fun = vec_to_function(var2_np1, V)
        
        # Solve convection equation for the variable "u" with FCT
        Aa = assemble_sparse(
            df.exp(-eta*var1_n_fun)*df.dot(df.grad(var2_np1_fun), df.grad(v)) * u * df.dx)
        A_var1 = Dm * Ad - chi*Aa
        var1_rhs = np.zeros(nodes)
    
        var1_np1 = fct_alg_ref(
            A_var1, var1_rhs, var1_n, dt, nodes, M, M_lumped, dof_neighbors)
        
        if not generation_mode:
            var1[start : end] = var1_np1
        else:
            var1_n = var1_np1
            var2_n = var2_np1
            if output_dir is not None and i % 100 == 0:
                output_filename_m = output_dir / f"chtxs_m_t{round(t,2)}.csv"
                output_filename_f = output_dir / f"chtxs_f_t{round(t,2)}.csv"
                var1_np1.tofile(output_filename_m, sep=",")
                var2_np1.tofile(output_filename_f, sep=",")

        if show_plots is True and i % 100 == 0:
            var1_re = reorder_vector_from_dof(var1_np1, 1, nodes, vertex_to_dof)
            var2_re = reorder_vector_from_dof(var2_np1, 1, nodes, vertex_to_dof)
            
            fig2 = plt.figure(figsize=(10, 5), dpi=100)
            
            ax2 = plt.subplot(1,2,1)
            im1 = plt.imshow(var1_re.reshape((sqnodes,sqnodes)), cmap ="gray")
            fig2.colorbar(im1)
            plt.title(f"Computed state $m$ at t={round(t,5)}")
            
            ax2 = plt.subplot(1,2,2)
            im2 = plt.imshow(var2_re.reshape((sqnodes,sqnodes)), cmap="gray")
            fig2.colorbar(im2)
            plt.title(f"Computed state $f$ at t={round(t,5)}")
            plt.show()
    return var1, var2

def solve_adjoint_chtxs_system(uk, vk, uhat, vhat, pk, qk, control, T, V, 
                               nodes, num_steps, dt, dof_neighbors, optim,
                               show_plots=None, vertex_to_dof=None, out_folder=None,
                               mesh=None, deltax=None, rescaling=1/10):
    """
    Solves the adjoint system equations:
    -dp/dt + ∇⋅(-Dm*∇p) - χ*(1-η*u)*exp(-ηu)*∇p⋅∇v = c*q + (1-σ)(û-u)   in Ω x [0,T]
    -dq/dt + ∇⋅(-Df*∇q + χ*u*exp(-ηu)*∇p) + δ*q = (1-σ)(v̂-v)            in Ω x [0,T]
                                           ∇p⋅n = ∇q⋅n = 0              on ∂Ω x [0,T]
                                           p(T) = σ(û_T - u(T))         in Ω
                                           q(T) = σ(v̂_T - v(T))      in Ω
    (indicator σ=0 for all-time optimization and σ=1 for final-time optimization)
    corresponding to the chemotaxis system:
    du/dt + ∇⋅(-Dm*∇u + χ*u*exp(-ηu)*∇v) = 0    in Ω × [0,T]
    dv/dt + ∇⋅(-Df*∇v) + δ*v = c*u              in Ω × [0,T]
    (-Dm*∇u + χ*u*exp(-ηu)*∇v)⋅n = 0            on ∂Ω × [0,T]
                            ∇v⋅n = 0            on ∂Ω × [0,T]
                            u(0) = u0(x)        in Ω
                            v(0) = v0(x)        in Ω
                                       
    Parameters
    ----------
    uk : numpy.ndarray 
        The state variable influenced by the control variable.
    vk : numpy.ndarray 
        The second state variable.
    uhat : numpy.ndarray 
        The desired target state for u.
    vhat : numpy.ndarray 
        The desired target state for v.
    pk : numpy.ndarray 
        The adjoint variable, initialized at final time T.
    qk : numpy.ndarray 
        Second adjoint variable, initialized at final time T.
    control : numpy.ndarray 
        Control variable.
    T : float 
        Final time of the simulation.
    V : FunctionSpace 
        Finite element function space.
    nodes : int 
        Number of nodes in the mesh.
    num_steps : int
        Number of time steps.
    dt : float
        Time step size.
    dof_neighbors : list 
        List where entry "i" contains DoF indices of neighbors of node "i".
    optim : str {"alltime","finaltime"}
        Optimization type.
    show_plots : bool, default False
        Choose whether to plot the solution.
    vertex_to_dof : numpy.ndarray [optional]
        Mapping from vertex indices to DoF indices.
    out_folder : str [optional]
        Directory to save the output files.
    mesh : dolfin.Mesh [optional]
        Computational mesh.
    deltax : float [optional]
        Grid spacing in both X and Y directions.
    rescaling : float, default 1
        Parameter to rescale the control parameter.

    Returns
    -------
    pk, qk : numpy.ndarray
        The computed adjoint variables through space and over all time steps.
    """
    valid_options = ["alltime", "finaltime"]
    if optim not in valid_options:
        raise ValueError(f"Invalid value for 'optim': '{optim}'. Must be one of {valid_options}.")

    ## For gradient smoothing
    # V_vec = df.VectorFunctionSpace(mesh, "CG", 1)  # continuous vector field
    # V_dg0 = df.VectorFunctionSpace(mesh, "DG", 0)  # discontinuous gradient projection
    # u = df.TrialFunction(V_vec)
    # v = df.TestFunction(V_vec)
    # print("Using gradient smoothing for p")
    
    delta, Dm, Df, chi, _, eta = get_parameters()
    
    p = df.TrialFunction(V)
    w = df.TestFunction(V)
    M = assemble_sparse_lil(p*w*df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(p), df.grad(w)) * df.dx)

    # Set final-time conditions
    if optim=="finaltime":
        pk[num_steps * nodes :] = uhat - uk[num_steps * nodes :]
        qk[num_steps * nodes :] = vhat - vk[num_steps * nodes :]
    t = T
    print("\nSolving adjoint equation...")
    for i in reversed(range(0, num_steps)): # solve for pk(t_n), qk(t_n)
        start = i * nodes
        end = (i + 1) * nodes
        t -= dt
        if i % 10 == 0:
            print("t = ", round(t, 4))
            
        q_np1 = qk[end : end + nodes] # qk(t_{n+1})
        p_np1 = pk[end : end + nodes] # pk(t_{n+1})
    
        p_np1_fun = vec_to_function(p_np1, V) 
        q_np1_fun = vec_to_function(q_np1, V) 

        u_n_fun = vec_to_function(uk[start : end], V)      # uk(t_n)
        v_n_fun = vec_to_function(vk[start : end], V)      # vk(t_n)

        control_fun = vec_to_function(control[start : end], V) # ck(t_n)
        
        # Solve R-D equation for the variable "q" with a direct solver        
        Aa = assemble_sparse(
            (1-eta*u_n_fun) * df.exp(-eta*u_n_fun) * df.dot(df.grad(p), df.grad(v_n_fun)) * w * df.dx)
        
        Mat_p = lil_matrix(Ad.shape)
        Mat_p[:,:]  = Dm*Ad[:,:] - chi*Aa[:,:]
        
        rhs_p = np.asarray(df.assemble(control_fun * q_np1_fun / rescaling * w * df.dx))
        if optim == "alltime":
            rhs_p += uhat[start : end] - uk[start : end]
            
        p_new = fct_alg_ref(Mat_p, rhs_p, p_np1, dt, nodes, M, M_lumped, 
                                dof_neighbors, vertex_to_dof=vertex_to_dof)
        ## Option: rescale boundary nodes and smooth corners (also uncomment vector spaces above and code for q below)
        # p_new = rescale_boundary_nodes(p_new, vertex_to_dof, a1=0, a2=1, deltax=deltax)
        # p_new = smooth_corners_on_boundary(p_new, V, vertex_to_dof, a1=0, a2=1, deltax=deltax)
        # print("Using rescaling and smoothing for p,q")
        pk[start:end] = p_new
        
        p_n_fun = vec_to_function(pk[start:end], V)
        
        ## Option: Gradient smoothing:
        # # Project raw gradient of p_n_fun into DG(0)
        # grad_p_raw = df.project(df.grad(p_n_fun), V_dg0)
        # # Solve a variational problem to smooth grad_p_raw into CG(1)
        # a = df.inner(u, v) * df.dx
        # L = df.inner(grad_p_raw, v) * df.dx
        # grad_p_smooth = df.Function(V_vec)
        # df.solve(a == L, grad_p_smooth)
        # rhs_q = np.asarray(df.assemble(
        #     chi * u_n_fun * df.exp(-eta * u_n_fun) * df.dot(grad_p_smooth, grad(w)) * df.dx))
        
        # if using gradient smoothing, disable rhs_q below
        rhs_q = np.asarray(df.assemble(
            chi*u_n_fun * df.exp(-eta*u_n_fun) * df.dot(df.grad(p_n_fun), df.grad(w))*df.dx))
        if optim == "alltime":
            rhs_q += vhat[start : end] - vk[start : end]
            
        Mat_q = M + dt*(Df*Ad + delta*M)
        
        q_new = spsolve(Mat_q, M@q_np1 + dt*rhs_q) 
        ## Option: rescale boundary nodes and smooth corners
        # q_new = rescale_boundary_nodes(q_new, vertex_to_dof, a1=0, a2=1, deltax=deltax)
        # q_new = smooth_corners_on_boundary(q_new, V, vertex_to_dof, a1=0, a2=1, deltax=deltax)
        qk[start:end] = q_new
        
        if show_plots: # to use for debugging and just adjoint equation solver
            sqnodes = round(np.sqrt(nodes))
            pk_re = reorder_vector_from_dof(pk[start:end], 1, nodes, vertex_to_dof).reshape((sqnodes,sqnodes))
            qk_re = reorder_vector_from_dof(qk[start:end], 1, nodes, vertex_to_dof).reshape((sqnodes,sqnodes))
            sc_uhat_re = 0.2*reorder_vector_from_dof(uhat[start:end], 1, nodes, vertex_to_dof).reshape((sqnodes,sqnodes))
            sc_vhat_re = 0.2*reorder_vector_from_dof(vhat[start:end], 1, nodes, vertex_to_dof).reshape((sqnodes,sqnodes))
                           
            fig = plt.figure(figsize=(20, 5))
            ax = fig.add_subplot(1, 4, 1)
            im1 = ax.imshow(pk_re)
            cb1 = fig.colorbar(im1, ax=ax)
            ax.set_title(f"Computed adjoint $p$ at t={round(t, 5)}")
        
            ax = fig.add_subplot(1, 4, 2)
            im2 = ax.imshow(qk_re)
            cb2 = fig.colorbar(im2, ax=ax)
            ax.set_title(f"Computed adjoint $q$ at t={round(t, 5)}")
            
            ax = fig.add_subplot(1, 4, 3)
            im3 = ax.imshow(sc_uhat_re)
            cb3 = fig.colorbar(im3, ax=ax)
            ax.set_title(f"$0.2*\hat u$ at t={round(t, 5)}")
        
            ax = fig.add_subplot(1, 4, 4)
            im4 = ax.imshow(sc_vhat_re)
            cb4 = fig.colorbar(im4, ax=ax)
            ax.set_title(f"$0.2*\hat v$ at t={round(t, 5)}")
            plt.show()
            fig.tight_layout(pad=3.0)
            plt.savefig(os.path.join(out_folder, f"/adj_{i:03}.png"))
            # Clear and remove objects explicitly
            ax.clear()      # Clear axes
            cb1.remove()    # Remove colorbars
            cb2.remove()
            del im1, im2, cb1, cb2
            fig.clf()
            plt.close(fig) 
    return pk, qk

def smooth_corners_on_boundary(vec, V, vertex_to_dof, a1, a2, deltax):
    """
    Replace the value at each corner DoF with the average of its boundary neighbors.

    Parameters
    ----------
    vec : numpy.ndarray 
        A 1D vector of a flattened 2D array over a square mesh in DoF ordering.
    V : FunctionSpace 
        Finite element function space.
    vertex_to_dof : numpy.ndarray 
        Mapping from vertex indices to DoF indices.

    a1, a2 : float 
        Domain bounds (assumed square).
    deltax : float 
        Grid spacing in both X and Y directions.

    Returns
    -------
    new_vec : numpy.ndarray
        Modified vec with smoothed corners.
    """
    sqnodes = round((a2 - a1) / deltax) + 1
    corner_vertices = {
        'bl': 0,
        'br': sqnodes - 1,
        'tl': (sqnodes - 1) * sqnodes,
        'tr': sqnodes * sqnodes - 1
    }

    # Get corresponding DoF indices
    corner_dofs = {k: int(vertex_to_dof[v]) for k, v in corner_vertices.items()}

    # Neighboring boundary vertices (horizontal and vertical) for each corner
    boundary_neighbors = {
        'bl': [1, sqnodes],               # right and top neighbor
        'br': [sqnodes - 2, 2*sqnodes - 1], # left and top neighbor
        'tl': [(sqnodes - 2) * sqnodes, (sqnodes - 1) * sqnodes + 1],  # bottom and right
        'tr': [(sqnodes - 1) * sqnodes + sqnodes - 2, sqnodes * (sqnodes - 1) - 1]  # bottom and left
    }

    new_vec = vec.copy()

    for corner, neighbors in boundary_neighbors.items():
        neighbor_dofs = [int(vertex_to_dof[v]) for v in neighbors]
        avg = np.mean([vec[d] for d in neighbor_dofs])
        new_vec[corner_dofs[corner]] = avg

    return new_vec
    
def rescale_boundary_nodes(u_vec, vertex_to_dof, a1=0, a2=1, deltax=0.025):
    """
    Linearly rescales boundary node values to fall within the range of
    the adjacent inner row/column of nodes.

    Parameters
    ----------
    u_vec : numpy.ndarray
        The vector of nodal values (DoFs).
    V : FunctionSpace 
        Finite element function space.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.
    a1: float, default 0
        Domain bound (start), square domain assumed.
    a2 : float, default 1
        Domain bounds (end), square domain assumed.
    deltax : float, default 0.025
        Grid spacing in both X and Y directions.
        
    Returns
    -------
    new_u : numpy.ndarray
        Rescaled DoF vector.
    """
    new_u = u_vec.copy()
    sqnodes = round((a2 - a1) / deltax) + 1  # number of nodes per side

    def index(i, j):
        return i * sqnodes + j  # row-major ordering

    boundaries = {
        "bottom": [(0, j) for j in range(sqnodes)],
        "top": [(sqnodes - 1, j) for j in range(sqnodes)],
        "left": [(i, 0) for i in range(sqnodes)],
        "right": [(i, sqnodes - 1) for i in range(sqnodes)],
    }

    adjacents = {
        "bottom": [(1, j) for j in range(sqnodes)],
        "top": [(sqnodes - 2, j) for j in range(sqnodes)],
        "left": [(i, 1) for i in range(sqnodes)],
        "right": [(i, sqnodes - 2) for i in range(sqnodes)],
    }

    global_min = np.min(u_vec)
    global_max = np.max(u_vec)
    eps = 1e-12  # for safety in division

    for side in boundaries:
        b_indices = [index(i, j) for i, j in boundaries[side]]
        a_indices = [index(i, j) for i, j in adjacents[side]]

        b_dofs = [int(vertex_to_dof[v]) for v in b_indices]
        a_dofs = [int(vertex_to_dof[v]) for v in a_indices]

        interior_values = [u_vec[d] for d in a_dofs]
        u_min_adj = min(interior_values)
        u_max_adj = max(interior_values)

        # Avoid division by zero if global range is flat
        scale_denominator = max(global_max - global_min, eps)

        for d in b_dofs:
            u_b = u_vec[d]
            t = (u_b - global_min) / scale_denominator
            new_u[d] = u_min_adj + t * (u_max_adj - u_min_adj)
    return new_u

    