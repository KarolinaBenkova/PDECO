import dolfin as df
import numpy as np
from warnings import warn

import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix

from shared.assembly import assemble_sparse_lil
from fct.algorithm import row_lump, fct_alg_ref
from shared.fenics_utils import vec_to_function
from fenics_utils import reorder_vector_from_dof
from nonlinear.parameters import get_parameters

def solve_nonlinear_equation(control, var1, var2, V, nodes, num_steps, dt, dof_neighbors,
                             control_fun=None, show_plots=False, vertex_to_dof=None):
    """
    Solver for the nonlinear equation:
    du/dt + div(-eps*grad(u) + w*u) - u + 1/3*u^3 = c      in Ωx[0,T]
                                            du/dn = 0      on ∂Ωx[0,T]
                                             u(0) = u0(x)  in Ω
    where 
    div (w) = 0  in Ωx[0,T]
    w⋅n = 0      on ∂Ωx[0,T]                                             
          
    Parameters
    ----------
    control : numpy.ndarray 
        Control variable.
    var1 : numpy.ndarray 
        The state variable influenced by the control variable.
    var2 : numpy.ndarray 
        Placeholder for a second state variable, input needs to be None.
    V : FunctionSpace : 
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

    Returns
    -------
    var1, None : tuple (numpy.ndarray, None)
        Solution for the state variable var1 and None for compatibility with 
        usage in armijo_line_search that requires a tuple.
    """
    if var2 is not None:
        warn("Warning: 'var2' is not None. Ensure this is intentional.")
        
    eps, _, wind = get_parameters()
    u = df.TrialFunction(V)
    v = df.TestFunction(V)
    sqnodes = round(np.sqrt(nodes))
    M = assemble_sparse_lil(u*v*df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    A = assemble_sparse_lil(df.dot(wind, df.grad(v))*u * df.dx)
    Mat_var1 = lil_matrix(A.shape)
    Mat_var1[:,] = A[:,:] - eps * Ad[:,:]
    
    # Reset variable but keep initial conditions
    var1[nodes:] = np.zeros(num_steps * nodes)
    t = 0
    print("\nSolving nonlinear state equation...")
    for i in range(1,num_steps + 1):           # Solve for var1(t_{n+1})
        start = i * nodes
        end = (i + 1) * nodes
        t += dt
        if i % 20 == 0:
            print("t = ", round(t, 4))

        var1_n = var1[start - nodes : start]
        var1_n_fun = vec_to_function(var1_n, V) 
        if control_fun is None:
            control_fun = vec_to_function(control[start : end], V)
            
        M_u2 = assemble_sparse_lil(var1_n_fun**2 * u * v *df.dx)
        Mat_rhs = lil_matrix(A.shape)
        Mat_rhs[:,:] = -M[:,:] + 1/3*M_u2[:,:]
        var1_rhs = np.asarray(df.assemble(control_fun * v *df.dx))
        var1[start:end] = fct_alg_ref(-Mat_var1, var1_rhs, var1_n, dt, nodes, M, M_lumped, 
                        dof_neighbors, non_flux_mat = Mat_rhs)
        
        if show_plots is True and i % 100 == 0:
            var1_re = reorder_vector_from_dof(var1[start:end],1, nodes, vertex_to_dof)
            plt.imshow(var1_re.reshape((sqnodes,sqnodes)))
            plt.colorbar()
            plt.title(f"Computed state $u$ at t = {round(t,5)}")
            plt.show()
    return var1, None

def solve_adjoint_nonlinear_equation(uk, uhat_T, pk, T, V, nodes, num_steps, dt, dof_neighbors):
    """
    Solves the adjoint equation corresponding to final-time optimization:
    dp/dt + div(-eps*grad(p) + w*p) + u^2*p - p =  0         in Ω × [0,T]
                                          dp/dn = 0          on ∂Ω × [0,T]
                                           p(T) = uhat - u   in Ω
    corresponding to the nonlinear state equation:
    du/dt + div(-eps*grad(u) + w*u) - u + (1/3)*u^3 = c      in Ω × [0,T]
                                              du/dn = 0      on ∂Ω × [0,T]
                                               u(0) = u0(x)  in Ω
    where the velocity field satisfies:
    div(w) = 0   in Ω × [0,T]
    w⋅n = 0      on ∂Ω × [0,T]

    Parameters
    ----------
    uk : numpy.ndarray 
        The state variable influenced by the control variable.
    uhat_T : numpy.ndarray 
        The desired target state at the final time T.
    pk : numpy.ndarray 
        The adjoint variable, initialized at final time T.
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

    Returns
    -------
    pk: numpy.ndarray
        The computed adjoint variable pk at all time steps.
    """
    eps, _, wind = get_parameters()
    
    u = df.TrialFunction(V)
    v = df.TestFunction(V)
    M = assemble_sparse_lil(u*v*df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    A = assemble_sparse_lil(df.dot(wind, df.grad(v))*u * df.dx)
    Mat_p = lil_matrix(A.shape)
    Mat_p[:,] = -A[:,:] - eps * Ad[:,:]

    # Set final-time conditions
    pk[num_steps * nodes :] = uhat_T - uk[num_steps * nodes :]
    t = T
    print("\nSolving adjoint equation...")
    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes
        t -= dt
        if i % 50 == 0:
            print("t = ", round(t, 4))
            
        pk_np1 = pk[end : end + nodes]                  # pk(t_{n+1})
        uk_n_fun = vec_to_function(uk[start : end], V)  # uk(t_n)
        M_u2 = assemble_sparse_lil(uk_n_fun**2 * u * v *df.dx)
        Mat_rhs = lil_matrix(A.shape)
        Mat_rhs[:,:] = M_u2[:,:] - M[:,:] 
        p_rhs = np.zeros(nodes)
        pk[start:end] = fct_alg_ref(-Mat_p, p_rhs, pk_np1, dt, nodes, M, M_lumped, 
                                dof_neighbors, non_flux_mat = Mat_rhs)
    return pk

def plot_nonlinear_solution(uk, pk, ck, uhat_T_re, T_data, it, nodes, num_steps, 
                            dt, out_folder, vertex_to_dof, step_freq=20):
    """
    Produces plots for the computed state variable, adjoint variable, and control variable 
    of the final-time nonlinear equation PDECO problem.
    Parameters
    ----------
    uk : numpy.ndarray 
        The state variable in dof ordering.
    pk : numpy.ndarray
        The adjoint variable in dof ordering.
    ck : numpy.ndarray
        The control variable in dof ordering.
    uhat_T_re : numpy.ndarray
        The desired target state for u at the final time T in vertex ordering
    T_data : float
        Final time of the simulation.
    it : int
        Current iteration number.
    nodes : int
        Number of nodes in the mesh.
    num_steps : int
        Number of time steps.
    dt : float
        Time step size.
    out_folder : str
        Output folder for saving plots.
    vertex_to_dof : numpy.ndarray
        Mapping from vertex indices to DoF indices.
    step_freq : int, default 20
        Frequency of steps to plot.
    
    Returns
    -------
    None
        The function saves the plots to the specified folder and does not return any value.
    """
    sqnodes = round(np.sqrt(nodes))
    uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertex_to_dof)
    ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertex_to_dof)
    pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertex_to_dof)
    
    for i in range(num_steps):
        startP = i * nodes
        endP = (i+1) * nodes
        tP = i * dt
        
        startU = (i+1) * nodes
        endU = (i+2) * nodes
        tU = (i+1) * dt
        
        u_re = uk_re[startU : endU].reshape((sqnodes,sqnodes))
        c_re = ck_re[startP : endP].reshape((sqnodes,sqnodes))
        p_re = pk_re[startP : endP].reshape((sqnodes,sqnodes))
            
        if i % step_freq == 0 or i == num_steps-1:
            
            fig = plt.figure(figsize=(20, 5))

            ax = fig.add_subplot(1, 4, 1)
            im1 = ax.imshow(uhat_T_re)
            cb1 = fig.colorbar(im1, ax=ax)
            ax.set_title(f"{it=}, Desired state for $u$ taken at t={T_data}")
        
            ax = fig.add_subplot(1, 4, 2)
            im2 = ax.imshow(u_re)
            cb2 = fig.colorbar(im2, ax=ax)
            ax.set_title(f"Computed state $u$ at t={round(tU, 5)}")
        
            ax = fig.add_subplot(1, 4, 3)
            im3 = ax.imshow(p_re)
            cb3 = fig.colorbar(im3, ax=ax)
            ax.set_title(f"Computed adjoint $p$ at t={round(tP, 5)}")
        
            ax = fig.add_subplot(1, 4, 4)
            im4 = ax.imshow(c_re)
            cb4 = fig.colorbar(im4, ax=ax)
            ax.set_title(f"Computed control $c$ at t={round(tP, 5)}")
            
            fig.tight_layout(pad=3.0)
            plt.savefig(out_folder + f"/it_{it}_plot_{i:03}.png")
        
            # Clear and remove objects explicitly
            ax.clear()      # Clear axes
            cb1.remove()    # Remove colorbars
            cb2.remove()
            cb3.remove()
            cb4.remove()
            del im1, im2, im3, im4, cb1, cb2, cb3, cb4
            fig.clf()
            plt.close(fig) 
    return None