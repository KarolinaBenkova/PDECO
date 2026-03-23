import dolfin as df
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from shared.assembly import assemble_sparse_lil, assemble_sparse
from fct.algorithm import row_lump, fct_alg_ref
from shared.fenics_utils import vec_to_function
from advective_schnakenberg.params import get_parameters

def solve_schnak_system(control, var1, var2, V, nodes, num_steps, dt, dof_neighbors,
                        control_fun=None, rescaling=1):
    """
    Solver for the advective Schnakenberg system
    du/dt + div(-Du*grad(u) + ω1*w*u) + γ*(u-u^2v) = γ*(c/r)     in Ω × [0,T]
    dv/dt + div(-Dv*grad(v) + ω2*w*v) + γ*(u^2v-b) = 0       in Ω × [0,T]
                         (-Du*grad(u) + ω1*w*u) ⋅ n = 0     on ∂Ω × [0,T]
                         (-Dv*grad(v) + ω2*w*v) ⋅ n = 0     on ∂Ω × [0,T]
                                                   u(0) = u0(x)   in Ω
                                                   v(0) = v0(x)   in Ω

    Parameters
    ----------
    control : numpy.ndarray 
        Control variable.
    var1 : numpy.ndarray 
        The state variable influenced by the control variable.
    var2 : numpy.ndarray
        The second state variable.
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
    rescaling : float, default 1
        Parameter to rescale the control parameter.

    Returns
    -------
    var1, var2 : tuple
        Solutions for the state variables var1 and var2.
    """
    Du, Dv, _, c_b, gamma, omega1, omega2, wind = get_parameters()
    u = df.TrialFunction(V)
    v = df.TestFunction(V)
    M = assemble_sparse_lil(u * v * df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(v)) * df.dx)
    
    # Reset variables but keep initial conditions
    var1[nodes :] = np.zeros(num_steps * nodes)
    var2[nodes :] = np.zeros(num_steps * nodes)
    t = 0
    print("Solving the system of advective Schnakenberg state equations...")
    for i in range(1, num_steps + 1):   # Solve for var1(t_{n+1}), var2(t_{n+1})
        start = i * nodes
        end = (i + 1) * nodes
        t += dt
        wind.t = t

        if i % 50 == 0:
            print("t = ", round(t, 4))
        
        var1_n = var1[start - nodes : start]
        var2_n = var2[start - nodes : start]
        
        # Define previous time-step solution as a function
        var1_n_fun = vec_to_function(var1_n, V)
        var2_n_fun = vec_to_function(var2_n, V)
        if control_fun is None:
            control_fun = vec_to_function(control[start : end], V)
        
        # Solve for u using FCT (advection-dominated equation)
        A = assemble_sparse_lil(df.dot(wind, df.grad(v)) * u * df.dx)
        Mat_var1 = lil_matrix(A.shape)
        Mat_var1[:,:] = Du*Ad[:,:] - omega1*A[:,:]
        rhs_var1 = np.asarray(df.assemble((
            gamma/rescaling*control_fun + gamma*(var1_n_fun**2 * var2_n_fun))* v * df.dx))

        var1[start : end] = fct_alg_ref(Mat_var1, rhs_var1, var1_n, dt, nodes, M, 
                                    M_lumped, dof_neighbors, non_flux_mat=gamma*M)

        var1_np1_fun = vec_to_function(var1[start : end], V)
        M_u2 = assemble_sparse(var1_np1_fun **2 * u * v *df.dx)
        
        # Solve for v using a direct solver (assumes Dv >> ω2)
        rhs_var2 = np.asarray(df.assemble((gamma*c_b)* v * df.dx))
        Mat_var2 = M + dt*(Dv*Ad - omega2*A + gamma*M_u2)
        var2[start : end] = spsolve(Mat_var2, M@var2_n + dt*rhs_var2) 
    return var1, var2

def solve_adjoint_schnak_system(uk, vk, uhat_T, vhat_T, pk, qk, T, V, nodes, num_steps, dt, dof_neighbors):
    """
    Solves the adjoint system equations corresponding to final-time optimization:
    -dp/dt + div(-Du*grad(p) - ω1*w*p) + γ*p + 2*γ*u*v*(q-p) = 0   in Ωx[0,T]
    -dq/dt + div(-Dv*grad(q) - ω2*w*q) + γ*u^2*(q-p) = 0           in Ωx[0,T]
                                       dp/dn = dq/dn = 0           on ∂Ωx[0,T]
                                                p(T) = û_T - u(T)  in Ω
                                                q(T) = v̂_T - v(T)  in Ω

    corresponding to the advective Schnakenberg system:
    du/dt + div(-Du*grad(u) + ω1*w*u) + γ(u-u^2v) = γ*c     in Ω × [0,T]
    dv/dt + div(-Dv*grad(v) + ω2*w*v) + γ(u^2v-b) = 0       in Ω × [0,T]
                         (-Du*grad(u) + ω1*w*u)⋅n = 0       on ∂Ω × [0,T]
                         (-Dv*grad(v) + ω2*w*v)⋅n = 0       on ∂Ω × [0,T]
                                             u(0) = u0(x)   in Ω
                                             v(0) = v0(x)   in Ω
    where the velocity field satisfies:
    div(w) = 0   in Ω × [0,T]

    Parameters
    ----------
    uk : numpy.ndarray 
        The state variable influenced by the control variable.
    vk : numpy.ndarray 
        The second state variable.
    uhat_T : numpy.ndarray 
        The desired target state for u at the final time T.
    vhat_T : numpy.ndarray 
        The desired target state for v at the final time T.
    pk : numpy.ndarray 
        The adjoint variable, initialized at final time T.
    qk : numpy.ndarray 
        Second adjoint variable, initialized at final time T.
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
    pk, qk : tuple (numpy.ndarray, numpy.ndarray)
        The computed adjoint variables through space and over all time steps.
    """
    
    Du, Dv, _, _, gamma, omega1, omega2, wind = get_parameters()
    
    u = df.TrialFunction(V)
    w = df.TestFunction(V)  
    M = assemble_sparse_lil(u*w*df.dx)
    M_lumped = row_lump(M, nodes)
    Ad = assemble_sparse_lil(df.dot(df.grad(u), df.grad(w)) * df.dx)

    # Set final-time conditions
    pk[num_steps * nodes :] = uhat_T - uk[num_steps * nodes :]
    qk[num_steps * nodes :] = vhat_T - vk[num_steps * nodes :]
    t = T
    print("\nSolving adjoint equation...")
    for i in reversed(range(0, num_steps)): # solve for pk(t_n), qk(t_n)
        start = i * nodes
        end = (i + 1) * nodes
        t -= dt
        if i % 50 == 0:
            print("t = ", round(t, 4))
            
        q_np1 = qk[end : end + nodes] # qk(t_{n+1})
        p_np1 = pk[end : end + nodes] # pk(t_{n+1})
    
        p_np1_fun = vec_to_function(p_np1, V) 
        u_n_fun = vec_to_function(uk[start : end], V)      # uk(t_n)
        v_n_fun = vec_to_function(vk[start : end], V)      # vk(t_n)
        
        wind.t = t
        
        # First solve for q, then for p
        A = assemble_sparse_lil(df.dot(wind,df.grad(u)) * w * df.dx)

        M_u2 = assemble_sparse_lil(u_n_fun **2 * u * w *df.dx)
        rhs_q = np.asarray(df.assemble(gamma * p_np1_fun * u_n_fun**2 * w * df.dx))
        Mat_q = M + dt*(Dv*Ad - omega2*A + gamma*M_u2)
        qk[start:end] = spsolve(Mat_q, M@q_np1 + dt*rhs_q) 
        
        q_n_fun = vec_to_function(qk[start:end], V)
        
        Mat_p = lil_matrix(A.shape)
        Mat_p[:,:]  = Du*Ad[:,:] - omega1*A[:,:] 
        M_uv = assemble_sparse_lil(u_n_fun * v_n_fun * u * w *df.dx)
        rhs_p = np.asarray(df.assemble(-2 * gamma * u_n_fun * v_n_fun * q_n_fun * w * df.dx))
        Mat_rhs = lil_matrix(A.shape)
        Mat_rhs[:,:] = gamma*M[:,:] - 2*gamma*M_uv[:,:]
        pk[start:end] = fct_alg_ref(Mat_p, rhs_p, p_np1, dt, nodes, M, M_lumped, 
                                dof_neighbors, non_flux_mat=Mat_rhs)
    return pk, qk
