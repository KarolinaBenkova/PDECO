from pathlib import Path
import json

import dolfin as df
import numpy as np
import matplotlib.pyplot as plt

from shared.assembly import assemble_sparse_lil, assemble_sparse
from shared.fenics_utils import (
    reorder_vector_to_dof,
    reorder_vector_from_dof,
    vec_to_function,
)
from fct.algorithm import (
    row_lump,
    find_node_neighbours,
    fct_solve,
)
from shared.objective import cost_functional
from shared.optimization import armijo_line_search_ref
from shared.norms import l2_norm_sq_q

# ---------------------------------------------------------------------------
### PDE-constrained optimisation problem for the advection-diffusion equation
# ----------------------------------------------------------------------------
### Solved using Flux-corrected transport method
### Formed for all-time optimization
### Exact solution for testing provided
# ----------------------------------------------------------------------------
# min_{u,v,a,b} 1/2*||u-\hat{u}||^2 + beta/2*||c||^2  (norms in L^2)
# subject to:
#  u_t - d_u*grad^2(u) + w ⋅ grad(u)) = c + g       in Ωx[0,T]
#                               du/dn = 0           on ∂Ωx[0,T]
#                                u(0) = u0(x)       in Ω

# w = velocity/wind vector with the following properties:
#                             div (w) = 0           in Ωx[0,T]
#                               w ⋅ n = 0           on ∂Ωx[0,T]

# Optimality conditions:
#  u_t - d_u*grad^2(u) + w ⋅ grad(u)) = c + g                in Ωx[0,T]
#    -p_t - d_u*grad^2 p - w ⋅ grad(p)= \hat{u} - u          in Ωx[0,T]
#                       dp/dn = du/dn = 0                    on ∂Ωx[0,T]
#                                u(0) = u0(x)                in Ω
#                                p(T) = 0                    in Ω
# Gradient equation:                c = 1\beta * p
#                                   c = P_[ca,cb] (1/beta*p) in Ωx[0,T]
# ---------------------------------------------------------------------------

# Set the working directory to be ../PDECO/scripts/ (cd here first)
script_dir = Path.cwd()
out_dir = script_dir.parent / "outputs" / "advection_diffusion_exact"
out_dir.mkdir(parents=True, exist_ok=True)

# Set domain parameters
a1 = 0
a2 = 1
deltax = 0.05
intervals_line = round((a2-a1)/deltax)

# Regularization parameter
beta = 0.001

# Diffusion coefficient
d_u = 0.001

# Box constraints for c, exact solution is in [0,1]
c_upper = 0.5
c_lower = 0

# Parameters for exact solution
e1 = 0.2
e2 = 0.3
k1 = 1
k2 = 1

# Time discretization parameters
dt = 2*deltax**2
T = 1
num_steps = round(T / dt)
tol = 10**-4
optim = "alltime"

# Plotting options
show_plots = True
save_solution_plots_every = 50

# Assuming a square grid throughout
mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line)

V = df.FunctionSpace(mesh, 'CG', 1)
nodes = V.dim()    
sqnodes = int(round(np.sqrt(nodes)))
u = df.TrialFunction(V)
v = df.TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X,Y)

vertextodof = df.vertex_to_dof_map(V)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertextodof)

# Run-specific output directory
run_name = "{}_dx{}_dt{}_T{}_beta{}".format(optim, deltax, round(dt,10), T, beta)
run_name = run_name.replace(".", "p")
run_out_dir = out_dir / run_name
run_out_dir.mkdir(parents=True, exist_ok=True)

def uex(t,X,Y,e1,k1):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions), time
    '''
    out = np.exp(e1*t) * ( np.sin(k1*np.pi*X) * np.sin(k1*np.pi*Y) )**2
    return out

def pex(t,X,Y,e2,k2):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions), time
    '''
    out = (np.exp(e2*T) - np.exp(e2*t)) * ( np.sin(k2*np.pi*X) * np.sin(k2*np.pi*Y) )**2
    return out

def cex(t,X,Y,e2,k2,c_lower,c_upper):
    # project the control on [c_a,c_b]
    out = np.clip(1/beta*pex(t,X,Y,e2,k2),c_lower,c_upper)
    
    return out

def gex(t,X,Y,e1,e2,k1,k2,d_u,c_lower,c_upper):
    '''
    Source function for the exact solution in the convection-diffusion equation.
    '''
    u_ex = uex(t,X,Y,e1,k1)
    c_ex = cex(t,X,Y,e2,k2,c_lower,c_upper)
    wx,wy,_ = velocity(X,Y,a1,a2)
    dudx = 2*k1*np.pi*np.exp(e1*t)*np.sin(k1*np.pi*X)*np.cos(k1*np.pi*X) * np.sin(k1*np.pi*Y)**2
    dudy = 2*k1*np.pi*np.exp(e1*t)*np.sin(k1*np.pi*X)**2 *np.sin(k1*np.pi*Y) *np.cos(k1*np.pi*Y) 
    du2dx2 = 2*(np.pi*k1)**2 * np.exp(e1*t) * np.cos(2*k1*np.pi*X) *  np.sin(k1*np.pi*Y)**2
    du2dy2 = 2*(np.pi*k1)**2 * np.exp(e1*t) * np.sin(k1*np.pi*X)**2 * np.cos(2*k1*np.pi*Y)
    
    out = e1*u_ex - d_u*(du2dx2 + du2dy2) + wx*dudx + wy*dudy - c_ex
    return out

def uhatex(t,X,Y,e1,e2,k1,k2,d_u):
    '''
    Source function for the exact solution in the convection-diffusion equation.
    '''
    u_ex = uex(t,X,Y,e1,k1)
    wx,wy,_ = velocity(X,Y,a1,a2)
    
    dpdt = -e2* np.exp(e2*t) * ( np.sin(k2*np.pi*X) * np.sin(k2*np.pi*Y) )**2
    dpdx = 2*k2*np.pi*(np.exp(e2*T) - np.exp(e2*t)) *np.sin(k2*np.pi*X)*np.cos(k2*np.pi*X) * np.sin(k2*np.pi*Y)**2
    dpdy = 2*k2*np.pi*(np.exp(e2*T) - np.exp(e2*t)) *np.sin(k2*np.pi*X)**2 *np.sin(k2*np.pi*Y) *np.cos(k2*np.pi*Y) 
    dp2dx2 = 2*(np.pi*k2)**2 * (np.exp(e2*T) - np.exp(e2*t)) * np.cos(2*k2*np.pi*X) *  np.sin(k2*np.pi*Y)**2
    dp2dy2 = 2*(np.pi*k2)**2 * (np.exp(e2*T) - np.exp(e2*t)) * np.sin(k2*np.pi*X)**2 * np.cos(2*k2*np.pi*Y)
    
    out = -dpdt - d_u*(dp2dx2 + dp2dy2) - wx*dpdx - wy*dpdy + u_ex
    return out

def velocity(X,Y,a1,a2):
    
    if a1==0 and a2==1: ## [0,1]^2
        wx = 2*(Y-0.5)*X*(1-X)
        wy = -2*(X-0.5)*Y*(1-Y)
        wind = df.Expression(('2*(x[1]-0.5)*x[0]*(1-x[0])','-2*(x[0]-0.5)*x[1]*(1-x[1])'), degree=4)

    elif a1==-1 and a2==1: ## [-1,1]^2
        wx = 2*Y*(1+X)*(1-X)
        wy = -2*X*(1+Y)*(1-Y)
        wind = df.Expression(('2*x[1]*(1+x[0])*(1-x[0])','-2*x[0]*(1+x[1])*(1-x[1])'), degree=4)
    else:
        raise ValueError("No velocity field defined for the domain specified.")

    return wx, wy, wind

def fct_solve_adv_diff_state(control, state_base, var2_base, V, nodes,
                             num_steps, dt, dof_neighbors):
    """
    Solve the forward state equation for a given control. The arguments
    `state_base` and `var2_base` are accepted for compatibility with the
    Armijo helper interface and are not used here.
    """
    del state_base, var2_base

    state = np.zeros(vec_length)
    state[:nodes] = u0

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes

        u_n = state[start - nodes : start]
        c_np1_fun = vec_to_function(control[start:end], V)
        g_np1_fun = vec_to_function(g[start:end], V)

        u_rhs = np.asarray(df.assemble((g_np1_fun + c_np1_fun) * v * df.dx))
        state[start:end] = fct_solve(
            A_u_diff, A_u_adv, u_rhs, u_n, dt, nodes, M, M_L, dof_neighbors
        )

    return state, None

_,_,wind = velocity(X,Y,a1,a2)

###################### Assemble matrices for the solver ########################
# Mass matrix
M = assemble_sparse_lil(u * v * df.dx)
# Row-lumped mass matrix
M_L = row_lump(M,nodes)
# Stiffness matrix
K = assemble_sparse(df.dot(df.grad(u), df.grad(v)) * df.dx)
# Advection matrix
A = assemble_sparse(df.dot(wind, df.grad(v))*u * df.dx)

## System matrix for the state equation: A_u = A_u_diff + A_u_adv
A_u_diff = d_u * K
A_u_adv = - A

## System matrix for the adjoint equation: A_p = A_p_diff + A_p_adv
A_p_diff = d_u * K 
A_p_adv = A

##################### Construct vectors for the solver ########################

vec_length = (num_steps + 1)*nodes # include zero and final time
g_orig = np.zeros(vec_length)
uhat_orig = np.zeros(vec_length)
for i in range(0, num_steps + 1): 
    start = i * nodes
    end = (i + 1) * nodes
    g_orig[start : end] = gex(i * dt, X, Y, e1, e2, k1, k2, d_u, c_lower, c_upper).reshape(nodes)
    uhat_orig[start : end] = uhatex(i * dt, X, Y, e1, e2, k1, k2, d_u).reshape(nodes)


uk = np.zeros(vec_length)
pk = np.zeros(vec_length)
dk = np.zeros(vec_length)
uhat = np.zeros(vec_length)
wk = np.zeros(vec_length)

# Control: Note that the first slice is inactive due to the scheme design
# [M + dt*A_u]u^{n+1} = M u^n + dt*c^{n+1} + dt*q^n (c^0 never used)
# however, t=0 slices are used in L^2 norm calculation for consistency with 
# the continuous problem formulation
ck = np.zeros(vec_length)

g = reorder_vector_to_dof(g_orig, num_steps + 1, nodes, vertextodof)
uhat = reorder_vector_to_dof(uhat_orig, num_steps + 1, nodes, vertextodof)
u0 = reorder_vector_to_dof(uex(0, X, Y, e1, k1).reshape(nodes), 1, nodes, vertextodof)

uk[:nodes] = u0

######################### Check the 3 M-matrix properties #####################
# from fct.algorithm import artificial_diffusion_mat
# from scipy.sparse import spdiags
# M_L = row_lump(M,nodes)
# D = artificial_diffusion_mat(-A_u_adv)
# A_u = A_u_diff + A_u_adv
# Mat_LO = M_L + dt * (A_u - D)

# ## 1. all diag. coefs are positive
# diag_LO = Mat_LO.diagonal()
# print("1. All diagonal coefficients are positive:", np.all(diag_LO > 0))

# ## 2. no positive off-diagonal entries
# diag_LO = spdiags(diag_LO, diags=0, m=nodes, n=nodes)
# Mat_LO_offdiag = Mat_LO - diag_LO
# print("2. Off-diagonal coefficients are non-positive:", np.all(np.all(Mat_LO_offdiag.todense() <= 0)))

# ## 3. diagonally dominant
# Mat_LO_rowsums = np.sum(Mat_LO.todense(), axis=1)
# print("3. Diagonal dominance:", np.all(Mat_LO_rowsums > 0))

# D = artificial_diffusion_mat(-A_p_adv)
# A_p = A_p_diff + A_p_adv
# Mat_LO = M_L + dt * (A_p - D)

# ## 1. all diag. coefs are positive
# diag_LO = Mat_LO.diagonal()
# print("1. All diagonal coefficients are positive:", np.all(diag_LO > 0))

# ## 2. no positive off-diagonal entries
# diag_LO = spdiags(diag_LO, diags=0, m=nodes, n=nodes)
# Mat_LO_offdiag = Mat_LO - diag_LO
# print("2. Off-diagonal coefficients are non-positive:", np.all(np.all(Mat_LO_offdiag.todense() <= 0)))

# ## 3. diagonally dominant
# Mat_LO_rowsums = np.sum(Mat_LO.todense(), axis=1)
# print("3. Diagonal dominance:", np.all(Mat_LO_rowsums > 0))

###############################################################################

params = {
    "a1": a1,
    "a2": a2,
    "deltax": deltax,
    "intervals_line": intervals_line,
    "beta": beta,
    "c_upper": c_upper,
    "c_lower": c_lower,
    "e1": e1,
    "e2": e2,
    "k1": k1,
    "k2": k2,
    "d_u": d_u,
    "dt": round(dt,10),
    "T": T,
    "num_steps": num_steps,
    "tol": tol,
    "optim": optim,
    "nodes": nodes,
    "sqnodes": sqnodes,
    "show_plots": show_plots,
    "save_solution_plots_every": save_solution_plots_every,
}


###############################################################################
###################### PROJECTED GRADIENT DESCENT #############################
###############################################################################

it = 0
cost_fun_k = cost_functional(uk, uhat, ck, num_steps, dt, M, beta, optim)
cost_fun_vals = []
armijo_iters = []

stop_crit = np.inf
stop_crit2 = np.inf

print(f'dx={deltax}, {dt=}, {T=}, {beta=}')
print('Starting projected gradient descent method...')

while ((stop_crit >= tol ) or (stop_crit2 >= tol)) and it < 1000:
    it += 1
    print(f'\n{it=}')
        
    # In k-th iteration we solve for u^k, p^k using c^k (S1 & S2)
    # and calculate c^{k+1} (S5)
    
    ###########################################################################
    ############### 1. solve the state equation using FCT #####################
    ###########################################################################
    print('Solving state equation...')
    t=0
    uk[nodes:] = np.zeros(num_steps * nodes) # initialise uk, keep IC
    for i in range(1, num_steps + 1):    # solve for uk(t_{n+1})
        start = i * nodes
        end = (i + 1) * nodes
        t += dt
        if i % 50 == 0:
            print('t = ', round(t, 4))
        
        uk_n = uk[start - nodes : start] # uk(t_n), i.e. previous time step at k-th GD iteration
        ck_np1_fun = vec_to_function(ck[start : end], V)
        g_np1_fun = vec_to_function(g[start : end], V) # g(t_{n+1})

        u_rhs = np.asarray(df.assemble((g_np1_fun + ck_np1_fun) * v * df.dx))
        uk[start:end] = fct_solve(A_u_diff, A_u_adv, u_rhs, uk_n, dt, nodes, M, M_L, dof_neighbors)
        
    ###########################################################################
    ############### 2. solve the adjoint equation using FCT ###################
    ###########################################################################

    pk = np.zeros(vec_length) # includes the final-time condition
    t=T
    print('Solving adjoint equation...')
    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes
        t -= dt
        if i % 50 == 0:
            print('t = ', round(t, 4))
            
        pk_np1 = pk[end : end + nodes] # pk(t_{n+1})
        uk_n_fun = vec_to_function(uk[start : end], V) # uk(t_n)
        uhat_n_fun = vec_to_function(uhat[start : end], V) # uhat(t_n)
        
        p_rhs =  np.asarray(df.assemble((uhat_n_fun - uk_n_fun) * v * df.dx))
        pk[start:end] = fct_solve(A_p_diff, A_p_adv, p_rhs, pk_np1, dt, nodes, M, M_L, dof_neighbors)

        
    ###########################################################################
    ##################### 3. choose the descent direction #####################
    ###########################################################################

    dk = -(beta*ck - pk)
    dk[:nodes] = 0 # u^0 given so gradient at t=0 is zero
    
    ###########################################################################
    ################## 4.-5. step size control and projection #################
    ###########################################################################
    
    # Linear PDE, calculate increment instead of solving state equation for each 
    # step size candidate in line search
    print('Solving equation for move in u...')
    t=0
    wk[nodes:] = np.zeros(num_steps * nodes)
    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes
        t += dt
        if i % 50 == 0:
            print('t = ', round(t, 4))
        
        wk_n = wk[start - nodes : start]
        dk_np1_fun = vec_to_function(dk[start : end], V)
        
        w_rhs = np.asarray(df.assemble(dk_np1_fun * v * df.dx))
        wk[start:end] = fct_solve(A_u_diff, A_u_adv, w_rhs, wk_n, dt, nodes, M, M_L, dof_neighbors)


    print('Starting Armijo line search...')
    ukp1, ckp1, armijo_iter = armijo_line_search_ref(
        uk, ck, dk, uhat, num_steps, dt, c_lower, c_upper, beta, cost_fun_k, nodes,
        optim, V, gam=1e-4, max_iter=10, s0=1, pde_solver=fct_solve_adv_diff_state,
        dof_neighbors=dof_neighbors, w1=wk)
    armijo_iters.append(armijo_iter)

    ######################### Check stopping criteria ##########################
    
    # 1. Relative change in control
    control_norm_sq = l2_norm_sq_q(ck, num_steps, dt, M)
    
    if control_norm_sq > 0:
        stop_crit = (
            l2_norm_sq_q(ckp1 - ck, num_steps, dt, M)
            / control_norm_sq
        )
    else:
        stop_crit = np.inf

    # 2. Relative change in cost functional
    cost_fun_kp1 = cost_functional(
        ukp1, uhat, ckp1, num_steps, dt, M, beta, optim
    )
    
    if np.abs(cost_fun_k) > 0:
        stop_crit2 = np.abs(cost_fun_k - cost_fun_kp1) / np.abs(cost_fun_k)
    else:
        stop_crit2 = np.inf
    cost_fun_vals.append(cost_fun_kp1)

    # Update for next iteration and for plotting
    cost_fun_k = cost_fun_kp1
    ck = ckp1
    uk = ukp1
    
    print(f'{stop_crit=}')
    print(f'{stop_crit2=}')
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(cost_fun_vals) + 1), cost_fun_vals)
    plt.xlabel('PGD iteration')
    plt.ylabel('Cost functional')
    plt.title('Cost Functional Evolution')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_out_dir / "cost_functional_evolution.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()
    
###############################################################################   

# compute adjoint state corresponding to the optimal control and state
pk = np.zeros(vec_length) # includes the final-time condition
t=T
print('Solving adjoint equation...')
for i in reversed(range(0, num_steps)):
    start = i * nodes
    end = (i + 1) * nodes
    t -= dt
    if i % 50 == 0:
        print('t = ', round(t, 4))
        
    pk_np1 = pk[end : end + nodes] # pk(t_{n+1})
    uk_n_fun = vec_to_function(uk[start : end], V) # uk(t_n)
    uhat_n_fun = vec_to_function(uhat[start : end], V) # uhat(t_n)
    
    p_rhs =  np.asarray(df.assemble((uhat_n_fun - uk_n_fun) * v * df.dx))
    pk[start:end] = fct_solve(A_p_diff, A_p_adv, p_rhs, pk_np1, dt, nodes, M, M_L, dof_neighbors)

# Mapping to order the solution vectors based on vertex indices
uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertextodof)
ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertextodof)
pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertextodof)

rel_errs_u, rel_errs_c, rel_errs_p = ([] for _ in range(3))
werrs_u, werrs_c, werrs_p = ([] for _ in range(3))

min_u = np.amin(uk[nodes:])
min_c = np.amin(ck[nodes:])
min_p = np.amin(pk[nodes:])

max_u = np.amax(uk[nodes:])
max_c = np.amax(ck[nodes:])
max_p = np.amax(pk[nodes:])

for i in range(num_steps):
    startU = (i+1) * nodes
    endU = (i+2) * nodes
    tU = (i+1) * dt
    
    u_re = uk_re[startU : endU]
    c_re = ck_re[startU : endU]
    p_re = pk_re[startU : endU]
        
    u_ex = uex(tU,X,Y,e1,k1).reshape(nodes)
    c_ex = cex(tU,X,Y,e2,k2,c_lower,c_upper).reshape(nodes)
    p_ex = pex(tU,X,Y,e2,k2).reshape(nodes)

    min_u = min(min_u, np.amin(u_ex))
    min_c = min(min_c, np.amin(c_ex))
    min_p = min(min_p, np.amin(p_ex))

    max_u = max(max_u, np.amax(u_ex))
    max_c = max(max_c, np.amax(c_ex))
    max_p = max(max_p, np.amax(p_ex))
    
    E_u = np.linalg.norm(u_ex - u_re)
    E_c = np.linalg.norm(c_ex - c_re)
    E_p = np.linalg.norm(p_ex - p_re)

    norm_u_ex = np.linalg.norm(u_ex)
    norm_c_ex = np.linalg.norm(c_ex)
    norm_p_ex = np.linalg.norm(p_ex)
    
    RE_u = E_u / norm_u_ex if norm_u_ex > 0 else np.nan
    RE_c = E_c / norm_c_ex if norm_c_ex > 0 else np.nan
    RE_p = E_p / norm_p_ex if norm_p_ex > 0 else np.nan
    
    WE_u = deltax * E_u
    WE_c = deltax * E_c
    WE_p = deltax * E_p

    rel_errs_u.append(RE_u)
    rel_errs_c.append(RE_c)
    rel_errs_p.append(RE_p)
    
    werrs_u.append(WE_u)
    werrs_c.append(WE_c)
    werrs_p.append(WE_p)

    u_re = u_re.reshape((sqnodes,sqnodes))
    c_re = c_re.reshape((sqnodes,sqnodes))
    p_re = p_re.reshape((sqnodes,sqnodes))
    
    u_ex = u_ex.reshape((sqnodes,sqnodes))
    c_ex = c_ex.reshape((sqnodes,sqnodes))
    p_ex = p_ex.reshape((sqnodes,sqnodes))
    
    if (i % save_solution_plots_every == 0) or (i == num_steps - 1) or (i == num_steps - 2):
        fig2 = plt.figure(figsize = (10,15))
        fig2.tight_layout(pad = 3.0)
        ax2 = plt.subplot(3,2,1)
        im1 = plt.imshow(u_ex, vmin = min_u, vmax = max_u)
        fig2.colorbar(im1)
        plt.title(f'Exact solution $u$ at t = {round(tU,5)}')
        ax2 = plt.subplot(3,2,2)
        im2 = plt.imshow(u_re, vmin = min_u, vmax = max_u)
        fig2.colorbar(im2)
        plt.title(f'Computed state $u$ at t = {round(tU,5)}')
        
        ax2 = plt.subplot(3,2,3)
        im1 = plt.imshow(c_ex, vmin = min_c, vmax = max_c)
        fig2.colorbar(im1)
        plt.title(f'Exact solution $c$ at t = {round(tU,5)}')
        ax2 = plt.subplot(3,2,4)
        im2 = plt.imshow(c_re, vmin = min_c, vmax = max_c)
        fig2.colorbar(im2)
        plt.title(f'Computed control $c$ at t = {round(tU,5)}')
        
        ax2 = plt.subplot(3,2,5)
        im1 = plt.imshow(p_ex, vmin = min_p, vmax = max_p)
        fig2.colorbar(im1)
        plt.title(f'Exact solution $p$ at t = {round(tU,5)}')
        ax2 = plt.subplot(3,2,6)
        im3 = plt.imshow(p_re, vmin = min_p, vmax = max_p)
        fig2.colorbar(im3)
        plt.title(f'Computed adjoint $p$ at t = {round(tU,5)}')
        fig2.savefig(
            run_out_dir / "solutions_t{:04d}.png".format(i + 1),
            dpi=300,
            bbox_inches="tight",
        )
        if show_plots:
            plt.show()
            print('------------------------------------------------------')
        else:
            plt.close(fig2)
        
    

time_points = np.arange(1, num_steps + 1) * dt
plt.figure(figsize=(8, 5))
plt.plot(time_points, werrs_u, label='u')
plt.plot(time_points, werrs_c, label='c')
plt.plot(time_points, werrs_p, label='p')
plt.xlabel('t')
plt.ylabel('Weighted error')
plt.yscale('log')
plt.title('Weighted Error Evolution')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(run_out_dir / "weighted_error_evolution.png", dpi=300)
if show_plots:
    plt.show()
else:
    plt.close()

plt.figure(figsize=(8, 5))
plt.plot(time_points, rel_errs_u, label='u')
plt.plot(time_points, rel_errs_c, label='c')
plt.plot(time_points, rel_errs_p, label='p')
plt.xlabel('t')
plt.ylabel('Relative error')
plt.yscale('log')
plt.title('Relative Error Evolution')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(run_out_dir / "relative_error_evolution.png", dpi=300)
if show_plots:
    plt.show()
else:
    plt.close()

np.save(run_out_dir / "uk.npy", uk)
np.save(run_out_dir / "ck.npy", ck)
np.save(run_out_dir / "pk.npy", pk)
np.save(run_out_dir / "uhat.npy", uhat)
np.save(run_out_dir / "g.npy", g)
np.save(run_out_dir / "u0.npy", u0)
np.save(run_out_dir / "uk_re.npy", uk_re)
np.save(run_out_dir / "ck_re.npy", ck_re)
np.save(run_out_dir / "pk_re.npy", pk_re)
np.save(run_out_dir / "X.npy", X)
np.save(run_out_dir / "Y.npy", Y)
np.save(run_out_dir / "cost_fun_vals.npy", np.asarray(cost_fun_vals))
np.save(run_out_dir / "armijo_iters.npy", np.asarray(armijo_iters))
np.save(run_out_dir / "rel_errs_u.npy", np.asarray(rel_errs_u))
np.save(run_out_dir / "rel_errs_c.npy", np.asarray(rel_errs_c))
np.save(run_out_dir / "rel_errs_p.npy", np.asarray(rel_errs_p))
np.save(run_out_dir / "werrs_u.npy", np.asarray(werrs_u))
np.save(run_out_dir / "werrs_c.npy", np.asarray(werrs_c))
np.save(run_out_dir / "werrs_p.npy", np.asarray(werrs_p))

summary = {
    "stop_crit": float(stop_crit),
    "stop_crit2": float(stop_crit2),
    "pgd_iterations": int(it),
    "armijo_iters": armijo_iters,
    "armijo_min": int(min(armijo_iters)) if armijo_iters else None,
    "armijo_max": int(max(armijo_iters)) if armijo_iters else None,
    "armijo_mean": float(np.mean(armijo_iters)) if armijo_iters else None,
    "armijo_total": int(sum(armijo_iters)) if armijo_iters else None,
    "max_rel_err_u": float(np.nanmax(rel_errs_u)),
    "max_rel_err_c": float(np.nanmax(rel_errs_c)),
    "max_rel_err_p": float(np.nanmax(rel_errs_p)),
    "max_werr_u": float(max(werrs_u)),
    "max_werr_c": float(max(werrs_c)),
    "max_werr_p": float(max(werrs_p)),
}

with open(run_out_dir / "parameters.json", "w") as f:
    json.dump(params, f, indent=2)

with open(run_out_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print('\nThe script has finished running.\n')
print(f"Saved outputs to {run_out_dir}")
print(
    f"SC1 (c): {stop_crit}\n"
    f"SC2 (cost functional): {stop_crit2}\n"
    f"PGD iterations: {it}\n"
    f"dx={deltax}\n"
)
print(f"Armijo iterations per PGD iteration: {armijo_iters}")
if armijo_iters:
    print(
        "Armijo summary: min={}, max={}, mean={:.2f}, total={}".format(
            min(armijo_iters),
            max(armijo_iters),
            np.mean(armijo_iters),
            sum(armijo_iters),
        )
    )
print(f'{dt=}, {T=}, {beta=}')
print('\nMax. of relative errors')
print('u:', np.nanmax(rel_errs_u))
print('c:', np.nanmax(rel_errs_c))
print('p:', np.nanmax(rel_errs_p))
print('\nMax of weighted errors')
print('u:', max(werrs_u))
print('c:', max(werrs_c))
print('p:', max(werrs_p))
