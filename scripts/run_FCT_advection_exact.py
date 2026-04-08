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
from shared.norms import l2_norm_sq_omega, l2_norm_sq_q

# ---------------------------------------------------------------------------
### PDE-constrained optimisation problem for the advection-diffusion equation
# ----------------------------------------------------------------------------
### Solved using Flux-corrected transport method
### Formed for all-time optimization
### Exact solution for testing provided
# ----------------------------------------------------------------------------
# min_{u,c} 1/2*||u-\hat{u}||^2 + beta/2*||c||^2  (norms in L^2)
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
out_dir = script_dir.parent / "outputs" / "advection_diffusion_exact_noproj"
out_dir.mkdir(parents=True, exist_ok=True)

# Set domain parameters
a1 = 0
a2 = 1
deltax = 0.1/2/2
intervals_line = round((a2-a1)/deltax)

# Regularization parameter
beta = 0.1

# Diffusion coefficient
d_u = 0.001

# Box constraints for c, exact solution is in [0,1]
c_upper = 10**10 #0.5
c_lower = -10**10 #0

# Parameters for exact solution
e1 = 0.2
e2 = 0.3
k1 = 2
k2 = 1

# Time discretization parameters
dt = 2*deltax**2
T = 0.5
num_steps = round(T / dt)
tol = 10**-3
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


def solve_state(control):
    """
    Solve the forward state equation for a given control trajectory.
    """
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

    return state


def solve_adjoint(state):
    """
    Solve the backward adjoint equation for a given state trajectory.
    """
    adjoint = np.zeros(vec_length)

    for i in reversed(range(0, num_steps)):
        start = i * nodes
        end = (i + 1) * nodes

        p_np1 = adjoint[end : end + nodes]
        u_n_fun = vec_to_function(state[start:end], V)
        uhat_n_fun = vec_to_function(uhat[start:end], V)

        p_rhs = np.asarray(df.assemble((uhat_n_fun - u_n_fun) * v * df.dx))
        adjoint[start:end] = fct_solve(
            A_p_diff, A_p_adv, p_rhs, p_np1, dt, nodes, M, M_L, dof_neighbors
        )

    return adjoint


def solve_state_increment(direction):
    """
    Solve the linearized state equation for the state increment induced by a
    control search direction.
    """
    increment = np.zeros(vec_length)

    for i in range(1, num_steps + 1):
        start = i * nodes
        end = (i + 1) * nodes

        w_n = increment[start - nodes : start]
        d_np1_fun = vec_to_function(direction[start:end], V)

        w_rhs = np.asarray(df.assemble(d_np1_fun * v * df.dx))
        increment[start:end] = fct_solve(
            A_u_diff, A_u_adv, w_rhs, w_n, dt, nodes, M, M_L, dof_neighbors
        )

    return increment

_,_,wind = velocity(X,Y,a1,a2)
speed = np.sqrt(X * 0 + 0)  # shape-compatible placeholder overwritten below
wx, wy, _ = velocity(X, Y, a1, a2)
speed = np.sqrt(wx**2 + wy**2)
peclet_number = float(np.max(speed) * deltax / (2 * d_u))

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
u_ex_orig = np.zeros(vec_length)
c_ex_orig = np.zeros(vec_length)
p_ex_orig = np.zeros(vec_length)
for i in range(0, num_steps + 1): 
    start = i * nodes
    end = (i + 1) * nodes
    g_orig[start : end] = gex(i * dt, X, Y, e1, e2, k1, k2, d_u, c_lower, c_upper).reshape(nodes)
    uhat_orig[start : end] = uhatex(i * dt, X, Y, e1, e2, k1, k2, d_u).reshape(nodes)
    u_ex_orig[start : end] = uex(i * dt, X, Y, e1, k1).reshape(nodes)
    c_ex_orig[start : end] = cex(i * dt, X, Y, e2, k2, c_lower, c_upper).reshape(nodes)
    p_ex_orig[start : end] = pex(i * dt, X, Y, e2, k2).reshape(nodes)


uk = np.zeros(vec_length)
pk = np.zeros(vec_length)
dk = np.zeros(vec_length)
uhat = np.zeros(vec_length)
# wk = np.zeros(vec_length)

ck = np.zeros(vec_length)

g = reorder_vector_to_dof(g_orig, num_steps + 1, nodes, vertextodof)
uhat = reorder_vector_to_dof(uhat_orig, num_steps + 1, nodes, vertextodof)
u_ex_dof = reorder_vector_to_dof(u_ex_orig, num_steps + 1, nodes, vertextodof)
c_ex_dof = reorder_vector_to_dof(c_ex_orig, num_steps + 1, nodes, vertextodof)
p_ex_dof = reorder_vector_to_dof(p_ex_orig, num_steps + 1, nodes, vertextodof)
u0 = reorder_vector_to_dof(uex(0, X, Y, e1, k1).reshape(nodes), 1, nodes, vertextodof)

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

uk = solve_state(ck)
pk = solve_adjoint(uk)
cost_fun_k = cost_functional(uk, uhat, ck, num_steps, dt, M, beta, optim)

it = 0
cost_fun_vals = []
armijo_iters = []
step_sizes = []
gradient_norms = []

stop_crit = np.inf

print('dx={}, dt={}, T={}, beta={}'.format(deltax, dt, T, beta))
print('Starting projected gradient descent method...')

while (stop_crit >= tol) and it < 1000:
    it += 1
    print('\nit={}'.format(it))

    dk = -(beta*ck - pk)
    dk[:nodes] = 0 # u^0 given so gradient at t=0 is zero

    # print('Solving equation for move in u...')
    # wk = solve_state_increment(dk)

    print('Starting Armijo line search...')
    ukp1, ckp1, armijo_iter, cost_fun_kp1, step_size = armijo_line_search_ref(
        uk, ck, dk, uhat, num_steps, dt, c_lower, c_upper, beta, cost_fun_k, nodes,
        optim, V, gam=1e-4, max_iter=10, s0=1, pde_solver=fct_solve_adv_diff_state,
        dof_neighbors=dof_neighbors, 
        # w1=wk, 
        M=M, 
        return_details=True)
    armijo_iters.append(armijo_iter)
    step_sizes.append(float(step_size))

    control_norm_sq = l2_norm_sq_q(ck, num_steps, dt, M, "right")
    if control_norm_sq > 0:
        stop_crit = np.sqrt(
            l2_norm_sq_q(ckp1 - ck, num_steps, dt, M, "right")
            / control_norm_sq
        )
    else:
        stop_crit = np.inf

    cost_fun_k = cost_fun_kp1
    ck = ckp1
    uk = ukp1
    print('Solving adjoint equation...')
    pk = solve_adjoint(uk)

    gradient_norm = np.sqrt(l2_norm_sq_q(beta * ck - pk, num_steps, dt, M, "right"))
    gradient_norms.append(float(gradient_norm))
    cost_fun_vals.append(float(cost_fun_kp1))
    
    print('stop_crit={}'.format(stop_crit))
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

final_gradient_norm = float(np.sqrt(l2_norm_sq_q(beta * ck - pk, num_steps, dt, M, "right")))

# Mapping to order the solution vectors based on vertex indices
uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertextodof)
ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertextodof)
pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertextodof)
u_ex_re = reorder_vector_from_dof(u_ex_dof, num_steps + 1, nodes, vertextodof)
c_ex_re = reorder_vector_from_dof(c_ex_dof, num_steps + 1, nodes, vertextodof)
p_ex_re = reorder_vector_from_dof(p_ex_dof, num_steps + 1, nodes, vertextodof)

rel_errs_u, rel_errs_c, rel_errs_p = ([] for _ in range(3))
abs_errs_u, abs_errs_c, abs_errs_p = ([] for _ in range(3))

min_u = np.amin(uk[nodes:])
min_c = np.amin(ck[nodes:])
min_p = np.amin(pk[nodes:])

max_u = np.amax(uk[nodes:])
max_c = np.amax(ck[nodes:])
max_p = np.amax(pk[nodes:])

for i in range(num_steps + 1):
    startU = i * nodes
    endU = (i + 1) * nodes
    tU = i * dt
    
    u_dof = uk[startU : endU]
    c_dof = ck[startU : endU]
    p_dof = pk[startU : endU]

    u_ex_dof_slice = u_ex_dof[startU : endU]
    c_ex_dof_slice = c_ex_dof[startU : endU]
    p_ex_dof_slice = p_ex_dof[startU : endU]

    u_re = uk_re[startU : endU]
    c_re = ck_re[startU : endU]
    p_re = pk_re[startU : endU]

    u_ex = u_ex_re[startU : endU]
    c_ex = c_ex_re[startU : endU]
    p_ex = p_ex_re[startU : endU]

    min_u = min(min_u, np.amin(u_ex))
    min_c = min(min_c, np.amin(c_ex))
    min_p = min(min_p, np.amin(p_ex))

    max_u = max(max_u, np.amax(u_ex))
    max_c = max(max_c, np.amax(c_ex))
    max_p = max(max_p, np.amax(p_ex))
    
    E_u = float(np.sqrt(l2_norm_sq_omega(u_ex_dof_slice - u_dof, M)))
    E_c = float(np.sqrt(l2_norm_sq_omega(c_ex_dof_slice - c_dof, M)))
    E_p = float(np.sqrt(l2_norm_sq_omega(p_ex_dof_slice - p_dof, M)))

    norm_u_ex = float(np.sqrt(l2_norm_sq_omega(u_ex_dof_slice, M)))
    norm_c_ex = float(np.sqrt(l2_norm_sq_omega(c_ex_dof_slice, M)))
    norm_p_ex = float(np.sqrt(l2_norm_sq_omega(p_ex_dof_slice, M)))
    
    RE_u = np.nan if i == 0 else E_u / norm_u_ex if norm_u_ex > 0 else np.nan
    RE_c = np.nan if i == 0 else E_c / norm_c_ex if norm_c_ex > 0 else np.nan
    RE_p = E_p / norm_p_ex if norm_p_ex > 0 else np.nan
    
    rel_errs_u.append(RE_u)
    rel_errs_c.append(RE_c)
    rel_errs_p.append(RE_p)
    abs_errs_u.append(np.nan if i == 0 else E_u)
    abs_errs_c.append(np.nan if i == 0 else E_c)
    abs_errs_p.append(E_p)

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
        plt.title('Exact solution $u$ at t = {}'.format(round(tU, 5)))
        ax2 = plt.subplot(3,2,2)
        im2 = plt.imshow(u_re, vmin = min_u, vmax = max_u)
        fig2.colorbar(im2)
        plt.title('Computed state $u$ at t = {}'.format(round(tU, 5)))
        
        ax2 = plt.subplot(3,2,3)
        im1 = plt.imshow(c_ex, vmin = min_c, vmax = max_c)
        fig2.colorbar(im1)
        plt.title('Exact solution $c$ at t = {}'.format(round(tU, 5)))
        ax2 = plt.subplot(3,2,4)
        im2 = plt.imshow(c_re, vmin = min_c, vmax = max_c)
        fig2.colorbar(im2)
        plt.title('Computed control $c$ at t = {}'.format(round(tU, 5)))
        
        ax2 = plt.subplot(3,2,5)
        im1 = plt.imshow(p_ex, vmin = min_p, vmax = max_p)
        fig2.colorbar(im1)
        plt.title('Exact solution $p$ at t = {}'.format(round(tU, 5)))
        ax2 = plt.subplot(3,2,6)
        im3 = plt.imshow(p_re, vmin = min_p, vmax = max_p)
        fig2.colorbar(im3)
        plt.title('Computed adjoint $p$ at t = {}'.format(round(tU, 5)))
        fig2.savefig(
            run_out_dir / "solutions_t{:04d}.png".format(i),
            dpi=300,
            bbox_inches="tight",
        )
        if show_plots:
            plt.show()
            print('------------------------------------------------------')
        else:
            plt.close(fig2)
        
E_u = float(np.sqrt(l2_norm_sq_q(u_ex_dof - uk, num_steps, dt, M, "right")))
E_c = float(np.sqrt(l2_norm_sq_q(c_ex_dof - ck, num_steps, dt, M, "right")))
E_p = float(np.sqrt(l2_norm_sq_q(p_ex_dof - pk, num_steps, dt, M, "left")))

u_ex_norm = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "right")))
c_ex_norm = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "right")))
p_ex_norm = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "left")))

RE_u = E_u / u_ex_norm if u_ex_norm > 0 else np.nan
RE_c = E_c / c_ex_norm if c_ex_norm > 0 else np.nan
RE_p = E_p / p_ex_norm if p_ex_norm > 0 else np.nan

E_u_trapezoidal = float(np.sqrt(l2_norm_sq_q(u_ex_dof - uk, num_steps, dt, M, "trapezoidal")))
E_c_trapezoidal = float(np.sqrt(l2_norm_sq_q(c_ex_dof - ck, num_steps, dt, M, "trapezoidal")))
E_p_trapezoidal = float(np.sqrt(l2_norm_sq_q(p_ex_dof - pk, num_steps, dt, M, "trapezoidal")))

u_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(u_ex_dof, num_steps, dt, M, "trapezoidal")))
c_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(c_ex_dof, num_steps, dt, M, "trapezoidal")))
p_ex_norm_trapezoidal = float(np.sqrt(l2_norm_sq_q(p_ex_dof, num_steps, dt, M, "trapezoidal")))

RE_u_trapezoidal = E_u_trapezoidal / u_ex_norm_trapezoidal if u_ex_norm_trapezoidal > 0 else np.nan
RE_c_trapezoidal = E_c_trapezoidal / c_ex_norm_trapezoidal if c_ex_norm_trapezoidal > 0 else np.nan
RE_p_trapezoidal = E_p_trapezoidal / p_ex_norm_trapezoidal if p_ex_norm_trapezoidal > 0 else np.nan

time_points = np.arange(0, num_steps + 1) * dt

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

plt.figure(figsize=(8, 5))
plt.plot(time_points, abs_errs_u, label='u')
plt.plot(time_points, abs_errs_c, label='c')
plt.plot(time_points, abs_errs_p, label='p')
plt.xlabel('t')
plt.ylabel(r'Absolute $L^2(\Omega)$ error')
plt.yscale('log')
plt.title('Absolute Error Evolution')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(run_out_dir / "absolute_error_evolution.png", dpi=300)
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
np.save(run_out_dir / "step_sizes.npy", np.asarray(step_sizes))
np.save(run_out_dir / "gradient_norms.npy", np.asarray(gradient_norms))
np.save(run_out_dir / "rel_errs_u.npy", np.asarray(rel_errs_u))
np.save(run_out_dir / "rel_errs_c.npy", np.asarray(rel_errs_c))
np.save(run_out_dir / "rel_errs_p.npy", np.asarray(rel_errs_p))
np.save(run_out_dir / "abs_errs_u.npy", np.asarray(abs_errs_u))
np.save(run_out_dir / "abs_errs_c.npy", np.asarray(abs_errs_c))
np.save(run_out_dir / "abs_errs_p.npy", np.asarray(abs_errs_p))
np.save(
    run_out_dir / "errors_rectangle.npy",
    np.asarray([E_u, E_c, E_p, RE_u, RE_c, RE_p]),
)
np.save(
    run_out_dir / "errors_trapezoidal.npy",
    np.asarray(
        [
            E_u_trapezoidal,
            E_c_trapezoidal,
            E_p_trapezoidal,
            RE_u_trapezoidal,
            RE_c_trapezoidal,
            RE_p_trapezoidal,
        ]
    ),
)

summary = {
    "stop_crit": float(stop_crit),
    "pgd_iterations": int(it),
    "peclet_number": peclet_number,
    "armijo_iters": armijo_iters,
    "armijo_min": int(min(armijo_iters)) if armijo_iters else None,
    "armijo_max": int(max(armijo_iters)) if armijo_iters else None,
    "armijo_mean": float(np.mean(armijo_iters)) if armijo_iters else None,
    "armijo_total": int(sum(armijo_iters)) if armijo_iters else None,
    "final_cost": float(cost_fun_k),
    "final_step_size": float(step_sizes[-1]) if step_sizes else None,
    "final_gradient_norm": final_gradient_norm,
    "err_u": E_u,
    "err_c": E_c,
    "err_p": E_p,
    "rel_err_u": float(RE_u),
    "rel_err_c": float(RE_c),
    "rel_err_p": float(RE_p),
    "error_norm_rules": {
        "u": "right",
        "c": "right",
        "p": "left",
        "trapezoidal_saved_separately": True,
    },
    "err_u_trapezoidal": E_u_trapezoidal,
    "err_c_trapezoidal": E_c_trapezoidal,
    "err_p_trapezoidal": E_p_trapezoidal,
    "rel_err_u_trapezoidal": float(RE_u_trapezoidal),
    "rel_err_c_trapezoidal": float(RE_c_trapezoidal),
    "rel_err_p_trapezoidal": float(RE_p_trapezoidal),
}

with open(run_out_dir / "parameters.json", "w") as f:
    json.dump(params, f, indent=2)

with open(run_out_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print('\nThe script has finished running.\n')
print("Saved outputs to {}".format(run_out_dir))
print(
    "SC1 (c): {}\n"
    "PGD iterations: {}\n"
    "dx={}\n".format(stop_crit, it, deltax)
)
print("Armijo iterations per PGD iteration: {}".format(armijo_iters))
if armijo_iters:
    print(
        "Armijo summary: min={}, max={}, mean={:.2f}, total={}".format(
            min(armijo_iters),
            max(armijo_iters),
            np.mean(armijo_iters),
            sum(armijo_iters),
        )
    )
print('dt={}, T={}, beta={}'.format(dt, T, beta))
print("Mesh Peclet number:", peclet_number)
print("\nRelative L2(Q) errors (u: right, c: right, p: left)")
print('u:', RE_u)
print('c:', RE_c)
print('p:', RE_p)
print("\nAbsolute L2(Q) errors (u: right, c: right, p: left)")
print('u:', E_u)
print('c:', E_c)
print('p:', E_p)
print("\nRelative L2(Q) errors (trapezoidal)")
print('u:', RE_u_trapezoidal)
print('c:', RE_c_trapezoidal)
print('p:', RE_p_trapezoidal)
print("\nAbsolute L2(Q) errors (trapezoidal)")
print('u:', E_u_trapezoidal)
print('c:', E_c_trapezoidal)
print('p:', E_p_trapezoidal)
print("Final gradient norm:", final_gradient_norm)
print("Final cost:", cost_fun_k)
