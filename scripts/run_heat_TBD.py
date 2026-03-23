from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import block_diag, diags, spdiags, vstack, hstack, csr_matrix
from scipy.sparse.linalg import spsolve
import os

from helpers import *

# ---------------------------------------------------------------------------
### PDE-constrained optimisation problem for the heat equation (Neumann BC)
# min_{u,c} 1/2*||u-\hat{u}||^2 + beta/2*||c||^2  (norms in L^2(Ω))
# subject to:
#  u_t - grad^2 u = c        in Ω
#               u = g        on ∂Ω 

# Optimality condition:
#      u_t - grad^2 u = c        in Ω
#                   u = g        on ∂Ω 
#  -p_t - grad^2 p + u = \hat{u}  in Ω
#                   p = 0        on ∂Ω  
# ---------------------------------------------------------------------------

out_dir = "vignette2_heat"
os.makedirs(out_dir, exist_ok=True)

# Set domain parameters
a1 = 0
a2 = 1
deltax = 0.1/2/2
intervals_line = round((a2-a1)/deltax)

# Regularization parameter
beta = 0.001

# Time discretization parameters
t0 = 0
T = 0.1
dt = 0.01
num_steps = round((T-t0)/dt)

# Assuming a square grid throughout
mesh = RectangleMesh(Point(a1, a1), Point(a2, a2), intervals_line, intervals_line)
V = FunctionSpace(mesh, 'CG', 1)
nodes = V.dim()                 
sqnodes = round(np.sqrt(nodes))
u = TrialFunction(V)
p = TrialFunction(V)
v1 = TestFunction(V)
v2 = TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X,Y)

# Get node indices that lie on the boundary of the mesh
boundary_nodes = []
for n in range(nodes):
    if n%sqnodes in [0,sqnodes-1] or n<sqnodes or n>=nodes-sqnodes: 
        boundary_nodes.append(n)        
boundary_nodes = np.array(boundary_nodes)

# Mapping to convert vertex indices to dof indices
vertextodof = vertex_to_dof_map(V)
# Mapping to convert boundary node indices to dof indices
boundary_nodes_dof = [] 
for i in range(len(boundary_nodes)):
    j = int(vertextodof[boundary_nodes[i]])
    boundary_nodes_dof.append(j)




########### Functions for the exact solution to the PDECO problem #############

def uex(t,X,Y): 
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions), time
    '''
    out = np.exp(t)*np.cos(X*np.pi)*np.cos(Y*np.pi)
    return out

def pex(t,X,Y): 
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions), time
    '''
    out = beta*(np.exp(t)-np.exp(T))*2*np.pi**2*np.cos(X*np.pi)*np.cos(Y*np.pi)                        
                      
    return out

# Source function as Expression
f = Expression(
    '(exp(tm) + exp(T)*2*pow(pi,2)) *cos(pi*x[0])*cos(pi*x[1])', 
    tm = 0, T=T, degree = 4) 
g = Expression(
    'beta*2*pow(pi,2)* ((exp(tm)-exp(T))*2*pow(pi,2) - exp(tm)) *cos(pi*x[0])*cos(pi*x[1])', 
    tm = 0, T = T, beta = beta, degree = 4) 

u_ex = Expression(
    'exp(tm)*cos(pi*x[0])*cos(pi*x[1])', 
    tm = 0, degree = 4)
p_ex = Expression(
    'beta*(exp(tm)-exp(T))*2*pow(pi,2)*cos(pi*x[0])*cos(pi*x[1])', 
    tm = 0, T = T, beta = beta, degree = 4)


##################### Assemble matrices for the solver ########################

## Stiffness matrix (K) 
K = assemble_sparse_lil(dot(grad(u), grad(v)) * dx)

## Mass matrix
M = assemble_sparse_lil(u*v * dx)

Block11diag = []
Block12diag = []
for i in range(num_steps):
    Block11diag.append(dt/beta*M)
    Block12diag.append(M + dt*K)

Block11 = block_diag(Block11diag)
Block12 = block_diag(Block12diag)
Block21 = block_diag(Block12diag)


subdiag_blocks = []
Z_top = np.zeros((nodes,num_steps*nodes))
Z_side = np.zeros(((num_steps-1)*nodes,nodes))
for i in range(num_steps-1):
    subdiag_blocks.append(-M)
subdiag_submatrix = block_diag(subdiag_blocks)
subdiag = vstack([Z_top,hstack([subdiag_submatrix, Z_side])])
supdiag = vstack([hstack([Z_side,subdiag_submatrix]), Z_top])    
Block12 += subdiag
Block21 += supdiag

Z_top = np.zeros(((num_steps-1)*nodes,num_steps*nodes))
Z_side = np.zeros((nodes, (num_steps-1)*nodes))
Block22 = vstack([Z_top, hstack([Z_side, -(M+dt*K)])])

# System matrix
C = vstack([hstack([Block11,Block12]), hstack([Block21,Block22])])

# -----------------------------------------------------------------------------

# Vectors
# IC as vector 
u0 = uex(0,X,Y).reshape(nodes)
uhat = uex(T,X,Y).reshape(nodes)
# Mapping to get u0 in the dof order
u0_dof = np.zeros(nodes)
uhat_dof = np.zeros(nodes)
for i in range(nodes):
    j = int(vertextodof[i])
    u0_dof[j] = u0[i]
    uhat_dof[j] = uhat[i]
u0_fun = Function(V)
u0_fun.vector().set_local(u0_dof)

uhat_fun = Function(V)
uhat_fun.vector().set_local(uhat_dof)
## Create RHS array
RHS_vec = np.zeros(2*num_steps*nodes)
for i in range(1,num_steps+1):
    start = (i-1)*nodes
    end = i*nodes
    shift = num_steps*nodes
    
    f.tm = i*dt
    g.tm = i*dt
    if i==1:
        r1 = dt*f*v1*dx + u0_fun*v1*dx
    else:
        r1 = dt*f*v1*dx
    R1 = assemble(r1)
    R1 = np.asarray(R1)
    
    if i==num_steps:
        R2 = -(M+dt*K)*uhat_dof
    else:
        r2 = dt*g*v1*dx
        R2 = assemble(r2)
        R2 = -np.asarray(R2)
    RHS_vec[start:end] = R1
    RHS_vec[shift+start:shift+end] = R2


# ****************************** SOLVE ***************************************
# Solve for the coefficients
sol = spsolve(C, RHS_vec)
p_sol = sol[:num_steps*nodes]
p_sol = -p_sol # we solved for -p
y_sol = sol[num_steps*nodes:]
# ****************************************************************************
  
# Mapping to order the solution vector based on vertex indices
y_sol_re = np.zeros(num_steps * nodes)
p_sol_re = np.zeros(num_steps * nodes)
for n in range(num_steps):
    temp1 = y_sol[n*nodes:(n+1)*nodes]
    temp2 = p_sol[n*nodes:(n+1)*nodes]
    for i in range(nodes):
        j = int(vertextodof[i])
        y_sol_re[n*nodes + i] = temp1[j]
        p_sol_re[n*nodes + i] = temp2[j]
# find magnitude limits
uexv = np.zeros(num_steps*nodes)
pexv = np.zeros(num_steps*nodes)
for i in range(1,num_steps+1):
    start = (i-1)*nodes
    end = i*nodes
    uexv[start:end] = uex(i*dt,X,Y).reshape(nodes)
    pexv[start:end] = pex(i*dt,X,Y).reshape(nodes)

min_y = min(np.amin(y_sol_re),np.amin(uexv))
max_y = max(np.amax(y_sol_re),np.amax(uexv))
min_u = 1/beta*min(np.amin(p_sol_re),np.amin(pexv))
max_u = 1/beta*max(np.amax(p_sol_re),np.amax(pexv))
rel_errs_y = []
rel_errs_c = []
for i in range(num_steps):
    t = (i+1)*dt
    # uext = uex(t,X,Y).reshape((sqnodes,sqnodes))
    # cext = 1/beta*pex(t,X,Y).reshape((sqnodes,sqnodes))
    uext = uex(T,X,Y).reshape((sqnodes,sqnodes))
    cext = 1/beta*pex(T,X,Y).reshape((sqnodes,sqnodes))
    
    ynum = y_sol_re[i*nodes:(i+1)*nodes].reshape((sqnodes,sqnodes))
    cnum = 1/beta*p_sol_re[i*nodes:(i+1)*nodes].reshape((sqnodes,sqnodes))

    rel_err_u = np.linalg.norm(uext-unum) #/ np.linalg.norm(uext)
    rel_err_c = np.linalg.norm(cext-cnum) #/ np.linalg.norm(uext)
    rel_errs_u.append(rel_err_u)
    rel_errs_c.append(rel_err_c)
    
    fig = plt.figure(figsize=(10,8))
    
    ax = plt.subplot(2,2,1)
    im1 = plt.imshow(uext, cmap='coolwarm', vmin=min_y, vmax = max_y)
    fig.colorbar(im1)
    plt.title(f'Exact solution $u$ at t={round(t0+(i+1)*dt,4)}')
    
    ax = plt.subplot(2,2,2)
    im2 = plt.imshow(unum, cmap='coolwarm', vmin=min_y, vmax = max_y)
    fig.colorbar(im2)
    plt.title(f'Numerical solution $u$ at t={round(t0+(i+1)*dt,4)}')
    
    ax = plt.subplot(2,2,3)
    im1 = plt.imshow(cext, cmap='coolwarm', vmin=min_u, vmax = max_u)
    fig.colorbar(im1)
    plt.title(f'Exact solution $c$ at t={round(t0+(i+1)*dt,4)}')
    
    ax = plt.subplot(2,2,4)
    im2 = plt.imshow(cnum, cmap='coolwarm', vmin=min_u, vmax = max_u)
    fig.colorbar(im2)
    plt.title(f'Numerical solution $c$ at t={round(t0+(i+1)*dt,4)}')
    
    plt.show()
    
    print('\nt = ', round(i*dt,4))
    print('u: 2-norm of the error: ', rel_err_u)
    print('c: 2-norm of the error: ', rel_err_c)
    print('-----------------------------------------------')

print('u:Max relative error over time: ', max(rel_errs_u))
plt.plot(rel_errs_y)
plt.title(f'u:Relative error evolution, T={T}, dt={round(dt,4)}, dx={deltax}')
plt.show()

print('c:Max relative error over time: ', max(rel_errs_c))
plt.plot(rel_errs_u)
plt.title(f'c:Relative error evolution, T={T}, dt={round(dt,4)}, dx={deltax}')
plt.show()