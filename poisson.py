from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import block_diag, diags, spdiags, vstack, hstack
from scipy.sparse.linalg import spsolve

from helpers import *

# ---------------------------------------------------------------------------
### PDE-constrained optimisation problem for the Poisson equation (Dirichlet BC)
# min_{u,c} 1/2*||u-\hat{u}||^2 + beta/2*||c||^2  (norms in L^2(Ω))
# subject to:
#      - grad^2 u = c        in Ω
#               u = g        on ∂Ω 

# Optimality condition:
#      - grad^2 u = c        in Ω
#               u = g        on ∂Ω 
#  - grad^2 p + u = \hat{u}  in Ω
#               p = 0        on ∂Ω  
# ---------------------------------------------------------------------------

# Set domain parameters
a1 = -1
a2 = 1
deltax = 0.1/2/2
intervals_line = round((a2-a1)/deltax)
beta = 0.1

mesh = UnitSquareMesh(intervals_line,intervals_line) 
V = FunctionSpace(mesh, 'CG', 1)
nodes = V.dim()                 
elems = mesh.num_cells()        
sqnodes = round(np.sqrt(nodes))
u = TrialFunction(V)
v = TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X,Y)

vertextodof = vertex_to_dof_map(V)

# Get node indices that lie on the boundary of the mesh
boundary_nodes = []
for n in range(nodes):
    if n%sqnodes in [0,sqnodes-1] or n<sqnodes or n>=nodes-sqnodes: 
        boundary_nodes.append(n)        
boundary_nodes = np.array(boundary_nodes)

# Mapping to convert boundary node indices to dof indices
vertextodof = vertex_to_dof_map(V)
boundary_nodes_dof = [] 
for i in range(len(boundary_nodes)):
    j = int(vertextodof[boundary_nodes[i]])
    boundary_nodes_dof.append(j) 
    
########### Functions for the exact solution to the PDECO problem #############

def uex_poisson(X,Y): 
    '''
    Function for the true solution for the state variable u.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = 1/(2*np.pi**2)*np.cos(np.pi*X)*np.cos(np.pi*Y) + 1
    # out = 1/(2*np.pi**2)*np.sin(np.pi*X)*np.sin(np.pi*Y) + 1

    return out

def pex_poisson(X,Y): 
    '''
    Function for the true solution for the adjoint variable p.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = beta*np.cos(np.pi*X)*np.cos(np.pi*Y)
    # out = beta*np.sin(np.pi*X)*np.sin(np.pi*Y)

    return out

       
def uhat_poisson(X,Y):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = (2*np.pi**2*beta + 1/(2*np.pi**2))*np.cos(np.pi*X)*np.cos(np.pi*Y) + 1
    # out = (2*np.pi**2*beta + 1/(2*np.pi**2))*np.sin(np.pi*X)*np.sin(np.pi*Y) + 1

    return out
    


###################### Assemble matrics for the solver ########################

## Stiffness matrix (K) 
K = assemble_sparse_lil(dot(grad(u), grad(v)) * dx)
# Enable Dirichlet boundary conditions by modifying the matrix
K[boundary_nodes_dof, :] = 0
K[boundary_nodes_dof, boundary_nodes_dof] = 1

## Mass matrix
M = assemble_sparse_lil(u*v * dx)
# Mass matrix with zero boundary nodes
M_0bn = assemble_sparse_lil(u*v * dx)
M_0bn[boundary_nodes_dof, :] = 0

# Put together the matrix for solving the system
A = vstack([hstack([K, -1/beta*M_0bn]),
           hstack([M_0bn, K])])

## RHS of the adjoint equation
# Define and flatten the target state
u_target = uhat_poisson(X,Y).reshape(nodes)
# Reorder nodes to be comppatible with dolfin ordering
u_target_dof = reorder_vector_to_dof(u_target, nodes, vertextodof)
# u_target_fun = vec_to_function(u_target_dof)
Rhs_p = M @ u_target_dof

# Get the 'prescribed' boundary values from the exact solution
u_ex = uex_poisson(X,Y).reshape(nodes)
u_ex_dof = reorder_vector_to_dof(u_ex, nodes, vertextodof)

# Implement the zero boundary condition for u
Rhs_u = np.zeros(nodes)
Rhs_u[boundary_nodes_dof] = u_ex_dof[boundary_nodes_dof] # g = 1 for this choice of u_ex
# Implement the zero boundary condition for p
Rhs_p[boundary_nodes_dof] = 0
Rhs = np.zeros(2*nodes)
Rhs[:nodes] = Rhs_u
Rhs[nodes:] = Rhs_p

# # Define Dirichlet boundary conditions based on the desired state
# u_BC = vec_to_function(u_target_dof, V)
# bc = DirichletBC(V, u_BC, boundary)

#################################### SOLVE ####################################
# Simply use a sparse solver from scipy
sol = spsolve(A, Rhs)
u_num_dof = sol[:nodes]
p_num_dof = sol[nodes:]

#################### Calculate error with exact solution ######################
# Reorder vector elements back to numpy vertex order 
u_num = reorder_vector_from_dof_time(u_num_dof, 1, nodes, vertextodof)
p_num = reorder_vector_from_dof_time(p_num_dof, 1, nodes, vertextodof)

# Get exact solution and flatten        
u_ex = uex_poisson(X,Y).reshape(nodes)
p_ex = pex_poisson(X,Y).reshape(nodes)

# Calculate relative error to exact solution
RE_u = np.linalg.norm(u_ex-u_num) / np.linalg.norm(u_ex)
RE_p = np.linalg.norm(p_ex-p_num) / np.linalg.norm(p_ex)


############################### Plots #########################################
# Unflatten before plotting
u_num = u_num.reshape((sqnodes,sqnodes))
u_ex = u_ex.reshape((sqnodes,sqnodes))
p_num = p_num.reshape((sqnodes,sqnodes))
p_ex = p_ex.reshape((sqnodes,sqnodes))

# Unite colorbar bounds
min_u = min(np.amin(u_num),np.amin(u_ex))
max_u = max(np.amax(u_num),np.amax(u_ex))

min_p = min(np.amin(p_num),np.amin(p_ex))
max_p = max(np.amax(p_num),np.amax(p_ex))

fig = plt.figure(figsize=(12,12))
    
ax = plt.subplot(3,2,1)
im1 = plt.imshow(u_ex, cmap='coolwarm', vmin=min_u, vmax = max_u)
fig.colorbar(im1)
plt.title('Exact solution $u$')
    
ax = plt.subplot(3,2,2)
im2 = plt.imshow(u_num, cmap='coolwarm', vmin=min_u, vmax = max_u)
fig.colorbar(im2)
plt.title('Numerical solution $u$')

ax = plt.subplot(3,2,3)
im3 = plt.imshow(p_ex, cmap='coolwarm', vmin=min_p, vmax = max_p)
fig.colorbar(im3)
plt.title('Exact solution $p$')
    
ax = plt.subplot(3,2,4)
im4 = plt.imshow(p_num, cmap='coolwarm', vmin=min_p, vmax = max_p)
fig.colorbar(im4)
plt.title('Numerical solution $p$')

ax = plt.subplot(3,2,5)
im5 = plt.imshow(1/beta*p_ex, cmap='coolwarm', vmin=1/beta*min_p, vmax = 1/beta*max_p)
fig.colorbar(im5)
plt.title('Exact solution $c$')
    
ax = plt.subplot(3,2,6)
im6 = plt.imshow(1/beta*p_num, cmap='coolwarm', vmin=1/beta*min_p, vmax = 1/beta*max_p)
fig.colorbar(im6)
plt.title('Numerical solution $c$')



plt.tight_layout()
plt.show()

plt.imshow(u_ex-u_num,origin='lower', cmap='coolwarm', extent =[a1,a2,a1,a2])
plt.colorbar()
plt.show()

print(f'Rel. error for u: {RE_u}')
print(f'Rel. error for p: {RE_p}')



