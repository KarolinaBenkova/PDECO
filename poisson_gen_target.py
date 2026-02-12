from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import block_diag, diags, spdiags, vstack, hstack
from scipy.sparse.linalg import spsolve
from matplotlib.colors import TwoSlopeNorm
import os

from helpers import *

# ---------------------------------------------------------------------------
# Generate a target state for Poisson PDECO problem using the Poisson equation
#      - grad^2 u = c        in Ω
#               u = 0        on ∂Ω 

# use the source function
# c = 10*(1 - X**2) * (1 - Y**2) * (X*np.sin(2*np.pi*Y) - Y*np.sin(2*np.pi*X))
# that satisfies c = 0 on ∂Ω 
# ---------------------------------------------------------------------------

out_dir = "vignette1_poisson"
os.makedirs(out_dir, exist_ok=True)

# Set domain parameters
a1 = -1
a2 = 1
deltax = 0.1/2/2
intervals_line = round((a2-a1)/deltax)

# Assuming a square grid throughout
mesh = RectangleMesh(Point(a1, a1), Point(a2, a2), intervals_line, intervals_line)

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
    
########### Define the parameter to be identified in Poisson PDECO #############
def cex_poisson(X,Y): 
    '''
    Function for the source function c in the data-driven problem.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = 10*(1 - X**2) * (1 - Y**2) * (X*np.sin(2*np.pi*Y) - Y*np.sin(2*np.pi*X))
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


## RHS of the adjoint equation
# Define and flatten the target state
source_c = cex_poisson(X,Y).reshape(nodes)
# Reorder nodes to be comppatible with dolfin ordering
source_c_dof = reorder_vector_to_dof(source_c, nodes, vertextodof)
# Implement the boundary condition for u
Rhs_u = M @ source_c_dof
Rhs_u[boundary_nodes_dof] = 0

#################################### SOLVE ####################################
# Simply use a sparse solver from scipy
u_num_dof = spsolve(K, Rhs_u)

# Reorder vector elements back to numpy vertex order 
u_num = reorder_vector_from_dof_time(u_num_dof, 1, nodes, vertextodof)
np.save(os.path.join(out_dir,f"uhat_h{deltax:.3f}.npy"), u_num)

############################### Plots #########################################
# Unflatten before plotting
u_num = u_num.reshape((sqnodes,sqnodes))

# Colorbar bounds
extent = [a1, a2, a1, a2]
ticks = [-1, -0.5, 0, 0.5, 1]

fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)

im = ax.imshow(
    u_num,
    cmap="Greys",          # good for u in [0.8, 1.2]
    origin="lower",
    extent=extent,
    vmin=np.min(u_num),
    vmax=np.max(u_num),
)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(r"$u$")

ax.set_title(r"Numerical state $u$", fontsize=12)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_aspect("equal")

ax.set_xticks(ticks)
ax.set_yticks(ticks)

plt.show()




source_c = source_c.reshape((sqnodes, sqnodes)) 

fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)

im = ax.imshow(
    source_c,
    cmap="Greys",          # good for u in [0.8, 1.2]
    origin="lower",
    extent=extent,
    vmin=np.min(source_c),
    vmax=np.max(source_c),
)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(r"$u$")

ax.set_title(r"Source $c$", fontsize=12)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_aspect("equal")

ax.set_xticks(ticks)
ax.set_yticks(ticks)

plt.show()
