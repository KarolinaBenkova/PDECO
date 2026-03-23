import dolfin as df 
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from pathlib import Path

from shared.assembly import assemble_sparse_lil, assemble_sparse
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from fct.algorithm import row_lump, fct_solve, find_node_neighbours

# ----------------------------------------------------------------------------
# Script to solve the advection equation with solid body rotation
# ----------------------------------------------------------------------------
###Flux-corrected transport method for the advection equation
#   du/dt - Du*grad^2(u) + w \dot grad(u)) = 0        in Ωx[0,T]
#                           dot(grad u, n) = 0        on ∂Ωx[0,T]
#                                    du/dn = 0        on ∂Ωx[0,T]
#                                     u(0) = u0(x)    in Ω

#w = velocity/wind vector with the following properties:
#                                  div (w) = 0        in Ωx[0,T]
#                                 w \dot n = 0        on ∂Ωx[0,T]
# Choose w = omega*(-x2, x1) for rotation 
# ----------------------------------------------------------------------------

# Set the working directory to be ../PDECO/scripts/ (cd here first)
script_dir = Path.cwd()
out_dir = script_dir.parent / "outputs" / "example1_cylinder_rotation"
out_dir.mkdir(parents=True, exist_ok=True)

# Set domain parameters
a1 = -1
a2 = 1
deltax = 0.1/2/2
intervals_line = round((a2-a1)/deltax)

# Time discretization parameters
T = 0.1
dt = 0.001
num_steps = round(T/dt)

# Equation parameters
slit_width = 0.05
Du = 0              # Diffusion coefficient, zero for pure advection
# om = np.pi/40 # Rotation speed: if om = np.pi/10 & dt=0.1, at T=2 the body rotates into starting position
om = 2*np.pi / num_steps

# Assuming a square grid throughout
mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line)
V = df.FunctionSpace(mesh, 'CG', 1)
nodes = V.dim()    
sqnodes = round(np.sqrt(nodes))
u = df.TrialFunction(V)
v = df.TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X,Y)

vertextodof = df.vertex_to_dof_map(V)

# mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertextodof)

########### Functions that define the equation example ########################

def u_init(X, Y, slit_width):
    '''
    Initial condition at t = 0: cylinder with a slit
    Inputs: 
        X,Y = a mesh grid, i.e. two square 2D arrays with the same dimensions
        slit_width = width of the slit used in the cylinder
    
    '''
    out = np.zeros(X.shape)
    R = np.sqrt(X**2 + (Y-1/3)**2)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            if R[i,j] < 1/3 and (abs(X[i,j]) > slit_width or Y[i,j] > 0.5):
                out[i,j] = 1
            else:
                out[i,j] = 0
    return out

def velocity(X, Y):
    vec_field_expr = df.Expression(('-x[1]','x[0]'), degree=4)
    return 1/om*vec_field_expr

vec_field = velocity(X,Y)

################# Assemble matrices/vectors for the solver ####################

# Stiffness matrix
K = assemble_sparse(df.dot(df.grad(u), df.grad(v)) * df.dx)

# Mass matrix
M = assemble_sparse_lil(u * v * df.dx)
# Row-lumped mass matrix
M_L = row_lump(M,nodes)
M_diag = M.diagonal()
M_L_diag = M_L.diagonal()

# Advection matrix
A = assemble_sparse(df.dot(vec_field, df.grad(v))*u * df.dx)

## System matrix for the state equation (stationary)
A_u = A - Du * K

# Form the initial condition, reorder as vector to dof order
u0 = u_init(X, Y, slit_width).reshape(nodes)
u0_dof= reorder_vector_to_dof(u0, 1, nodes, vertextodof)

# Prepare solution vector by inserting initial condition
vec_length = (num_steps + 1)*nodes # include zero and final time
u_sol = np.zeros(vec_length)
u_sol[:nodes] = u0_dof

# Define the right-hand side vector
u_rhs = np.zeros(nodes)

# ****************************** SOLVE ***************************************

print(f'Solving with dx={deltax}, {dt=}, {T=}')
t = 0
for i in range(1, num_steps + 1):    # solve for u_sol(t_{n+1})
    t += dt
    print('t = ', round(t, 4))

    # Vector positions to update
    start = i * nodes
    end = (i + 1) * nodes
    
    # Get previous time step solution, each solution is of length 'nodes'
    u_sol_n = u_sol[start - nodes : start]
    
    ### Solve without using FCT
    # u_sol[start:end] = spsolve(M - dt*A_u, M @ u_sol_n)
    
    ### Low-order solution
    # D = artificial_diffusion_mat(A_u)
    # Mat_u_Low = M_L - dt * (A_u + D)
    # Rhs_u_Low = M_L @ u_sol_n
    # u_sol[start:end] = spsolve(Mat_u_Low, Rhs_u_Low)
    
    ### Solve using FCT
    
    u_sol[start:end] = fct_solve(A_u, u_rhs, u_sol_n, dt, nodes, M, M_L, dof_neighbors)
    filename_start = 'solid_body_rotation_drift_wideslit/solidbody_t'

    # u_sol[start : end].tofile(filename_start + '{t:.3f}_u.csv', sep = ',')
    
    u_sol_re = reorder_vector_from_dof(u_sol[start:end], 1, nodes, vertextodof)

    plt.imshow(u_sol_re.reshape((sqnodes,sqnodes)))
    plt.colorbar()
    plt.title(f'Computed state $u$ at t = {round(t,5)}')
    plt.show()
        
###############################################################################    
# Mapping to order the solution vectors based on vertex indices
u_sol_re = reorder_vector_from_dof(u_sol, num_steps + 1, nodes, vertextodof)

# min_u = min(np.amin(u_sol), np.amin(u_init(X, Y, slit_width)))
# max_u = max(np.amax(u_sol), np.amax(u_init(X,Y, slit_width)))

# for i in range(num_steps):
#     startU = (i+1) * nodes
#     endU = (i+2) * nodes
#     tU = (i+1) * dt
    
#     u_re = u_sol_re[startU : endU].reshape((sqnodes,sqnodes))
#     # filename_start = 'solid_body_rotation_drift/solidbody_t'
#     # filename_start = 'solid_body_rotation_drift_wideslit/solidbody_t'
#     # u_sol[startU : endU].tofile(filename_start + str(tU) + '_u.csv', sep = ',')

#     if show_plots is True and i%20 == 0:
#         fig2 = plt.figure(figsize = (10,5))
#         fig2.tight_layout(pad = 3.0)
#         ax2 = plt.subplot(1,2,1)
#         im1 = plt.imshow(u0.reshape((sqnodes,sqnodes)), extent =[a1,a2,a1,a2]) #, vmin = min_u, vmax = max_u,
#         fig2.colorbar(im1)
#         plt.title(f'Exact solution $u$ at t = {round(tU,5)}')
#         ax2 = plt.subplot(1,2,2)
#         im2 = plt.imshow(u_re, extent =[a1,a2,a1,a2]) #, vmin = min_u, vmax = max_u,
#         fig2.colorbar(im2)
#         plt.title(f'Computed state $u$ at t = {round(tU,5)}')
#         plt.show()
        
#         # filename = f'solid_body_rotation_drift/plot_{i:03}.png'  # e.g., plot_001.png, plot_002.png, etc.
#         # plt.savefig(filename)
#         # plt.close()
        
#     print('------------------------------------------------------')

u_re_T = u_sol_re[num_steps * nodes :]

E_u = np.linalg.norm(u0_dof- u_re_T)
RE_u = E_u / np.linalg.norm(u0_dof)
WE_u = deltax * E_u

print(f'{dt=}, {deltax=}, {T=}, {om=}')
# print('Relative errors')
# print('u:', RE_u)
# print('Weighted errors')
# print('u:', WE_u)
# print(RE_u ,  ',', WE_u)


