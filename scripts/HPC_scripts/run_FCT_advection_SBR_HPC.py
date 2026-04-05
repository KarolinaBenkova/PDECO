import dolfin as df
import numpy as np
from scipy.sparse.linalg import spsolve
from pathlib import Path
from scipy.sparse import csr_matrix

from shared.assembly import assemble_sparse_lil, assemble_sparse
from shared.fenics_utils import reorder_vector_from_dof, reorder_vector_to_dof
from fct.algorithm import (
    artificial_diffusion_mat,
    row_lump,
    fct_solve,
    find_node_neighbours,
)
from advection.initial_conditions import u_init

# ----------------------------------------------------------------------------
# Script to solve the advection equation with solid body rotation
# ----------------------------------------------------------------------------
# Flux-corrected transport method for the advection equation
#   du/dt - Du*grad^2(u) + w \dot grad(u)) = 0        in Ωx[0,T]
#                           dot(grad u, n) = 0        on ∂Ωx[0,T]
#                                    du/dn = 0        on ∂Ωx[0,T]
#                                     u(0) = u0(x)    in Ω
#
# w = velocity/wind vector with the following properties:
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
deltax = 0.1 / 2 / 2 / 2
intervals_line = round((a2 - a1) / deltax)

# Time discretization parameters
T = 10*dt #1
dt = 0.001
num_steps = round(T / dt)
plot_step = num_steps

# Equation parameters
slit_width = 0.05
om = np.pi

# Assuming a square grid throughout
mesh = df.RectangleMesh(df.Point(a1, a1), df.Point(a2, a2), intervals_line, intervals_line)
V = df.FunctionSpace(mesh, "CG", 1)
nodes = V.dim()
sqnodes = int(round(np.sqrt(nodes)))
u = df.TrialFunction(V)
v = df.TestFunction(V)

X = np.arange(a1, a2 + deltax, deltax)
Y = np.arange(a1, a2 + deltax, deltax)
X, Y = np.meshgrid(X, Y)

vertextodof = df.vertex_to_dof_map(V)

mesh.init(0, 1)
dof_neighbors = find_node_neighbours(mesh, nodes, vertextodof)


def velocity(X, Y):
    vec_field_expr = df.Expression(("-x[1]", "x[0]"), degree=4)
    return om * vec_field_expr


def rotation_angle(t):
    return om * t


def rotate_to_initial_frame(X, Y, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    X0 = cos_theta * X + sin_theta * Y
    Y0 = -sin_theta * X + cos_theta * Y
    return X0, Y0


def exact_rotated_profile(X, Y, slit_width, theta):
    X0, Y0 = rotate_to_initial_frame(X, Y, theta)
    return u_init(X0, Y0, slit_width)


def save_output_arrays(out_dir, exact_re, u_no_fct_re, u_low_order_re, u_fct_re,
                       X, Y, a1, a2, deltax, dt, T, plot_time, theta,
                       slit_width, om):
    print("saving outputs to ", out_dir)
    np.save(out_dir / "exact_re.npy", exact_re)
    np.save(out_dir / "u_no_fct_re.npy", u_no_fct_re)
    np.save(out_dir / "u_low_order_re.npy", u_low_order_re)
    np.save(out_dir / "u_fct_re.npy", u_fct_re)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "Y.npy", Y)

    metadata = {
        "a1": a1,
        "a2": a2,
        "deltax": deltax,
        "dt": dt,
        "T": T,
        "plot_time": plot_time,
        "theta": theta,
        "slit_width": slit_width,
        "om": om,
    }
    np.save(out_dir / "plot_metadata.npy", metadata, allow_pickle=True)


vec_field = velocity(X, Y)

################# Assemble matrices/vectors for the solver ####################

# Mass matrix
M = assemble_sparse_lil(u * v * df.dx)
M_L = row_lump(M, nodes)

# Advection matrix
A = assemble_sparse(df.dot(vec_field, df.grad(v)) * u * df.dx)
A_adv = -A
A_dif = csr_matrix(A.shape)
A = A_dif + A_adv

# Low-order matrix for solution with artificial diffusion only
D = artificial_diffusion_mat(-A_adv)
Mat_u_Low = M_L + dt * (A - D)

# Form the initial condition, reorder as vector to dof order
u0 = u_init(X, Y, slit_width).reshape(nodes)
u0_dof = reorder_vector_to_dof(u0, 1, nodes, vertextodof)

# Prepare solution vectors by inserting the initial condition
vec_length = (num_steps + 1) * nodes
u_no_fct = np.zeros(vec_length)
u_low_order = np.zeros(vec_length)
u_fct = np.zeros(vec_length)
u_no_fct[:nodes] = u0_dof
u_low_order[:nodes] = u0_dof
u_fct[:nodes] = u0_dof

# Define the right-hand side vector
u_rhs = np.zeros(nodes)

############################## Solve #########################################

print("Solving with dx={}, dt={}, T={}".format(deltax, dt, T))
t = 0
for i in range(1, num_steps + 1):
    t += dt
    print("t = ", round(t, 4))

    start = i * nodes
    end = (i + 1) * nodes

    u_no_fct_n = u_no_fct[start - nodes:start]
    u_low_order_n = u_low_order[start - nodes:start]
    u_fct_n = u_fct[start - nodes:start]

    # Solve with backward Euler and no FCT.
    u_no_fct[start:end] = spsolve(M + dt * A, M @ u_no_fct_n)

    # Solve with artificial diffusion only.
    rhs_u_low = M_L @ u_low_order_n + dt * u_rhs
    u_low_order[start:end] = spsolve(Mat_u_Low, rhs_u_low)

    # Solve using FCT with the same operator convention as above.
    u_fct[start:end] = fct_solve(
        A_dif, A_adv, u_rhs, u_fct_n, dt, nodes, M, M_L, dof_neighbors
    )
    

###############################################################################
# Build the comparison figure at the selected time step.
plot_time = plot_step * dt
theta = rotation_angle(plot_time)
exact_re = exact_rotated_profile(X, Y, slit_width, theta)

start_plot = plot_step * nodes
end_plot = (plot_step + 1) * nodes
u_no_fct_re = reorder_vector_from_dof(
    u_no_fct[start_plot:end_plot], 1, nodes, vertextodof
).reshape((sqnodes, sqnodes))
u_low_order_re = reorder_vector_from_dof(
    u_low_order[start_plot:end_plot], 1, nodes, vertextodof
).reshape((sqnodes, sqnodes))
u_fct_re = reorder_vector_from_dof(
    u_fct[start_plot:end_plot], 1, nodes, vertextodof
).reshape((sqnodes, sqnodes))

initial_re = exact_rotated_profile(X, Y, slit_width, 0)
save_output_arrays(
    out_dir,
    exact_re,
    u_no_fct_re,
    u_low_order_re,
    u_fct_re,
    X,
    Y,
    a1,
    a2,
    deltax,
    dt,
    T,
    plot_time,
    theta,
    slit_width,
    om,
)
np.save(out_dir / "initial_re.npy", initial_re)

exact_dof = reorder_vector_to_dof(exact_re.reshape(nodes), 1, nodes, vertextodof)
u_no_fct_T = u_no_fct[start_plot:end_plot]
u_low_order_T = u_low_order[start_plot:end_plot]
u_fct_T = u_fct[start_plot:end_plot]

E_no_fct = np.linalg.norm(exact_dof - u_no_fct_T)
RE_no_fct = E_no_fct / np.linalg.norm(exact_dof)
WE_no_fct = deltax * E_no_fct

E_low_order = np.linalg.norm(exact_dof - u_low_order_T)
RE_low_order = E_low_order / np.linalg.norm(exact_dof)
WE_low_order = deltax * E_low_order

E_fct = np.linalg.norm(exact_dof - u_fct_T)
RE_fct = E_fct / np.linalg.norm(exact_dof)
WE_fct = deltax * E_fct

print("dt={}, deltax={}, T={}, om={}".format(dt, deltax, T, om))
print("Saved output arrays to {}".format(out_dir))
print("Errors against rotated exact profile:")
print(
    "Backward Euler: E={}, RE={}, WE={}".format(
        E_no_fct, RE_no_fct, WE_no_fct
    )
)
print(
    "Artificial diffusion only: E={}, RE={}, WE={}".format(
        E_low_order, RE_low_order, WE_low_order
    )
)
print("FCT: E={}, RE={}, WE={}".format(E_fct, RE_fct, WE_fct))
