import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
import os

from shared.fenics_utils import reorder_vector_to_dof, reorder_vector_from_dof

def generate_target(out_dir, K, M, M_0bn, deltax, X, Y, a1, a2, nodes, vertextodof, 
                    boundary_nodes_dof, show_plots):
    """
    Generate a target state for Poisson PDECO problem using the Poisson equation
          - grad^2 u = c        in Ω
                   u = 0        on ∂Ω 
    Using the source function
    c = 10*(1 - X**2) * (1 - Y**2) * (X*np.sin(2*np.pi*Y) - Y*np.sin(2*np.pi*X))
    that satisfies c = 0 on ∂Ω 
    """

    def cex_poisson(X,Y): 
        '''
        Function for the source function c in the data-driven problem.
        Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
        '''
        out = 10*(1 - X**2) * (1 - Y**2) * (X*np.sin(2*np.pi*Y) - Y*np.sin(2*np.pi*X))
        return out
           
    # Define and flatten the target state
    source_c = cex_poisson(X,Y).reshape(nodes)
    # Reorder nodes to be compatible with dolfin ordering
    source_c_dof = reorder_vector_to_dof(source_c, 1, nodes, vertextodof)
    # Implement the boundary condition for u
    Rhs_u = M @ source_c_dof
    Rhs_u[boundary_nodes_dof] = 0
    
    #################################### SOLVE ####################################
    # Simply use a sparse solver from scipy
    u_num_dof = spsolve(K, Rhs_u)
    
    # Reorder vector elements back to numpy vertex order 
    u_num = reorder_vector_from_dof(u_num_dof, 1, nodes, vertextodof)
    np.save(os.path.join(out_dir,f"uhat_h{deltax:.3f}.npy"), u_num)
    
    ############################### Plots #########################################
    # Unflatten before plotting
    sqnodes = round(np.sqrt(nodes))
    u_num = u_num.reshape((sqnodes,sqnodes))
    
    if show_plots:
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
    print("Finished creating a target state.")