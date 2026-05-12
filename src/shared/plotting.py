import numpy as np
import matplotlib.pyplot as plt

# def plot_two_var_solution(uk, vk, pk, qk, ck, uhat_re, vhat_re, T_data, it,
#                           nodes, num_steps, dt, out_folder, vertex_to_dof, optim,
#                           step_freq=20):
#     """
#     Produces plots of the computed state variables, adjoint variables, and control variable.
#     Parameters
#     ----------
#     uk : numpy.ndarray 
#         The first state variable in dof ordering.
#     vk : numpy.ndarray
#         The second state variable in dof ordering.
#     pk : numpy.ndarray
#         The first adjoint variable in dof ordering.
#     qk : numpy.ndarray
#         The second adjoint variable in dof ordering.
#     ck : numpy.ndarray
#         The control variable in dof ordering.
#     uhat_re : numpy.ndarray
#         The desired target state for u at the final time T in vertex ordering
#     vhat_re : numpy.ndarray
#         The desired target state for v at the final time T in vertex ordering.
#     T_data : float
#         Final time of the simulation.
#     it : int
#         Current iteration number.
#     nodes : int
#         Number of nodes in the mesh.
#     num_steps : int
#         Number of time steps.
#     dt : float
#         Time step size.
#     out_folder : str
#         Output folder for saving plots.
#     vertex_to_dof : numpy.ndarray
#         Mapping from vertex indices to DoF indices.
#     optim : str ["alltime","finaltime"]
#         Optimization type.
#     step_freq : int, default 20
#         Frequency of steps to plot.
    
#     Returns
#     -------
#     None
#         The function saves the plots to the specified folder and does not return any value.

#     """
#     valid_options = ["alltime", "finaltime"]
#     if optim not in valid_options:
#         raise ValueError(f"Invalid value for 'optim': '{optim}'. Must be one of {valid_options}.")
    
#     sqnodes = round(np.sqrt(nodes))
#     uk_re = reorder_vector_from_dof(uk, num_steps + 1, nodes, vertex_to_dof)
#     vk_re = reorder_vector_from_dof(vk, num_steps + 1, nodes, vertex_to_dof)
#     ck_re = reorder_vector_from_dof(ck, num_steps + 1, nodes, vertex_to_dof)
#     pk_re = reorder_vector_from_dof(pk, num_steps + 1, nodes, vertex_to_dof)
#     qk_re = reorder_vector_from_dof(qk, num_steps + 1, nodes, vertex_to_dof)
    
#     for i in range(num_steps):
#         startP = i * nodes
#         endP = (i+1) * nodes
#         tP = i * dt
        
#         startU = (i+1) * nodes
#         endU = (i+2) * nodes
#         tU = (i+1) * dt
        
#         u_re = uk_re[startU : endU].reshape((sqnodes,sqnodes))
#         v_re = vk_re[startU : endU].reshape((sqnodes,sqnodes))
#         c_re = ck_re[startP : endP].reshape((sqnodes,sqnodes))
#         p_re = pk_re[startP : endP].reshape((sqnodes,sqnodes))
#         q_re = qk_re[startP : endP].reshape((sqnodes,sqnodes))
        
#         if optim == "alltime":
#             uhat_t_re = uhat_re[startU : endU].reshape((sqnodes,sqnodes))
#             vhat_t_re = vhat_re[startU : endU].reshape((sqnodes,sqnodes))
#         else:
#             uhat_t_re = uhat_re
#             vhat_t_re = vhat_re
            
#         if i % step_freq == 0 or i == num_steps-1:
            
#             fig = plt.figure(figsize=(20, 10))

#             ax = fig.add_subplot(2, 4, 1)
#             im1 = ax.imshow(uhat_t_re)
#             cb1 = fig.colorbar(im1, ax=ax)
#             if optim == "alltime":
#                 ax.set_title(f"{it=}, Desired state for $u$ at t={round(tU, 5)}")
#             else:
#                 ax.set_title(f"{it=}, Desired state for $u$ at t={T_data}")
        
#             ax = fig.add_subplot(2, 4, 2)
#             im2 = ax.imshow(u_re)
#             cb2 = fig.colorbar(im2, ax=ax)
#             ax.set_title(f"Computed state $u$ at t={round(tU, 5)}")
        
#             ax = fig.add_subplot(2, 4, 3)
#             im3 = ax.imshow(p_re)
#             cb3 = fig.colorbar(im3, ax=ax)
#             ax.set_title(f"Computed adjoint $p$ at t={round(tP, 5)}")
        
#             ax = fig.add_subplot(2, 4, 4)
#             im4 = ax.imshow(c_re)
#             cb4 = fig.colorbar(im4, ax=ax)
#             ax.set_title(f"Computed control $c$ at t={round(tP, 5)}")
            
#             ax = fig.add_subplot(2, 4, 5)
#             im5 = ax.imshow(vhat_t_re)
#             cb5 = fig.colorbar(im5, ax=ax)
#             if optim == "alltime":
#                 ax.set_title(f"{it=}, Desired state for $v$ at t={round(tU, 5)}")
#             else:
#                 ax.set_title(f"{it=}, Desired state for $v$ at t={T_data}")
        
#             ax = fig.add_subplot(2, 4, 6)
#             im6 = ax.imshow(v_re)
#             cb6 = fig.colorbar(im6, ax=ax)
#             ax.set_title(f"Computed state $v$ at t={round(tU, 5)}")
        
#             ax = fig.add_subplot(2, 4, 7)
#             im7 = ax.imshow(q_re)
#             cb7 = fig.colorbar(im7, ax=ax)
#             ax.set_title(f"Computed adjoint $q$ at t={round(tP, 5)}")
        
#             fig.tight_layout(pad=3.0)
#             plt.savefig(out_folder + f"/it_{it}_plot_{i:03}.png")
        
#             ax.clear()       # Clear axes
#             for cb in [cb1, cb2, cb3, cb4, cb5, cb6, cb7]:
#                 cb.remove() # Remove colorbars
#             del im1, im2, im3, im4, im5, im6, im7, cb1, cb2, cb3, cb4, cb5, cb6, cb7
#             fig.clf()
#             plt.close(fig) 
#     return None

def plot_progress(cost_fun_vals, cost_fidel_vals, cost_c_vals, it, out_folder, 
                  cost_fidel_vals2=None, v1_name="u", v2_name="v",
                  data_fidelity_title="Data fidelity norms in L2(Omega)^2"):

    """
    Produces plots to track progress of an optimization algorithm:
    1. Cost functional values over iterations.
    2. Data fidelity norm(s) over iterations.
    3. Regularization norm in L2(Q)^2 over iterations.
    
    Parameters:
    -----------
    cost_fun_vals : list or array-like
        Values of the cost functional at each iteration.
    cost_fidel_vals : list or array-like
        Values of the data fidelity term at each iteration.
    cost_c_vals : list or array-like
        Values of the regularization term at each iteration.
    it : int
        Current iteration number.
    out_folder : str
        Path to the folder where the plots will be saved.
    cost_fidel_vals2 : list or array-like [optional]
        Values of a second data fidelity term..
    v1_name : str, default "u" [optional]
        Label for the first data fidelity term.
    v2_name : str, default "v" [optional]
        Label for the second data fidelity term.
    data_fidelity_title : str, default "Data fidelity norms in L2(Omega)^2"
        Title for the data fidelity subplot.

    Returns:
    --------
    None
        The function saves the plots to the specified folder and does not return any value.
    """
    fig2 = plt.figure(figsize=(15, 5))

    ax2 = fig2.add_subplot(1, 3, 1)
    im1 = plt.plot(np.arange(0, it + 2), cost_fun_vals)
    plt.yscale('log')
    plt.title(f"{it=} Cost functional")
    
    ax2 = fig2.add_subplot(1, 3, 2)
    im2_u = plt.plot(np.arange(1, it + 2), cost_fidel_vals, label=v1_name)
    if cost_fidel_vals2 is not None:
        im2_v = plt.plot(np.arange(1, it + 2), cost_fidel_vals2, label=v2_name)
        if v2_name is not None:
            plt.legend()
    plt.title(data_fidelity_title)
    
    ax2 = fig2.add_subplot(1, 3, 3)
    im3 = plt.plot(np.arange(1, it + 2), cost_c_vals)
    plt.title("Regularisation norm in L2(Q)^2")
    
    fig2.tight_layout(pad=3.0)
    plt.savefig(out_folder + "/progress_plot.png")
    
    # Clear and remove objects explicitly
    ax2.clear()      # Clear axes
    del im1, im2_u, im3
    if cost_fidel_vals2 is not None:
        del im2_v
    fig2.clf()
    plt.close(fig2)
    return None
