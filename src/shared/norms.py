import dolfin as df
import numpy as np

def relative_error(new,old):
    """
    Calculates the relative error between two vectors.

    Parameters
    ----------
    new : numpy.ndarray 
        New vector.
    old : numpy.ndarray 
        Old vector.

    Returns
    -------
    float : 
        Relative error defined as ||new - old|| / ||old||.
    """
    old_norm = np.linalg.norm(old)
    if old_norm == 0:
        return np.linalg.norm(new - old)
    return np.linalg.norm(new - old) / old_norm

def l2_norm_sq_q(phi, num_steps, dt, M, time_rule):
    """
    Calculates the squared norm in L^2-space of given vector phi using FEM in 
    space over Q = [0,T] x Omega with a selectable quadrature rule in time.
    The available rules are:
    - "trapezoidal": dt * [0.5*phi_0^T M phi_0 + sum_{k=1}^{N-1} phi_k^T M phi_k
      + 0.5*phi_N^T M phi_N]
    - "left": dt * sum_{k=0}^{N-1} phi_k^T M phi_k
    - "right": dt * sum_{k=1}^{N} phi_k^T M phi_k

    
    Parameters
    ----------
    phi : numpy.ndarray 
        The vector of the form phi = (phi0, phi1, ..., phi_NT) where each phi_i 
        corresponds to a spatial discretization.
    num_steps : int 
        Number of time steps.
    dt : float 
        Time step size.
    M : scipy.sparse.spmatrix
        Mass matrix.
    time_rule : str {"trapezoidal", "left", "right"}
        Time quadrature rule used to approximate the integral.

    Returns
    -------
    norm_sq : float
        Squared L^2 norm of phi in spatiotemporal domain Q.
    """
    phi_slices = np.split(phi, num_steps + 1)
    valid_rules = ["trapezoidal", "left", "right"]
    if time_rule not in valid_rules:
        raise ValueError(
            "Invalid value for 'time_rule': '{}'. Must be one of {}.".format(
                time_rule, valid_rules
            )
        )

    if time_rule == "trapezoidal":
        weights = np.ones(num_steps + 1)
        weights[0] = 0.5
        weights[-1] = 0.5
    elif time_rule == "left":
        weights = np.zeros(num_steps + 1)
        weights[:num_steps] = 1.0
    else:
        weights = np.zeros(num_steps + 1)
        weights[1:] = 1.0

    norm_sq = sum(
        weights[i] * phi_slices[i].transpose().dot(M.dot(phi_slices[i]))
        for i in range(num_steps + 1)
    ) * dt
    return norm_sq

def l2_norm_sq_omega(phi, M):
    """
    Calculates the squared norm in L^2-space of given vector phi for one time 
    step using FEM in space over the spatial domain Omega.
    \|phi\|^2_{L^2(Q)} = phi^T M phi.
    
    Parameters
    ----------
    phi : numpy.ndarray 
        The vector phi discretized in space of length "nodes".
    M : scipy.sparse.spmatrix
        Mass matrix.

    Returns
    -------
    norm_sq : float
        Squared L^2 norm of phi in spatial domain Omega.
    """
    norm_sq = phi.transpose().dot(M.dot(phi))
    return norm_sq

def norm_true_control(example, T, dt, M, V, c_a=None):
    """
    Calculates the squared norm in L^2(Q) of the true control for a given
    PDECO problem and final time T where Q = Ω × [0,T].
    
    Parameters
    ----------
    example : string {"nonlinear","Schnak","chtxs"}
        Selected problem.
    T : int 
        Final time for the problem used to generate target states.
    dt : float 
        Time step size.
    M : numpy.ndarray
        Mass matrix.
    V : FunctionSpace
        Finite element function space.
    c_a : float [optional]
        True control parameter, used in "Schnak" or "chtxs" problems.

    Returns
    -------
    float: Squared L^2-norm of the control in spatiotemporal domain Q.
    """
    valid_options = ["nonlinear", "Schnak", "chtxs"]
    if example not in valid_options:
        raise ValueError(
            "Invalid value for 'example': '{}'. Must be one of {}.".format(
                example, valid_options
            )
        )
    
    num_steps = round(T / dt)

    if example == "nonlinear":
        k, l = 2, 2
        control_fun = df.Expression("sin(k1 * pi * x[0]) * sin(k2 * pi * x[1])",
            degree=4, pi=np.pi, k1=k, k2=l)
    
        # Find L^2-norm of true control over Ω × [0,T]
        control_vector = df.interpolate(control_fun, V).vector().get_local()
        control_vector_td = np.tile(control_vector, num_steps + 1)
    elif example == "Schnak":
        vec_length = (num_steps + 1) * M.shape[0]
        control_vector_td = c_a * np.ones(vec_length)
    control_norm = l2_norm_sq_q(control_vector_td, num_steps, dt, M, "trapezoidal")
    
    return control_norm
