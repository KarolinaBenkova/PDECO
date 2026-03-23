import dolfin as df
import numpy as np

from shared.assembly import assemble_sparse
from shared.norms import l2_norm_sq_q
from shared.objective import cost_functional

def armijo_line_search_ref(var1, c, d, var1_target, num_steps, dt, c_lower, 
                       c_upper, beta, costfun_init, nodes, optim, V, gam=1e-4, 
                       max_iter=10, s0=1, nonlinear_solver=None, dof_neighbors=None, 
                       var2=None, var2_target=None, w1=None, w2=None):
    """
    Performs Projected Armijo Line Search to find the optimal step size for a source control problem.

    Parameters
    ----------
    var1 : numpy.ndarray 
        The state variable influenced by the control variable.
    c : numpy.ndarray 
        Control variable.
    d : numpy.ndarray
        Descent direction (negative gradient).
    var1_target : numpy.ndarray 
        Target state for var1.
    num_steps : int 
        Number of time steps.
    dt : float
        Time step size.
    c_lower : float 
        Lower bound for the control variable.
    c_upper : float 
        Upper bound for the control variable.
    beta : float 
        Regularization parameter.
    costfun_init : float
        Initial cost function value.
    nodes : int
        Number of nodes in the mesh.
    optim : str {"alltime","finaltime"}
        Optimization type.
    V : FunctionSpace 
        Finite element function space.
    gam : float, default 1e-4
        Armijo condition parameter.
    max_iter : int. default 10
        Maximum number of iterations.
    s0 : float, default 1
        Initial step size.
    nonlinear_solver : callable [optional] 
        Not to be used when solving a linear problem.
        Function to solve a nonlinear problem (state equation(s)).
        Parameters: (control, var1, var2, V, nodes, num_steps, dt, dof_neighbors)
        Returns: var1, var2
    dof_neighbors : list [optional]
        List where entry "i" contains DoF indices of neighbors of node "i".
    var2 : numpy.ndarray [optional]
        Second state variable in coupled systems.
    var2_target : numpy.ndarray [optional]
         Target state for var2 in coupled systems.
    w1 : numpy.ndarray [optional]
        Increment for var1 in linear problems.
    w2 : numpy.ndarray [optional]
        Increment for var2 in linear problems.

    Returns
    -------
    (var1, var2, c_inc, k + 1) : tuple (numpy.ndarray,numpy.ndarray,numpy.ndarray,int)
        Returned if var2 is given. Includs updated states, control and optimal 
        step size.
    (var1, c_inc, k + 1) : tuple (numpy.ndarray,numpy.ndarray,int)
        Returned if var2 is not given. Includs updated state, control and optimal 
        step size.

    Notes:
    - control_dif_L2: Stationarity measure defined as the norm of the projected 
        gradient (Hinze, p. 107)
    - the negative sign in the armijo condition comes from the descent direction
    """
    def initialize_problem():
        if w1 is None and w2 is None:
            u = df.TrialFunction(V)
            v = df.TestFunction(V)
            M = assemble_sparse(u*v*df.dx)
            return u, v, M
        return None, None, None

    def compute_cost(var1, var2, c):
        return cost_functional(var1, var1_target, c, num_steps, dt, M, beta, 
                               optim=optim, var2=var2, var2_target=var2_target)

    def update_control(c, s, d):
        return np.clip(c + s * d, c_lower, c_upper)
    
    valid_options = ["alltime", "finaltime"]
    if optim not in valid_options:
        raise ValueError(f"Invalid value for 'optim': '{optim}'. Must be one of {valid_options}.")

    u, v, M = initialize_problem()
    var1_base = var1.copy() 
    var2_base = var2.copy() if var2 is not None else None

    s = s0
    control_dif_L2 = 1
    
    # Initialise the difference in cost functional norm decrease
    armijo = float("inf") 

    for k in range(max_iter): 
        print(f"{k=}")
        c_trial = update_control(c, s, d)
        if w1 is None:
            var1_trial, var2_trial = nonlinear_solver(c_trial, var1_base, var2_base, V, nodes, num_steps, dt, dof_neighbors)
            costfun_trial = compute_cost(var1_trial, var2_trial, c_trial)
        else:
            # Assumes a linear problem and state increments given
            var1_trial = var1_base + s * w1            
            var2_trial = var2_base + s * w2 if w2 is not None else None
    
            costfun_trial = compute_cost(var1_trial, var2_trial, c_trial)
            
        armijo = costfun_trial - costfun_init
        control_dif_L2 = l2_norm_sq_q(c_trial - c, num_steps, dt, M)
        
        print(f"Updated cost={costfun_trial}, Orig. cost={costfun_init}")
        print(f"Cost difference={armijo}")
        print(f"Threshold value: {-gam/s*control_dif_L2=}")
        
        # Check Armijo stopping condition
        if armijo <= -gam / s * control_dif_L2:
            print(f"Converged in {k+1} iterations: Armijo condition satisfied.")
            break
        s_last = s
        s /= 2

    if armijo > -gam / s_last * control_dif_L2:
        print(f"Stopped: Maximum number of iterations reached ({max_iter}) .")

    return (var1_trial, var2_trial, c_trial, k + 1) if var2 is not None else (var1_trial, c_trial, k + 1)