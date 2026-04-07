from shared.norms import l2_norm_sq_omega, l2_norm_sq_q

def cost_functional(var1, var1_target, projected_control, num_steps, dt, M, 
                    beta, optim, var2=None, var2_target=None):
    """   
    Evaluates the cost functional for given state variables, control, and targets.
    Assumes given state variables correspond to the projected control variable.

    Parameters
    ----------
    var1 : numpy.ndarray 
        State variable.
    var1_target : numpy.ndarray 
        Target state for var1.
    projected_control : numpy.ndarray 
        Control variable projected onto admissible solutions.
    num_steps : int 
        Number of time steps.
    dt : float 
        Time step size.
    M : scipy.sparse.spmatrix
        Mass matrix.
    beta : float 
        Regularization parameter for the control term.
    optim : str {"alltime","finaltime"}
        Optimization type.
    var2 : numpy.ndarray [optional]
        Secondary state variable.
    var2_target : numpy.ndarray [optional]
        Target state for var2.

    Returns
    -------
    func : float
        Value of the cost functional.
    """
    valid_options = ["alltime", "finaltime"]
    if optim not in valid_options:
        raise ValueError(
            "Invalid value for 'optim': '{}'. Must be one of {}.".format(
                optim, valid_options
            )
        )

    # Calculate data fidelity norms
    if optim == "alltime":
        print("Calculating L^2(Q)-norm...")
        func = 0.5 * l2_norm_sq_q(
            var1 - var1_target, num_steps, dt, M, time_rule="left"
        )
        if var2 is not None and var2_target is not None:
            func += 0.5 * l2_norm_sq_q(
                var2 - var2_target, num_steps, dt, M, time_rule="left"
            )
            
    elif optim == "finaltime":
        print("Calculating L^2(\Omega)-norm...")
        nodes = var1_target.shape[0]
        func = 0.5 * l2_norm_sq_omega(var1[num_steps * nodes:] - var1_target, M)
        
        if var2 is not None and var2_target is not None:
            func += 0.5 * l2_norm_sq_omega(var2[num_steps * nodes:] - var2_target, M)
            
    else:
        raise ValueError("The selected option {} is invalid.".format(optim))
    
    # Add the regularization term for the control
    func += beta / 2 * l2_norm_sq_q(
        projected_control,
        num_steps,
        dt,
        M,
        time_rule="right",
    )
    return func
