import numpy as np

from shared.norms import l2_norm_sq_q
from shared.objective import cost_functional


def armijo_line_search_ref(
    var1,
    c,
    d,
    var1_target,
    num_steps,
    dt,
    c_lower,
    c_upper,
    beta,
    costfun_init,
    nodes,
    optim,
    V,
    gam=1e-4,
    max_iter=10,
    s0=1,
    pde_solver=None,
    dof_neighbors=None,
    var2=None,
    var2_target=None,
    w1=None,
    w2=None,
    M=None,
    return_details=False,
    return_accepted=False,
):
    """
    HPC-friendly copy of the projected Armijo line search helper.
    Uses only Python 3.7-safe string formatting.
    """

    def compute_cost(var1, var2, c):
        return cost_functional(
            var1,
            var1_target,
            c,
            num_steps,
            dt,
            M,
            beta,
            optim=optim,
            var2=var2,
            var2_target=var2_target,
        )

    def update_control(c, s, d):
        return np.clip(c + s * d, c_lower, c_upper)

    valid_options = ["alltime", "finaltime"]
    if optim not in valid_options:
        raise ValueError(
            "Invalid value for 'optim': '{}'. Must be one of {}.".format(
                optim, valid_options
            )
        )

    if M is None:
        raise ValueError("Mass matrix M must be provided to armijo_line_search_ref.")
    var1_base = var1.copy()
    var2_base = var2.copy() if var2 is not None else None

    s = s0
    control_dif_L2 = 1
    armijo = float("inf")
    accepted = False
    costfun_trial = costfun_init
    s_last = s
    var1_trial = var1_base
    var2_trial = var2_base
    c_trial = c.copy()

    for k in range(max_iter):
        print("k={}".format(k))
        c_unprojected = c + s * d
        c_trial = update_control(c, s, d)
        projection_active = not np.allclose(c_trial, c_unprojected)

        if w1 is not None and not projection_active:
            var1_trial = var1_base + s * w1
            var2_trial = var2_base + s * w2 if w2 is not None else None
        else:
            if pde_solver is None:
                raise ValueError(
                    "pde_solver must be provided when the projected control "
                    "differs from c + s*d."
                )
            var1_trial, var2_trial = pde_solver(
                c_trial,
                var1_base,
                var2_base,
                V,
                nodes,
                num_steps,
                dt,
                dof_neighbors,
            )

        costfun_trial = compute_cost(var1_trial, var2_trial, c_trial)
        armijo = costfun_trial - costfun_init
        control_dif_L2 = l2_norm_sq_q(c_trial - c, num_steps, dt, M, "right")

        print(
            "Updated cost={}, Orig. cost={}".format(costfun_trial, costfun_init)
        )
        print("Cost difference={}".format(armijo))
        print("Threshold value: {}".format(-gam / s * control_dif_L2))
        s_last = s

        if armijo <= -gam / s * control_dif_L2:
            print(
                "Converged in {} iterations: Armijo condition satisfied.".format(
                    k + 1
                )
            )
            accepted = True
            break
        s /= 2

    if not accepted:
        print(
            "Stopped: Maximum number of iterations reached ({}) .".format(
                max_iter
            )
        )
        var1_trial = var1_base
        var2_trial = var2_base
        c_trial = c
        costfun_trial = costfun_init
        s_last = 0.0

    if var2 is not None:
        result = (var1_trial, var2_trial, c_trial, k + 1)
    else:
        result = (var1_trial, c_trial, k + 1)

    if return_details:
        result += (costfun_trial, s_last)
    if return_accepted:
        result += (accepted,)

    return result
