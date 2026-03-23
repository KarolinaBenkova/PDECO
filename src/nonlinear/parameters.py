import dolfin as df

def get_parameters():
    """
    Returns the 3 shared parameters (floats, dolfin.Expression) for the nonlinear state and adjoint equations:
        du/dt + div(-eps*grad(u) + w*u) - u + 1/3*u^3 = c   in Ωx[0,T]
        dp/dt + div(-eps*grad(p) + w*p) + u^2*p - p = 0     in Ω × [0,T]
    """
    eps = 1e-4  # Diffusion parameter
    speed = 1   # Wind speed, used to scale the velocity field
    # Velocity field
    wind = df.Expression(("speed * 2 * (x[1] - 0.5) * x[0] * (1 - x[0])",
                         "-speed * 2 * (x[0] - 0.5) * x[1] * (1 - x[1])"),
                         degree=4, speed=speed)
    return eps, speed, wind