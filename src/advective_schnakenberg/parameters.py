import dolfin as df

def get_parameters():
    """
    Returns the 7 shared parameters (floats, dolfin.Expression) for the advective 
    Schnakenberg state and adjoint equations:
    du/dt + div(-Du*grad(u) + ω1*w*u) + γ*(u-u^2v) = γ*c     in Ω × [0,T]
    dv/dt + div(-Dv*grad(v) + ω2*w*v) + γ*(u^2v-b) = 0       in Ω × [0,T]
    -dp/dt + div(-Du*grad(p) - ω1*w*p) + γ*p + 2*γ*u*v*(q-p) = 0  in Ωx[0,T]
    -dq/dt + div(-Dv*grad(q) - ω2*w*q) + γ*u^2*(q-p) = 0          in Ωx[0,T]
    assuming 
     div(w) = 0  in Ω × [0,T]
    Note: assumes equation for v is diffusion-dominated, i.e. Dv >> ω2
    """
    # Setup used in Garzon-Alvarado et al (2011)
    Du = 1/100      # Diffusion coefficient for u
    Dv = 8.6676     # Diffusion coefficient for v
    c_a = 0.1       # Constant "a" (control)
    c_b = 0.9       # Constant "b"
    gamma = 230.82  # Reaction term parameter
    omega1 = 100    # Wind strength for u
    omega2 = 0.6    # Wind strength for v
    # Stationary velocity field
    wind = df.Expression(("1 * (x[1] - 0.5) * x[0] * (1 - x[0])",
                         "-1 * (x[0] - 0.5) * x[1] * (1 - x[1])"),
                         degree=4, t=0)
    return Du, Dv, c_a, c_b, gamma, omega1, omega2, wind