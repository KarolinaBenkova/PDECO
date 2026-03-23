def get_parameters():
    """
    Returns the shared parameters (floats) for the chemotaxis state and adjoint equations:
     du/dt + ∇⋅(-Dm*∇u + χ*u*exp(-ηu)*∇v) = 0                  in Ω × [0,T]
                 dv/dt + ∇⋅(-Df*∇v) + δ*v = γ*u                 in Ω × [0,T]
    -dp/dt + ∇⋅(-Dm*∇p) - χ*(1 - η*u)*exp(-ηu)*∇p⋅∇v = γ*q     in Ω x [0,T]
         -dq/dt + ∇⋅(-Df*∇q + χ*u*exp(-ηu)*∇p) + δ*q = 0        in Ω x [0,T]
    """
    delta = 100     # Decay parameter for v
    Dm = 0.05       # Diffusion parameter for u
    Df = 0.05       # Diffusion parameter for v
    chi = 0.25      # Chemotaxis strength
    gamma = 100     # The control parameter, can be rescaled by rewriting term as γ*u/r 
    eta = 0.5       # Parameter in chemotactic term
    return delta, Dm, Df, chi, gamma, eta