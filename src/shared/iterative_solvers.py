import numpy as np

class MinresCounter:
    def __init__(self):
        self.num_iterations = 0

    def __call__(self, x=None):
        self.num_iterations += 1

def chebyshev_semi_iter(vec, M, Md, cheb_iter=20, lmin=0.5, lmax=2):
    """
    Performs Chebyshev semi-iteration to approximate the solution of a linear system
    that is of the form Mx = b where M is the mass matrix.
    
    Parameters
    ----------
    vec : numpy.ndarray
        Right-hand side vector (b in Ax = b).
    M : scipy.sparse.spmatrix 
        Mass matrix (M in Mx = b).
    Md : numpy.ndarray 
        Diagonal preconditioner or approximation to M's diagonal.
    cheb_iter : int, default 20
        Number of Chebyshev iterations.
    lmin : float, default 0.5
        Minimum eigenvalue estimate of M.
    lmax : float, default 2 
        Maximum eigenvalue estimate of M.
    
    Returns
    -------
    ynew : numpy.ndarray
        Approximated solution vector after iterations.
    """
    ymid = np.zeros_like(vec)
    yold = np.zeros_like(ymid)
    omega = 0
    
    rho = (lmax - lmin) / (lmax + lmin)
    Md = (lmin + lmax) / 2 * Md
    
    for k in range(1, cheb_iter + 1):
        if k==2:
            omega = 1 / (1 - rho**2 / 2)
        else:
            omega = 1 / (1 - (omega * rho**2) / 4);
        r = vec - M*ymid # residual = b - Mx
        z = r / Md 
        ynew = omega * (z + ymid - yold) + yold
        yold = ymid
        ymid = ynew
    return ynew