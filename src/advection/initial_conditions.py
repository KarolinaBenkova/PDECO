import numpy as np

def u_init(X, Y, slit_width):
    '''
    Initial condition at t = 0: cylinder with a slit
    Inputs: 
        X,Y = a mesh grid, i.e. two square 2D arrays with the same dimensions
        slit_width = width of the slit used in the cylinder
    
    '''
    out = np.zeros(X.shape)
    R = np.sqrt(X**2 + (Y-1/3)**2)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            if R[i,j] < 1/3 and (abs(X[i,j]) > slit_width or Y[i,j] > 0.5):
                out[i,j] = 1
            else:
                out[i,j] = 0
    return out
