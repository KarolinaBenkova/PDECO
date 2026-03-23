import numpy as np

def uex(t,X,Y,e1,k1):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = np.exp(e1*t)*(np.cos(k1*X*np.pi)*np.cos(k1*Y*np.pi)+1)
    return out 

def vex(t,X,Y,e2,k2):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = np.exp(e2*t)*(np.cos(k2*X*np.pi)*np.cos(k2*Y*np.pi)+1)
    return out

def pex(t,T,X,Y,e3,k3):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = (np.exp(e3*t)-np.exp(e3*T))*(np.cos(k3*X*np.pi)*np.cos(k3*Y*np.pi)+1)
    return out 

def qex(t,T,X,Y,e4,k4):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    out = (np.exp(e4*t)-np.exp(e4*T))*(np.cos(k4*X*np.pi)*np.cos(k4*Y*np.pi)+1)
    return out 


def fex(t,T,X,Y,e1,e2,e3,k1,k2,k3,Du,alpha,gamma):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''

    ux = uex(t,X,Y,e1,k1)
    vx = vex(t,X,Y,e2,k2)
    px = pex(t,T,X,Y,e3,k3)
    
    out =  (e1+gamma)*ux+ 2*Du*k1**2*np.pi**2*np.exp(e1*t)*np.cos(k1*X*np.pi)*np.cos(k1*Y*np.pi) - \
        gamma*ux**2*vx - gamma**2/alpha*px
    return out

def gex(t,T,X,Y,e1,e2,e4,k1,k2,k4,Dv,alpha,gamma):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''

    ux = uex(t,X,Y,e1,k1)
    vx = vex(t,X,Y,e2,k2)
    qx = qex(t,T,X,Y,e4,k4)

    out = e2*vx+ 2*Dv*k2**2*np.pi**2*np.exp(e2*t)*np.cos(k2*X*np.pi)*np.cos(k2*Y*np.pi) + \
        gamma*ux**2*vx - gamma**2/alpha*qx
    return out

def uhat(t,T,X,Y,e1,e2,e3,e4,k1,k2,k3,k4,Du,beta,gamma):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    ux = uex(t,X,Y,e1,k1)
    vx = vex(t,X,Y,e2,k2)
    px = pex(t,T,X,Y,e3,k3)
    qx = qex(t,T,X,Y,e4,k4)
    
    out = 1/beta*(-e3*np.exp(e3*t)*(np.cos(k3*X*np.pi)*np.cos(k3*Y*np.pi) + 1) +\
                2*Du*np.pi**2*k3**2*(np.exp(e3*t)-np.exp(e3*T))*np.cos(k3*X*np.pi)*np.cos(k3*Y*np.pi) +\
                beta*ux +\
                2*gamma*ux*vx*(qx-px) +\
                gamma*px)
    return out

def vhat(t,T,X,Y,e1,e2,e3,e4,k1,k2,k3,k4,Dv,beta,gamma):
    '''
    Function for the true solution.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''
    ux = uex(t,X,Y,e1,k1)
    vx = vex(t,X,Y,e2,k2)
    px = pex(t,T,X,Y,e3,k3)
    qx = qex(t,T,X,Y,e4,k4)
    
    out = 1/beta*(-e4*np.exp(e4*t)*(np.cos(k4*X*np.pi)*np.cos(k4*Y*np.pi) + 1) +\
               2*Dv*np.pi**2*k4**2*(np.exp(e4*t)-np.exp(e4*T))*np.cos(k4*X*np.pi)*np.cos(k4*Y*np.pi) +\
               beta*vx +\
               gamma*ux**2*(qx-px))

    return out

def fex_p(t,T,X,Y,e1,e2,k1,k2,Du,alpha,gamma):
    '''
    Function for the true solution for state equation with zero control.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''

    ux = uex(t,X,Y,e1,k1)
    vx = vex(t,X,Y,e2,k2)
    
    out =  (e1+gamma)*ux+ 2*Du*k1**2*np.pi**2*np.exp(e1*t)*np.cos(k1*X*np.pi)*np.cos(k1*Y*np.pi) - \
        gamma*ux**2*vx 
    return out

def gex_p(t,T,X,Y,e1,e2,k1,k2,Dv,alpha,gamma):
    '''
    Function for the true solution for state equation with zero control.
    Input = mesh grid (X,Y = square 2D arrays with the same dimensions)
    '''

    ux = uex(t,X,Y,e1,k1)
    vx = vex(t,X,Y,e2,k2)

    out = e2*vx+ 2*Dv*k2**2*np.pi**2*np.exp(e2*t)*np.cos(k2*X*np.pi)*np.cos(k2*Y*np.pi) + \
        gamma*ux**2*vx
    return out


