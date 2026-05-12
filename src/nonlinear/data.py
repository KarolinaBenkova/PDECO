import numpy as np
import dolfin as df


def get_target_source_expression(k=2, l=2):
    """
    Return the sinusoidal source pattern used to generate synthetic nonlinear
    target data.
    """
    return df.Expression(
        "sin(k1 * pi * x[0]) * sin(k2 * pi * x[1])",
        degree=4,
        pi=np.pi,
        k1=k,
        k2=l,
    )
