import dolfin as df
from scipy.sparse import lil_matrix, csr_matrix

def assemble_sparse(a):
    """
    Assembles a bilinear form into a sparse matrix in CSR format.
 
    Parameters
    ----------
    a : dolfin.Form
        Bilinear form to be assembled.
 
    Returns
    -------
    csr_mat: scipy.sparse.csr_matrix
        Assembled sparse matrix in CSR format.
    """
    A = df.assemble(a)
    mat = df.as_backend_type(A).mat()
    csr_mat = csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    return csr_mat

def assemble_sparse_lil(a):
    """
    Assembles a bilinear form into a sparse matrix in LIL format.

    Parameters
    ----------
    a : dolfin.Form
        Bilinear form to be assembled.

    Returns
    -------
    lil_mat : scipy.sparse.lil_matrix
        Assembled sparse matrix in LIL format.
    """
    lil_mat = lil_matrix(assemble_sparse(a))
    return lil_mat