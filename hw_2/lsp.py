import numpy as np

def lstsq_ne(a, b):
    #(A^T A) x = A^T b
    aTa = a.T @ a
    aTb = a.T @ b
    x = np.linalg.solve(aTa, aTb)
    cost = (b - a @ x) @ (b - a @ x)
    n, m = a.shape
    if n > m:
        sigma2 = cost / (n - m)
    else:
        sigma2 = 0.0
    var = sigma2 * np.linalg.inv(aTa)
    return x, cost, var

def lstsq_svd(a, b, rcond=None):
    #SVD разложение: A = U Σ V^T
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    if rcond is None:
        tol = max(a.shape) * np.finfo(s.dtype).eps * s[0]
    else:
        tol = rcond * s[0]
    mask = s > tol
    s_inv = np.zeros_like(s)
    s_inv[mask] = 1.0 / s[mask]
    x = vt.T @ (s_inv * (u.T @ b))
    cost = (b - a @ x) @ (b - a @ x)
    n = a.shape[0]
    p = np.sum(mask)
    if n > p:
        sigma2 = cost / (n - p)
    else:
        sigma2 = 0.0
    var = sigma2 * (vt.T * s_inv**2) @ vt
    return x, cost, var

def lstsq(a, b, method, **kwargs):
    if method == 'ne':
        return lstsq_ne(a, b)
    elif method == 'svd':
        rcond = kwargs.get('rcond', None)
        return lstsq_svd(a, b, rcond)
    else:
        raise ValueError(method)
