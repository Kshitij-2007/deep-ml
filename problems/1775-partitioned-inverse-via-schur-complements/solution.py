
import numpy as np

def partitioned_inverse(M, k):
    M = np.asarray(M)

    A = M[:k, :k]
    B = M[:k, k:]
    C = M[k:, :k]
    D = M[k:, k:]

    A_inv = np.linalg.inv(A)
    S = D - C @ A_inv @ B
    S_inv = np.linalg.inv(S)

    return np.block([
        [A_inv + A_inv @ B @ S_inv @ C @ A_inv,
         -A_inv @ B @ S_inv],
        [-S_inv @ C @ A_inv, S_inv]
    ])


def block_slogdet(M, k):
    M = np.asarray(M)

    A = M[:k, :k]
    B = M[:k, k:]
    C = M[k:, :k]
    D = M[k:, k:]

    sign_A, log_A = np.linalg.slogdet(A)
    S = D - C @ np.linalg.solve(A, B)
    sign_S, log_S = np.linalg.slogdet(S)

    return sign_A * sign_S, log_A + log_S


def bordered_inverse(A_inv, b, c):
    A_inv = np.asarray(A_inv)
    b = np.asarray(b).reshape(-1, 1)
    c = np.asarray(c)

    if A_inv.shape != (len(b), len(b)) or c.ndim != 0:
        raise ValueError("Incompatible dimensions")

    s = c - (b.T @ A_inv @ b).item()

    if np.isclose(s, 0):
        raise ValueError("Matrix is singular")

    u = A_inv @ b

    return np.block([
        [A_inv + (u @ u.T) / s, -u / s],
        [-u.T / s, np.array([[1 / s]])]
    ])
