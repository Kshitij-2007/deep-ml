import numpy as np

def matrix_dot_vector(a, b):
    if len(a[0]) != len(b):
        return -1

    return np.dot(a, b).tolist()