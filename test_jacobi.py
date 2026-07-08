import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg

def generate_jacobi_eigenvalues(N, alpha, gamma, num_realizations=1):
    M1 = int(2 * N * alpha + N + 1)
    M2 = int(2 * N * gamma + N + 1)
    
    all_evals = []
    for _ in range(num_realizations):
        X = np.random.randn(N, M1)
        Y = np.random.randn(N, M2)
        A = X @ X.T
        B = Y @ Y.T
        # We want eigenvalues of (A+B)^{-1} A, which is A v = lambda (A+B) v
        evals = scipy.linalg.eigvals(A, A + B)
        all_evals.append(np.real(evals))
        
    return np.concatenate(all_evals)

# Test N=100
evals = generate_jacobi_eigenvalues(100, 0, 0, 1)
print(evals.min(), evals.max())
