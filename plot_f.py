import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg

# Set font size as per user rule spirit
plt.rcParams.update({'font.size': 20})

def theoretical_density(x, alpha, gamma):
    K = 1 + alpha + gamma
    r = alpha / K
    s = gamma / K
    
    sum_term = 1 + r**2 - s**2
    sqrt_term = np.sqrt(sum_term**2 - 4*r**2)
    
    x_minus = (sum_term - sqrt_term) / 2
    x_plus = (sum_term + sqrt_term) / 2
    
    y = np.zeros_like(x)
    mask = (x > x_minus) & (x < x_plus)
    y[mask] = (K / (np.pi * x[mask] * (1 - x[mask]))) * np.sqrt((x[mask] - x_minus) * (x_plus - x[mask]))
    
    # Handle the arcsine divergence at x=0 or x=1 carefully by setting large values 
    # instead of plotting infinity. Or just let the mask do its job.
    return y, x_minus, x_plus

def generate_jacobi_eigenvalues(N, alpha, gamma, num_realizations=10):
    # Definition for beta=1: 
    # a = N*alpha, b = N*gamma -> M1 = 2N*alpha + N + 1, M2 = 2N*gamma + N + 1
    M1 = int(2 * N * alpha + N + 1)
    M2 = int(2 * N * gamma + N + 1)
    
    all_evals = []
    for _ in range(num_realizations):
        X = np.random.randn(N, M1)
        Y = np.random.randn(N, M2)
        A = X @ X.T
        B = Y @ Y.T
        evals = scipy.linalg.eigvals(A, A + B)
        all_evals.append(np.real(evals))
        
    return np.concatenate(all_evals)

N = 100
realizations = 20
cases = [(0, 0), (0.5, 0.5), (0, 0.5)]

fig, axes = plt.subplots(1, 3, figsize=(24, 6))

for i, (alpha, gamma) in enumerate(cases):
    ax = axes[i]
    evals = generate_jacobi_eigenvalues(N, alpha, gamma, realizations)
    
    # Plot histogram
    # To avoid binning issues near divergence, use variable bins or just enough bins
    ax.hist(evals, bins=50, density=True, alpha=0.6, color='blue', edgecolor='black', label='Numerical')
    
    # Plot theoretical density
    x_vals = np.linspace(0.001, 0.999, 1000)
    y_vals, x_minus, x_plus = theoretical_density(x_vals, alpha, gamma)
    ax.plot(x_vals, y_vals, 'r-', lw=3, label='Theory')
    
    ax.set_title(rf'$\alpha={alpha}$, $\gamma={gamma}$')
    ax.set_xlabel('$x$')
    if i == 0:
        ax.set_ylabel('Density')
    
    ax.set_xlim(0, 1)
    
    # For divergent densities, limit y-axis
    max_y = 5 if alpha == 0 else 3.5
    ax.set_ylim(0, max_y)
    
    # ax.legend()

axes[2].legend()
plt.tight_layout()
plt.savefig('jacobi_histograms.pdf')
