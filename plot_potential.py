import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 20})

x = np.linspace(0.001, 0.999, 500)

def V(x, alpha, gamma):
    # Handle alpha=0 or gamma=0 safely
    term1 = -alpha * np.log(x) if alpha > 0 else np.zeros_like(x)
    term2 = -gamma * np.log(1 - x) if gamma > 0 else np.zeros_like(x)
    return term1 + term2

plt.figure(figsize=(10, 6))

plt.plot(x, V(x, 1, 1), label=r'$\alpha=1, \gamma=1$', lw=2)
plt.plot(x, V(x, 2, 0.5), label=r'$\alpha=2, \gamma=0.5$', lw=2)
plt.plot(x, V(x, 0.5, 2), label=r'$\alpha=0.5, \gamma=2$', lw=2)
plt.plot(x, V(x, 0, 1), label=r'$\alpha=0, \gamma=1$', lw=2)
plt.plot(x, V(x, 0, 0), label=r'$\alpha=0, \gamma=0$', lw=2)

plt.xlim(0, 1)
plt.ylim(-0.5, 5)
plt.xlabel('$x$')
plt.ylabel('$V(x)$')
plt.title('Logarithmic Confining Potential $V(x)$')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=16)

plt.tight_layout()
plt.savefig('potential_plot.pdf')
plt.savefig('potential_plot.png')
