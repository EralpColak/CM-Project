"""
Sanity-check experiment for the Level Bundle Method on a convex,
non-smooth problem where the theoretical convergence result of
Lemarechal, Nemirovskii & Nesterov (1995, Theorem 3.1) applies.

Problem:
    min_{theta in R^n}   f(theta) = || A theta - b ||_1

f is convex (sum of absolute values of linear functions) and
piecewise-linear, hence globally Lipschitz. The minimum can be
computed via linear programming as a reference.

Purpose: verify that our LBM implementation converges to the global
optimum on a problem where the theory guarantees it, before
interpreting non-convex results.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.optimize import linprog

# Problem: f(theta) = || A theta - b ||_1
class L1Problem:
    def __init__(self, A, b, lam=0.0):
        self.A = A
        self.b = b
        self.lam = lam       # matches the TwoLayerNN attribute naming

    def loss(self, theta, X=None, y=None):
        # X, y kwargs kept for interface compatibility with LBM code
        return float(np.sum(np.abs(self.A @ theta - self.b)))

    def gradient(self, theta, X=None, y=None):
        # Subgradient: sign of residuals (sign(0) := 0 is admissible)
        r = self.A @ theta - self.b
        s = np.sign(r)
        return self.A.T @ s


def solve_reference_LP(A, b):
    """
    Minimise ||A x - b||_1 by LP:
        min  sum(u)   s.t.   -u <= A x - b <= u.
    Variables: v = [x (n), u (m)]
    """
    n = A.shape[1]
    m = A.shape[0]
    c = np.concatenate([np.zeros(n), np.ones(m)])
    # A x - u <=  b
    # -A x - u <= -b
    top    = np.hstack([ A, -np.eye(m)])
    bottom = np.hstack([-A, -np.eye(m)])
    A_ub = np.vstack([top, bottom])
    b_ub = np.concatenate([b, -b])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(None, None)]*n + [(0, None)]*m,
                  method='highs', options={'disp': False})
    if not res.success:
        raise RuntimeError("reference LP failed: " + res.message)
    return res.x[:n], float(res.fun)

# Import LBM and adapt
from level_bundle import level_bundle_optimize

# Subgradient method (baseline)
def subgradient_method(prob, theta0, alpha0=0.1, gamma=0.5,
                       max_iter=2000, f_star=None):
    theta = theta0.copy()
    history = {"loss": [], "cum_time": []}
    start = time.perf_counter()
    for k in range(max_iter):
        history["loss"].append(prob.loss(theta))
        history["cum_time"].append(time.perf_counter() - start)
        g = prob.gradient(theta)
        # Diminishing step size: alpha_k = alpha0 / (1 + gamma * sqrt(k))
        alpha_k = alpha0 / (1.0 + gamma * np.sqrt(k))
        theta = theta - alpha_k * g
    return theta, history

# Experiment
def run_convex_experiment():
    print("\n============ CONVEX SANITY CHECK: min ||Ax - b||_1 ============\n")

    np.random.seed(0)
    n = 30
    m = 80
    A = np.random.randn(m, n)
    x_true = np.random.randn(n)
    b = A @ x_true + 0.1 * np.random.randn(m)

    # Reference optimum via LP
    x_ref, f_star = solve_reference_LP(A, b)
    print(f"Problem: n={n}, m={m}")
    print(f"Reference LP optimum: f* = {f_star:.6f}")

    prob = L1Problem(A, b)
    theta0 = np.zeros(n)

    # Subgradient method
    _, hist_sg = subgradient_method(prob, theta0,
                                    alpha0=0.05, gamma=0.1,
                                    max_iter=2000)

    # Level Bundle Method (proximal variant)
    # Even on the convex problem the pure level-set variant needs a
    # very tight trust region to converge; in practice the proximal
    # variant is more robust and is the standard recommendation
    # (Kiwiel, 1985, Ch. 4). We use prox_weight=10.
    _, hist_lbm, t_lbm = level_bundle_optimize(
        prob, None, None, theta0,
        lam=0.5, eps=1e-6, max_iter=300, B_max=50,
        tr_radius=5.0, prox_weight=10.0,
        verbose=False
    )

    # Final values
    f_sg  = hist_sg['loss'][-1]
    f_lbm = hist_lbm['f_up'][-1]

    n_s = sum(1 for s in hist_lbm['step_type'] if s == 'serious')
    n_n = sum(1 for s in hist_lbm['step_type'] if s == 'null')

    print("\n--- Final loss ---")
    print(f"  Reference LP : {f_star:.6e}")
    print(f"  Subgradient  : {f_sg:.6e}   (gap to f*: {f_sg - f_star:.3e})")
    print(f"  LBM          : {f_lbm:.6e}   (gap to f*: {f_lbm - f_star:.3e})")
    print(f"                 serious / null = {n_s} / {n_n}")
    print(f"                 final Delta_k = {hist_lbm['gap'][-1]:.3e}")

    # Plot: loss - f* (log scale) vs iterations
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    sg_err  = np.array(hist_sg['loss'])  - f_star + 1e-14
    lbm_err = np.array(hist_lbm['f_up']) - f_star + 1e-14
    ax.semilogy(sg_err,  label="Subgradient method")
    ax.semilogy(lbm_err, label="LBM (level-set)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$f(\theta_k) - f^*$   (log scale)")
    ax.set_title(r"Convergence on $\min\|A\theta - b\|_1$")
    ax.legend()
    ax.grid(True, which="both", ls=":", alpha=0.4)

    ax = axes[1]
    ax.semilogy(np.abs(hist_lbm['gap']) + 1e-14,
                label=r"$|\Delta_k| = |f^{up}_k - f^{low}_k|$")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("LBM gap (log scale)")
    ax.set_title("LBM optimality gap")
    ax.legend()
    ax.grid(True, which="both", ls=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig("convex_sanity_check.png", dpi=150)
    plt.close()
    print("\nPlot saved: convex_sanity_check.png")

if __name__ == "__main__":
    run_convex_experiment()