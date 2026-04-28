"""
Phase 3 : hyperparameter sensitivity analysis for the three optimisers.
All sweeps are run on the same problem (N=500, d=20, theta_dim=441)
and from the same theta_0, so that differences are attributable to the
hyperparameter only.

Sweeps:
  (a) Gradient Descent : step size alpha
  (b) Heavy Ball       : momentum beta  (alpha fixed)
  (c) LBM              : level parameter lambda
                          bundle size B_max (CPU time per iteration)
                          proximal weight mu
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from neural_network import TwoLayerNN
from experiment_utils import (make_dataset, make_theta0,
                              gradient_descent, heavy_ball, lbm_run)

# Shared problem
def setup():
    d, m, N = 20, 20, 500
    nn = TwoLayerNN(d=d, m=m, lam=1e-3)
    theta_dim = m*d + m + m + 1
    X, y = make_dataset(N=N, d=d, noise_std=0.1, seed=42)
    theta0 = make_theta0(theta_dim, seed=0)
    return nn, X, y, theta0, theta_dim

# (a) Gradient Descent: alpha
def sensitivity_GD():
    print("\n========== PHASE 3a  |  GD step size alpha ==========\n")
    nn, X, y, theta0, _ = setup()

    alphas = [1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
    max_iter = 2000

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for alpha in alphas:
        _, hist, t, it = gradient_descent(nn, X, y, theta0,
                                          alpha=alpha, max_iter=max_iter)
        print(f"  alpha={alpha:>7.0e}: final f={hist['loss'][-1]:.3e}  "
              f"final |g|={hist['grad_norm'][-1]:.3e}  t={t:.2f}s")
        axes[0].semilogy(hist['loss'],      label=f"$\\alpha$={alpha:g}")
        axes[1].semilogy(hist['grad_norm'], label=f"$\\alpha$={alpha:g}")

    for ax, ylab, title in [(axes[0], r'Loss $f(\theta_k)$', '(a) Loss'),
                            (axes[1], r'$\|g_k\|$',           '(b) Subgradient norm')]:
        ax.set_xlabel('Iteration'); ax.set_ylabel(ylab + ' (log)')
        ax.set_title(f'{title} vs. iteration   (GD, step size sweep)')
        ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('sens_GD_alpha.png', dpi=150); plt.close()
    print("Plot saved: sens_GD_alpha.png")

# (b) Heavy Ball: momentum beta
def sensitivity_HB():
    print("\n========== PHASE 3b  |  HB momentum beta ==========\n")
    nn, X, y, theta0, _ = setup()

    betas = [0.0, 0.2, 0.5, 0.9, 0.95]
    max_iter = 2000
    alpha = 1e-2   # tuned step size

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for beta in betas:
        _, hist, t, it = heavy_ball(nn, X, y, theta0,
                                    alpha=alpha, beta=beta, max_iter=max_iter)
        print(f"  beta={beta:>4.2f}: final f={hist['loss'][-1]:.3e}  "
              f"final |g|={hist['grad_norm'][-1]:.3e}  t={t:.2f}s")
        axes[0].semilogy(hist['loss'],      label=f"$\\beta$={beta:g}")
        axes[1].semilogy(hist['grad_norm'], label=f"$\\beta$={beta:g}")

    for ax, ylab, title in [(axes[0], r'Loss $f(\theta_k)$', '(a) Loss'),
                            (axes[1], r'$\|g_k\|$',           '(b) Subgradient norm')]:
        ax.set_xlabel('Iteration'); ax.set_ylabel(ylab + ' (log)')
        ax.set_title(f'{title} vs. iteration   (HB, momentum sweep)')
        ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('sens_HB_beta.png', dpi=150); plt.close()
    print("Plot saved: sens_HB_beta.png")

# (c) LBM: lambda, B_max, prox weight
def sensitivity_LBM_lambda():
    print("\n========== PHASE 3c-i  |  LBM level parameter lambda ==========\n")
    nn, X, y, theta0, _ = setup()

    # With prox_weight>0 the step-acceptance test is Armijo on predicted
    # descent (Kiwiel 1985, Ch. 4): lambda becomes inactive. We therefore
    # run this sweep in level-set mode (prox_weight=0) so lambda matters
    lambdas = [0.2, 0.5, 0.8, 0.95]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lam in lambdas:
        _, hist, t = lbm_run(nn, X, y, theta0,
                             lam=lam, eps=1e-8, max_iter=120, B_max=50,
                             tr_radius=2.0, prox_weight=0.0)
        n_s = sum(1 for s in hist['step_type'] if s == 'serious')
        print(f"  lambda={lam:>4.2f}: final f_up={hist['f_up'][-1]:.3e}  "
              f"serious={n_s}  t={t:.2f}s")
        ax.semilogy(hist['f_up'], label=f"$\\lambda$={lam:g}")

    ax.set_xlabel('Iteration'); ax.set_ylabel(r'$f^{up}_k$ (log)')
    ax.set_title('LBM (level-set variant) : sensitivity to $\\lambda$')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig('sens_LBM_lambda.png', dpi=150); plt.close()
    print("Plot saved: sens_LBM_lambda.png")


def sensitivity_LBM_Bmax():
    print("\n========== PHASE 3c-ii  |  LBM bundle size B_max ==========\n")
    nn, X, y, theta0, _ = setup()

    B_values = [10, 25, 50, 100, 200]
    t_per_iter = []
    final_loss = []

    for B in B_values:
        _, hist, t = lbm_run(nn, X, y, theta0,
                             lam=0.5, eps=1e-10, max_iter=100, B_max=B,
                             tr_radius=2.0, prox_weight=0.5)
        it = len(hist['step_type'])
        tpi_ms = t / max(it, 1) * 1e3
        t_per_iter.append(tpi_ms)
        final_loss.append(hist['f_up'][-1])
        print(f"  B_max={B:>4}: final f_up={hist['f_up'][-1]:.3e}  "
              f"iters={it}  t/it={tpi_ms:.1f} ms")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(B_values, t_per_iter, 'o-')
    axes[0].set_xlabel(r'$B_{max}$'); axes[0].set_ylabel('CPU time per iteration [ms]')
    axes[0].set_title('(a) Per-iteration cost vs. bundle size')
    axes[0].grid(True, ls=':', alpha=0.4)

    axes[1].semilogy(B_values, final_loss, 's-', color='C1')
    axes[1].set_xlabel(r'$B_{max}$'); axes[1].set_ylabel(r'final $f^{up}$ (log)')
    axes[1].set_title('(b) Final loss vs. bundle size')
    axes[1].grid(True, which='both', ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('sens_LBM_Bmax.png', dpi=150); plt.close()
    print("Plot saved: sens_LBM_Bmax.png")


def sensitivity_LBM_prox():
    print("\n========== PHASE 3c-iii  |  LBM proximal weight mu ==========\n")
    nn, X, y, theta0, _ = setup()

    mus = [0.1, 0.3, 0.5, 1.0, 3.0, 10.0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mu in mus:
        _, hist, t = lbm_run(nn, X, y, theta0,
                             lam=0.5, eps=1e-10, max_iter=150, B_max=25,
                             tr_radius=2.0, prox_weight=mu)
        n_s = sum(1 for s in hist['step_type'] if s == 'serious')
        print(f"  mu={mu:>5.2f}: final f_up={hist['f_up'][-1]:.3e}  "
              f"serious={n_s}  t={t:.2f}s")
        ax.semilogy(hist['f_up'], label=f"$\\mu$={mu:g}")
    ax.set_xlabel('Iteration'); ax.set_ylabel(r'$f^{up}_k$ (log)')
    ax.set_title('LBM (proximal variant) : sensitivity to $\\mu$')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig('sens_LBM_prox.png', dpi=150); plt.close()
    print("Plot saved: sens_LBM_prox.png")


if __name__ == '__main__':
    sensitivity_GD()
    sensitivity_HB()
    sensitivity_LBM_lambda()
    sensitivity_LBM_Bmax()
    sensitivity_LBM_prox()
