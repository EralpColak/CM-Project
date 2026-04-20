"""
Main three-way comparison of Gradient Descent, Heavy Ball and the
Level Bundle Method on the NN regression problem.

All three algorithms:
  - minimise the identical loss f(theta) defined in neural_network.py,
  - start from the same theta_0,
  - are tracked with per-iteration (loss, grad_norm, cumulative CPU time).

Four diagnostic plots are produced:
  1. loss vs iterations (log y-scale)
  2. loss vs CPU time (log y-scale)
  3. subgradient norm vs iterations (log y-scale)
  4. LBM-specific: upper bound f^up and optimality gap Delta_k
"""

import numpy as np
import matplotlib.pyplot as plt
from neural_network import TwoLayerNN
from experiment_utils import make_dataset, make_theta0, run_all_three

def run():
    print("\n================ MAIN NN COMPARISON ================\n")

    d, m, N = 20, 20, 500
    nn = TwoLayerNN(d=d, m=m, lam=1e-3)
    theta_dim = m*d + m + m + 1

    X, y = make_dataset(N=N, d=d, noise_std=0.1, seed=42)
    theta0 = make_theta0(theta_dim, seed=0)

    print(f"Problem:  N={N},  d={d},  m={m},  theta in R^{theta_dim}")

    results = run_all_three(
        X, y, theta0, nn,
        gd_alpha=5e-3,
        hb_alpha=5e-4, hb_beta=0.9,
        max_iter_fo=2000,
        lbm_kwargs=dict(lam=0.5, eps=1e-8, max_iter=150,
                        B_max=25, tr_radius=2.0, prox_weight=0.5),
    )

    # summary
    print("\n--- Final loss ---")
    for name in ('GD', 'HB', 'LBM'):
        r = results[name]
        last = r['hist']['f_up'][-1] if name == 'LBM' else r['hist']['loss'][-1]
        print(f"  {name:3s}: f = {last:.4e}   ({r['iters']} iter, {r['time']:.2f}s)")

    print("\n--- Final subgradient norm ---")
    for name in ('GD', 'HB', 'LBM'):
        print(f"  {name:3s}: ||g|| = {results[name]['hist']['grad_norm'][-1]:.4e}")

    print("\n--- Time per iteration ---")
    for name in ('GD', 'HB', 'LBM'):
        r = results[name]
        print(f"  {name:3s}: {r['time']/max(r['iters'],1)*1e3:.3f} ms")

    # plotting
    h_gd, h_hb, h_lbm = results['GD']['hist'], results['HB']['hist'], results['LBM']['hist']

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (1) loss vs iterations
    ax = axes[0, 0]
    ax.semilogy(h_gd['loss'], label='GD')
    ax.semilogy(h_hb['loss'], label='Heavy Ball')
    ax.semilogy(h_lbm['f_up'], label='LBM (prox)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Loss $f(\theta_k)$   (log)')
    ax.set_title('(a) Loss vs. iterations')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    # (2) loss vs CPU time
    ax = axes[0, 1]
    ax.semilogy(h_gd['cum_time'], h_gd['loss'], label='GD')
    ax.semilogy(h_hb['cum_time'], h_hb['loss'], label='Heavy Ball')
    lbm_loss = h_lbm['f_up'][1:1 + len(h_lbm['cum_time'])]
    ax.semilogy(h_lbm['cum_time'], lbm_loss, label='LBM (prox)')
    ax.set_xlabel('CPU time [s]')
    ax.set_ylabel(r'Loss $f(\theta_k)$   (log)')
    ax.set_title('(b) Loss vs. CPU time')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    # (3) gradient norm vs iterations
    ax = axes[1, 0]
    ax.semilogy(h_gd['grad_norm'], label='GD')
    ax.semilogy(h_hb['grad_norm'], label='Heavy Ball')
    ax.semilogy(h_lbm['grad_norm'], label='LBM (prox)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'$\|g_k\|$   (log)')
    ax.set_title('(c) Subgradient norm vs. iterations')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    # (4) LBM gap and step-type histogram
    ax = axes[1, 1]
    ax.semilogy(np.abs(h_lbm['gap']) + 1e-14, color='C2',
                label=r'$|\Delta_k| = |f^{up}_k - f^{low}_k|$')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('LBM gap (log)')
    n_s = sum(1 for s in h_lbm['step_type'] if s == 'serious')
    n_n = sum(1 for s in h_lbm['step_type'] if s == 'null')
    ax.set_title(f'(d) LBM optimality gap    (serious {n_s} / null {n_n})')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('nn_comparison.png', dpi=150)
    plt.close()
    print("\nPlot saved: nn_comparison.png")

if __name__ == '__main__':
    run()