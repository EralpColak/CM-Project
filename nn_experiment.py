"""
Main three-way comparison of Gradient Descent, Heavy Ball and the
Level Bundle Method on the NN regression problem.

All three algorithms:
  - minimise the identical loss f(theta) defined in neural_network.py,
  - start from the same theta_0,
  - use hyperparameters tuned via the sensitivity sweeps in
    experiments_sensitivity.py,
  - are tracked with per-iteration (loss, grad_norm, cumulative CPU time).

Plots use the relative suboptimality  (f(theta_k) - f_min) / |f_min|
where f_min is the best value achieved by any of the three algorithms.
For the LBM we additionally report the aggregate-subgradient norm
‖ĝ_k‖ from the master QP, which is the proper non-smooth stationarity
certificate: ‖ĝ_k‖ → 0 means that 0 is (approximately) in the convex
hull of the accumulated subgradients, i.e. 0 ∈ ∂f(θ̂) at the limit.
The oracle norm ‖g_k‖ does NOT have this property for non-smooth f
(standard counter-example: f(x)=|x| at x=0 returns ±1 from the oracle
but the minimum is there).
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

    # Tuned hyperparameters
    results = run_all_three(
        X, y, theta0, nn,
        gd_alpha=5e-2,
        hb_alpha=1e-2, hb_beta=0.9,
        max_iter_fo=2000,
        lbm_kwargs=dict(lam=0.5, eps=1e-10, max_iter=150,
                        B_max=25, tr_radius=2.0, prox_weight=0.5),
    )

    h_gd, h_hb, h_lbm = results['GD']['hist'], results['HB']['hist'], results['LBM']['hist']

    # Compute reference f_min: best value reached by any algorithm
    f_gd_min  = min(h_gd['loss'])
    f_hb_min  = min(h_hb['loss'])
    f_lbm_min = min(h_lbm['f_up'])
    f_min = min(f_gd_min, f_hb_min, f_lbm_min)

    # Summary
    print("\n--- Final values ---")
    for name, hist_key in [('GD', 'loss'), ('HB', 'loss'), ('LBM', 'f_up')]:
        r = results[name]
        last = r['hist'][hist_key][-1]
        rel = (last - f_min) / abs(f_min) if abs(f_min) > 0 else last - f_min
        print(f"  {name:3s}: f={last:.4e}  rel. to f_min={rel:.3e}  "
              f"iters={r['iters']}  time={r['time']:.2f}s")

    print(f"\n  f_min (best of the three) = {f_min:.6e}")

    print("\n--- Final oracle subgradient norm ‖g_k‖ ---")
    for name in ('GD', 'HB', 'LBM'):
        print(f"  {name:3s}: ||g|| = {results[name]['hist']['grad_norm'][-1]:.4e}")

    print("\n--- LBM aggregate-subgradient norm ‖ĝ_k‖ (stationarity certificate) ---")
    print(f"  initial : {h_lbm['aggr_grad_norm'][0]:.4e}")
    print(f"  final   : {h_lbm['aggr_grad_norm'][-1]:.4e}")
    print(f"  minimum : {min(h_lbm['aggr_grad_norm']):.4e}")

    print("\n--- Euclidean distance between final iterates ---")
    t_gd, t_hb, t_lbm = results['GD']['theta'], results['HB']['theta'], results['LBM']['theta']
    print(f"  ||θ_GD  − θ_HB ||  = {np.linalg.norm(t_gd  - t_hb ):.3e}")
    print(f"  ||θ_GD  − θ_LBM||  = {np.linalg.norm(t_gd  - t_lbm):.3e}")
    print(f"  ||θ_HB  − θ_LBM||  = {np.linalg.norm(t_hb  - t_lbm):.3e}")
    print("  (non-zero distances suggest the algorithms converge to")
    print("   distinct stationary points of the non-convex f.)")

    print("\n--- Time per iteration ---")
    for name in ('GD', 'HB', 'LBM'):
        r = results[name]
        print(f"  {name:3s}: {r['time']/max(r['iters'],1)*1e3:.3f} ms")

    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    EPS = 1e-16  # floor for log plot

    # Relative suboptimality for each algorithm
    gd_rel  = (np.array(h_gd['loss'])  - f_min) / abs(f_min) + EPS
    hb_rel  = (np.array(h_hb['loss'])  - f_min) / abs(f_min) + EPS
    lbm_rel = (np.array(h_lbm['f_up']) - f_min) / abs(f_min) + EPS

    # Reasonable y-axis limits: ignore the machine-epsilon dip of
    # whichever algorithm happens to hit f_min exactly at the last step.
    # Lower bound at 1e-3, upper bound at 10
    ylim_lo, ylim_hi = 1e-3, 50

    # (1) relative suboptimality vs iterations
    ax = axes[0, 0]
    ax.semilogy(gd_rel,  label='GD')
    ax.semilogy(hb_rel,  label='Heavy Ball')
    ax.semilogy(lbm_rel, label='LBM (prox)')
    ax.set_ylim(ylim_lo, ylim_hi)
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'$(f(\theta_k) - f_{min}) / |f_{min}|$   (log)')
    ax.set_title('(a) Relative suboptimality vs. iterations')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    # (2) relative suboptimality vs CPU time
    ax = axes[0, 1]
    ax.semilogy(h_gd['cum_time'],  gd_rel[:len(h_gd['cum_time'])],  label='GD')
    ax.semilogy(h_hb['cum_time'],  hb_rel[:len(h_hb['cum_time'])],  label='Heavy Ball')
    # LBM f_up has one extra entry (initial); align with cum_time
    ax.semilogy(h_lbm['cum_time'], lbm_rel[1:1+len(h_lbm['cum_time'])], label='LBM (prox)')
    ax.set_ylim(ylim_lo, ylim_hi)
    ax.set_xlabel('CPU time [s]')
    ax.set_ylabel(r'$(f(\theta_k) - f_{min}) / |f_{min}|$   (log)')
    ax.set_title('(b) Relative suboptimality vs. CPU time')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    # (3) aggregate subgradient norm for LBM
    ax = axes[1, 0]
    aggr = np.array(h_lbm['aggr_grad_norm']) + EPS
    ax.semilogy(aggr, color='C2', label=r'LBM  $\|\hat g_k\|$  (aggregate)')
    # For reference, also show the oracle ||g|| for LBM
    oracle = np.array(h_lbm['grad_norm']) + EPS
    ax.semilogy(oracle, color='C2', ls='--', alpha=0.5,
                label=r'LBM  $\|g_k\|$  (oracle, for reference)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('subgradient norm  (log)')
    ax.set_title(r'(c) LBM stationarity certificate:  $\|\hat g_k\| \to 0$')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    # (4) LBM optimality gap Δ_k
    ax = axes[1, 1]
    ax.semilogy(np.abs(h_lbm['gap']) + EPS, color='C2',
                label=r'$|\Delta_k| = |f^{up}_k - f^{low}_k|$')
    n_s = sum(1 for s in h_lbm['step_type'] if s == 'serious')
    n_n = sum(1 for s in h_lbm['step_type'] if s == 'null')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('LBM gap (log)')
    ax.set_title(f'(d) LBM optimality gap   (serious {n_s} / null {n_n})')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('nn_comparison.png', dpi=150)
    plt.close()
    print("\nPlot saved: nn_comparison.png")

if __name__ == '__main__':
    run()