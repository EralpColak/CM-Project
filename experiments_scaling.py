"""
Scaling experiment (Phase 2): run all three algorithms on a grid of
problem sizes, noise levels and conditioning regimes. Reports final
loss, iteration count, wall-clock time and time per iteration.

This answers the professors' question on how the algorithms scale on
realistic-size instances and how they react to badly conditioned data.
"""

import numpy as np
import matplotlib.pyplot as plt

from neural_network import TwoLayerNN
from experiment_utils import make_dataset, make_theta0, run_all_three


def run_one(N, d, noise_std, condition, m=20, verbose=True):
    """Run GD / HB / LBM on one problem configuration."""
    nn = TwoLayerNN(d=d, m=m, lam=1e-3)
    theta_dim = m*d + m + m + 1
    X, y = make_dataset(N=N, d=d, noise_std=noise_std,
                        condition=condition, seed=42)
    theta0 = make_theta0(theta_dim, seed=0)

    # Iteration budget. Each LBM iteration is substantially more expensive
    # than a GD/HB iteration, so a smaller budget gives comparable wall-clock times.
    max_iter_fo  = 2000
    max_iter_lbm = 150

    # Tuned hyperparameters
    results = run_all_three(
        X, y, theta0, nn,
        gd_alpha=5e-2,
        hb_alpha=1e-2, hb_beta=0.9,
        max_iter_fo=max_iter_fo,
        lbm_kwargs=dict(lam=0.5, eps=1e-10, max_iter=max_iter_lbm,
                        B_max=25, tr_radius=2.0, prox_weight=0.5),
    )

    # Compute f_min for relative gap
    f_min = min(min(results['GD']['hist']['loss']),
                min(results['HB']['hist']['loss']),
                min(results['LBM']['hist']['f_up']))
    for name in ('GD', 'HB', 'LBM'):
        results[name]['f_min'] = f_min

    if verbose:
        tag = f"N={N:>5}  d={d:>3}  sigma={noise_std}  cond={condition:4s}"
        print(f"  {tag}  theta_dim={theta_dim}  f_min={f_min:.3e}")
        for name in ('GD', 'HB', 'LBM'):
            r = results[name]
            last = r['hist']['f_up'][-1] if name == 'LBM' else r['hist']['loss'][-1]
            rel = (last - f_min) / abs(f_min) if abs(f_min) > 1e-30 else 0.0
            print(f"    {name:3s}: f={last:.3e}  rel={rel:.2e}  "
                  f"iters={r['iters']:>4}  t={r['time']:6.2f}s  "
                  f"t/it={r['time']/max(r['iters'],1)*1e3:7.3f} ms")
    return results

# SIZE SCALING
def size_scaling():
    print("\n========== PHASE 2a  |  SIZE SCALING ==========\n")

    sizes = [
        ('small',  100,  10),
        ('medium', 500,  30),
        ('large',  2000, 60),
    ]
    all_results = {}
    for name, N, d in sizes:
        print(f"[{name.upper()}]")
        all_results[name] = run_one(N=N, d=d, noise_std=0.1,
                                    condition='well', m=20)
        print()

    # Summary plot: final loss vs theta_dim for each algorithm.
    theta_dims, losses = {'GD': [], 'HB': [], 'LBM': []}, {'GD': [], 'HB': [], 'LBM': []}
    cpu_times = {'GD': [], 'HB': [], 'LBM': []}
    dims = []
    for name, N, d in sizes:
        m = 20
        dims.append(m*d + m + m + 1)
        for algo in ('GD', 'HB', 'LBM'):
            r = all_results[name][algo]
            last = r['hist']['f_up'][-1] if algo == 'LBM' else r['hist']['loss'][-1]
            losses[algo].append(last)
            cpu_times[algo].append(r['time'])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for algo, marker in [('GD', 'o'), ('HB', 's'), ('LBM', '^')]:
        ax.loglog(dims, losses[algo], marker+'-', label=algo)
    ax.set_xlabel(r'problem dim  $\dim(\theta)$')
    ax.set_ylabel('final loss   (log)')
    ax.set_title('Final loss vs. problem dimension')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)

    ax = axes[1]
    for algo, marker in [('GD', 'o'), ('HB', 's'), ('LBM', '^')]:
        ax.loglog(dims, cpu_times[algo], marker+'-', label=algo)
    ax.set_xlabel(r'problem dim  $\dim(\theta)$')
    ax.set_ylabel('total CPU time [s]   (log)')
    ax.set_title('Total CPU time vs. problem dimension')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig('scaling_size.png', dpi=150)
    plt.close()
    print("Plot saved: scaling_size.png\n")
    return all_results


# NOISE SCALING
def noise_scaling():
    print("\n========== PHASE 2b  |  NOISE SCALING ==========\n")

    noise_levels = [0.01, 0.1, 0.5, 1.0]
    all_results = {}
    for sig in noise_levels:
        print(f"[sigma={sig}]")
        all_results[sig] = run_one(N=500, d=20, noise_std=sig,
                                   condition='well', m=20)
        print()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo, marker in [('GD', 'o'), ('HB', 's'), ('LBM', '^')]:
        vals = []
        for sig in noise_levels:
            r = all_results[sig][algo]
            last = r['hist']['f_up'][-1] if algo == 'LBM' else r['hist']['loss'][-1]
            vals.append(last)
        ax.semilogy(noise_levels, vals, marker+'-', label=algo)
    ax.set_xlabel(r'noise std  $\sigma$')
    ax.set_ylabel('final loss   (log)')
    ax.set_title('Final loss vs. noise level (fixed problem size)')
    ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig('scaling_noise.png', dpi=150)
    plt.close()
    print("Plot saved: scaling_noise.png\n")

# CONDITIONING COMPARISON
def conditioning_comparison():
    print("\n========== PHASE 2c  |  CONDITIONING ==========\n")

    all_results = {}
    for cond in ('well', 'ill'):
        print(f"[condition={cond}]")
        all_results[cond] = run_one(N=500, d=20, noise_std=0.1,
                                    condition=cond, m=20)
        print()

    # Per-iteration relative-suboptimality curves (well vs ill)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, cond in zip(axes, ('well', 'ill')):
        h = all_results[cond]
        f_min = h['GD']['f_min']  # shared across algos in this instance
        EPS = 1e-16
        ax.semilogy((np.array(h['GD']['hist']['loss'])  - f_min) / abs(f_min) + EPS,
                    label='GD')
        ax.semilogy((np.array(h['HB']['hist']['loss'])  - f_min) / abs(f_min) + EPS,
                    label='Heavy Ball')
        ax.semilogy((np.array(h['LBM']['hist']['f_up']) - f_min) / abs(f_min) + EPS,
                    label='LBM (prox)')
        ax.set_ylim(1e-4, 1e3)
        ax.set_xlabel('Iteration')
        ax.set_ylabel(r'$(f - f_{min}) / |f_{min}|$  (log)')
        ax.set_title(f'Conditioning = "{cond}"')
        ax.legend(); ax.grid(True, which='both', ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig('scaling_conditioning.png', dpi=150)
    plt.close()
    print("Plot saved: scaling_conditioning.png\n")

if __name__ == '__main__':
    size_scaling()
    noise_scaling()
    conditioning_comparison()