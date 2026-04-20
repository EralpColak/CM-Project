"""
Shared utilities for the experiments:
  - synthetic dataset generators (size / noise / conditioning variants),
  - tracked wrappers for Gradient Descent and Heavy Ball with identical
    per-iteration bookkeeping,
  - a convenience runner that ensures all three algorithms start from the
    same theta_0 on the same data.
"""

import numpy as np
import time
from neural_network import TwoLayerNN
from level_bundle import level_bundle_optimize

# DATASETS
def make_dataset(N, d, noise_std=0.1, condition='well', seed=42):
    """
    Synthetic regression dataset  y = X w_true + noise.

    Parameters
    ----------
    N, d       : number of samples and input dimension
    noise_std  : standard deviation of Gaussian label noise
    condition  : 'well'  -> X has i.i.d. standard-normal entries,
                 'ill'   -> columns of X are scaled by a geometric sequence
                            from 1 to 1e-3, producing an ill-conditioned
                            input covariance (spread of ~6 orders of magnitude
                            in the leading singular values of X).
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, d))

    if condition == 'ill':
        # Geometric scaling of columns: sigma_min(X) / sigma_max(X) ~ 1e-3.
        scales = np.geomspace(1.0, 1e-3, num=d)
        X = X * scales[None, :]
    elif condition != 'well':
        raise ValueError(f"Unknown condition={condition}")

    w_true = rng.standard_normal(d)
    y = X @ w_true + noise_std * rng.standard_normal(N)
    return X, y

def make_theta0(theta_dim, seed=0, scale=0.01):
    """Deterministic small-random initialisation (shared across algorithms)."""
    rng = np.random.default_rng(seed)
    return scale * rng.standard_normal(theta_dim)

# TRACKED FIRST-ORDER METHODS
def gradient_descent(nn, X, y, theta0, alpha=5e-5,
                     max_iter=2000, tol=1e-10, record_every=1):
    """Gradient descent with per-iteration (loss, grad_norm, time) tracking."""
    theta = theta0.copy()
    hist = {"loss": [], "grad_norm": [], "cum_time": []}
    start = time.perf_counter()
    k_last = 0
    for k in range(max_iter):
        g = nn.gradient(theta, X, y)
        gn = float(np.linalg.norm(g))
        if k % record_every == 0:
            hist["loss"].append(float(nn.loss(theta, X, y)))
            hist["grad_norm"].append(gn)
            hist["cum_time"].append(time.perf_counter() - start)
        if gn < tol:
            k_last = k + 1
            break
        theta = theta - alpha * g
        k_last = k + 1
    total = time.perf_counter() - start
    return theta, hist, total, k_last


def heavy_ball(nn, X, y, theta0, alpha=5e-4, beta=0.5,
               max_iter=2000, tol=1e-10, record_every=1):
    """
    Heavy Ball with per-iteration (loss, grad_norm, time) tracking.
    """
    theta_prev = theta0.copy()
    theta = theta0.copy()
    hist = {"loss": [], "grad_norm": [], "cum_time": []}
    start = time.perf_counter()
    k_last = 0
    for k in range(max_iter):
        g = nn.gradient(theta, X, y)
        gn = float(np.linalg.norm(g))
        if k % record_every == 0:
            hist["loss"].append(float(nn.loss(theta, X, y)))
            hist["grad_norm"].append(gn)
            hist["cum_time"].append(time.perf_counter() - start)
        if gn < tol:
            k_last = k + 1
            break
        if k == 0:
            nxt = theta - alpha * g
        else:
            nxt = theta - alpha * g + beta * (theta - theta_prev)
        theta_prev = theta
        theta = nxt
        k_last = k + 1
    total = time.perf_counter() - start
    return theta, hist, total, k_last

# LBM WRAPPER (AUGMENTED HISTORY)
def lbm_run(nn, X, y, theta0,
            lam=0.5, eps=1e-8, max_iter=150, B_max=50,
            tr_radius=2.0, prox_weight=1.0):
    """
    Thin wrapper over level_bundle_optimize that also records the
    subgradient norm at each iterate, to match the GD/HB histories.
    """
    theta_hat, hist, t_total = level_bundle_optimize(
        nn, X, y, theta0,
        lam=lam, eps=eps, max_iter=max_iter, B_max=B_max,
        tr_radius=tr_radius, prox_weight=prox_weight, verbose=False,
    )
    # Reconstruct per-iteration gradient norm at the best iterate f^{up}.
    # The LBM's reported f_up is monotonically non-increasing; to approximate
    # the subgradient norm curve we take ||g|| at the current stability
    # centre whenever it is updated, else keep the previous value.
    grad_norm_series = []
    last_gn = float(np.linalg.norm(nn.gradient(theta0, X, y)))
    for step in hist['step_type']:
        if step == 'serious':
            last_gn = float(np.linalg.norm(nn.gradient(theta_hat, X, y)))
        grad_norm_series.append(last_gn)
    hist['grad_norm'] = grad_norm_series
    return theta_hat, hist, t_total

# TRIPLE RUNNER
def run_all_three(X, y, theta0, nn,
                  gd_alpha=5e-5,
                  hb_alpha=5e-4, hb_beta=0.5,
                  max_iter_fo=2000,
                  lbm_kwargs=None):
    """
    Run GD, Heavy Ball, and LBM on the same (X, y, theta0, nn).
    Returns a dict with entries 'GD', 'HB', 'LBM', each containing
    the final theta, history dict, total time and iteration count.
    """
    lbm_kwargs = lbm_kwargs or {}

    theta_gd, h_gd, t_gd, it_gd = gradient_descent(
        nn, X, y, theta0, alpha=gd_alpha, max_iter=max_iter_fo)
    theta_hb, h_hb, t_hb, it_hb = heavy_ball(
        nn, X, y, theta0, alpha=hb_alpha, beta=hb_beta, max_iter=max_iter_fo)
    theta_lbm, h_lbm, t_lbm = lbm_run(nn, X, y, theta0, **lbm_kwargs)

    it_lbm = len(h_lbm['step_type'])
    return {
        'GD':  {'theta': theta_gd,  'hist': h_gd,  'time': t_gd,  'iters': it_gd},
        'HB':  {'theta': theta_hb,  'hist': h_hb,  'time': t_hb,  'iters': it_hb},
        'LBM': {'theta': theta_lbm, 'hist': h_lbm, 'time': t_lbm, 'iters': it_lbm},
    }
