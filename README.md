# CM Project — Code

First-Order Optimization Algorithms for Non-Smooth Neural Network Training
Marcin Czarnecki (724616) · Eralp Colak (716712)

## Requirements

    Python 3.9+
    numpy, scipy, matplotlib

## File overview

Core modules

    neural_network.py        TwoLayerNN : forward, loss, gradient (backprop through ReLU)
    heavy_ball_optimizer.py  Standalone Heavy Ball (kept for gradient_check import)
    level_bundle.py          Level Bundle Method (full implementation)
    experiment_utils.py      Shared dataset generators, tracked GD/HB wrappers,
                             and the run_all_three helper. Ensures identical
                             theta_0 across algorithms and unified history format.

Experiments

    nn_experiment.py              Main three-way comparison (GD vs HB vs LBM)
                                  on the medium NN instance. Produces the
                                  four-panel diagnostic figure.

    experiments_scaling.py        Phase 2 : problem-size, noise-level and
                                  conditioning sweeps.

    experiments_sensitivity.py    Phase 3 : hyperparameter sensitivity of
                                  each optimiser (alpha, beta, lambda, B_max,
                                  proximal weight).

    experiments_quadratic.py      Verifies the theoretical convergence rates
                                  of GD and Heavy Ball on a strongly convex
                                  quadratic against their empirical rates.

    experiments_convex.py         Sanity check on a convex non-smooth problem
                                  min ||A theta - b||_1. The LP-verified
                                  optimum f* is recovered by LBM to ~1%.

    gradient_check.py             Finite-difference check of TwoLayerNN.gradient.
    test.py                       Miscellaneous scratch.

## How to run

Runtime is on an ordinary CPU. Order of increasing wall-clock cost:

    python gradient_check.py           #  < 1 s
    python experiments_quadratic.py    #  ~ 1 s
    python experiments_convex.py       #  ~ 10 s
    python nn_experiment.py            #  ~ 10 s
    python experiments_sensitivity.py  #  ~ 3 min
    python experiments_scaling.py      #  ~ 5 min

Each experiment writes PNG plots to the current directory.

## Level Bundle Method — implementation notes

The implementation in level_bundle.py follows the plan in Section 2.3 of
the report. Key design choices:

1. QP subproblem (solve_qp_subproblem)
   Solved via scipy.optimize.minimize with method 'SLSQP'. Two modes:

   - Level-set mode (prox_weight = 0) :
       minimise   0.5 * ||theta - theta_hat||^2
       s.t.       m_k(theta) <= L_k
     This is the standard variant of Lemarechal, Nemirovskii & Nesterov
     (1995). For convex f the feasible set is non-empty because
     L_k >= f_low = min m_k.

   - Proximal mode (prox_weight = mu > 0) :
       minimise   m_k(theta) + 0.5 * mu * ||theta - theta_hat||^2
     This is the proximal-bundle variant (Kiwiel, 1985, Ch. 4).
     For strongly non-convex f the level set can be empty or pathological;
     the proximal penalty is the standard fallback.

   Step-acceptance test:
   - Level-set mode : f_new <= L_k + tol  =>  serious step
   - Proximal mode  : Armijo-style sufficient decrease against the
                      model's predicted descent (m = 0.1)

2. Lower bound (update_lower_bound)
   min_theta m_k(theta) is computed by LP (scipy.optimize.linprog, HiGHS
   solver). An infinity-norm trust region around theta_hat is added to the
   LP to keep it well-posed: without it, the piecewise-linear model is
   unbounded below whenever 0 is not in the convex hull of the bundle
   subgradients.

3. Bundle management (prune_bundle)
   FIFO on non-centre elements, with the current stability centre always
   preserved (its cut is mathematically required for the model to be
   consistent at theta_hat).

## Main experimental findings

MEDIUM NN instance (N=500, d=20, m=20, theta in R^441):
    GD  : f = 9.9e-02   (2000 iter,  0.4 s)
    HB  : f = 9.9e-02   (2000 iter,  0.4 s)
    LBM : f = 1.3e-02   ( 150 iter,  6.1 s)

    final subgradient norm : GD 0.11,  HB 0.12,  LBM 8.6e-3

LBM reaches the lowest loss and lowest subgradient norm --- the latter is
the practical stationarity indicator. Heavy Ball closes the iteration
gap against GD when beta is tuned (see sens_HB_beta.png): beta=0.95
drops the final loss from 8.1 to 0.025.

CONVEX SANITY CHECK (min ||A theta - b||_1, n=30, m=80):
    Reference LP optimum f* = 4.96
    LBM (prox)           : 5.02   (gap to f* ~ 1.1%)
    Plain subgradient    : 43.2   (stagnates far from optimum)

Confirms that the implementation is correct in the setting where the
theory of Lemarechal et al. (1995, Thm 3.1) applies.

SCALING : see scaling_size.png, scaling_noise.png, scaling_conditioning.png.
  - Per-iteration cost of LBM grows steeply with theta_dim (QP/LP cost
    dominates).
  - Noise level barely affects final loss ordering between algorithms.
  - Ill-conditioning flattens all three algorithms to similar losses,
    suggesting the optimiser is no longer the bottleneck there.

SENSITIVITY : see sens_GD_alpha.png, sens_HB_beta.png,
sens_LBM_lambda.png, sens_LBM_Bmax.png, sens_LBM_prox.png.
  - GD step size : from 1e-5 to 5e-3 spans two orders of magnitude in
    final loss.
  - HB momentum  : beta = 0 is worst (no acceleration), beta = 0.95 best.
  - LBM lambda   : largely inactive in proximal mode (the Armijo test does
    not depend on L_k); we run this sweep in level-set mode.
  - LBM B_max    : per-iteration time grows linearly; larger bundle can
    preserve outdated cuts and hurt accuracy.
  - LBM mu       : clear sweet spot at mu ~ 0.5 -- 1; too small -> oversized
    steps, too large -> negligible motion.