# CM Project — Code

First-Order Optimization Algorithms for Non-Smooth Neural Network Training
Marcin Czarnecki (724616) · Eralp Colak (716712)
Università di Pisa, AY 2025/2026

## Requirements

    Python 3.9+
    numpy, scipy, matplotlib

## File overview

Core modules:

    neural_network.py        TwoLayerNN: forward, loss, gradient (backprop through ReLU,
                             with σ'(0) = 0 convention).
    level_bundle.py          Level Bundle Method (full implementation):
                              - level-set and proximal variants
                              - LP for f_low with infinity-norm trust region
                              - QP via SLSQP
                              - FIFO bundle pruning with centre preservation
                              - aggregate-subgradient norm ‖ĝ_k‖ tracking
                                (KKT-derived stationarity certificate)
    experiment_utils.py      Shared dataset generators, tracked GD/HB wrappers,
                             and the run_all_three helper that ensures identical
                             theta_0 across algorithms.

Experiment scripts (each writes one or more PNG plots):

    gradient_check.py        Finite-difference verification of TwoLayerNN.gradient.
                             Relative error ~1e-9.

    experiments_quadratic.py GD and HB on a strongly convex quadratic; checks
                             that empirical convergence rates match Polyak's
                             theoretical (κ−1)/(κ+1) and (√κ−1)/(√κ+1) to three
                             digits.

    experiments_convex.py    LBM correctness check on the convex non-smooth
                             problem min ‖A θ − b‖₁. The reference optimum is
                             obtained by a secondary LP. Compares LBM against
                             two tuned subgradient baselines (Polyak step,
                             diminishing step). LBM reaches relative gap below
                             10⁻¹³.

    nn_experiment.py         Main four-panel comparison of GD, Heavy Ball and
                             LBM on the medium NN instance (Section 5.1 of the
                             report).

    experiments_scaling.py   Phase 2: problem size, noise level, and conditioning
                             sweeps. Generates Figures 2–4 of the report.

    experiments_sensitivity.py   Phase 3: hyperparameter sensitivity for each
                                 optimiser (α for GD, β for HB, λ / B_max / μ
                                 for LBM). Generates Figures 5–9.

## Data

All experiments use synthetic data generated on the fly — no files are
read from disk. The main NN experiments share a single function:

    experiment_utils.make_dataset(N, d, noise_std=0.1, condition='well', seed=42)

which produces a linear-regression instance

    X ∈ R^{N×d},   w_true ∈ R^{d},   y = X w_true + noise_std · ξ,   ξ ~ N(0, I)

with the seed fixed at 42 for reproducibility. The `condition='ill'`
option additionally scales the columns of X by a geometric sequence
from 1 down to 10⁻³, giving an ill-conditioned input covariance.

The convex and quadratic sanity-check experiments
(`experiments_convex.py`, `experiments_quadratic.py`) build their own
problem instances locally — see the top of each script.

## How to run

Approximate runtime on an ordinary CPU:

    python gradient_check.py           #  < 1 s
    python experiments_quadratic.py    #  ~ 1 s
    python experiments_convex.py       #  ~ 10 s
    python nn_experiment.py            #  ~ 10 s
    python experiments_sensitivity.py  #  ~ 3 min
    python experiments_scaling.py      #  ~ 5 min

Each script saves PNG plots in the working directory.

## Hyperparameters used in the main comparison (Section 4.5 of the report)

    Gradient Descent : α = 5 · 10⁻² (fixed step)
    Heavy Ball       : α = 1 · 10⁻², β = 0.9
    Level Bundle Method
                     : λ = 0.5
                       trust-region radius R = 2
                       proximal weight μ = 0.5
                       B_max = 25
                       eps  = 1 · 10⁻¹⁰
                       max_iter = 150
    First-order budget : max_iter = 2000

All comparisons start from the same θ₀ (seed 0, scale 10⁻²).

## Key implementation notes

QP subproblem (level_bundle.py: solve_qp_subproblem)
   Solved with scipy.optimize.minimize, method SLSQP. The constraint
   callables are constructed via a default-argument idiom
   (`lambda θ, bp=bp: …`) to avoid the standard Python late-binding
   pitfall when capturing loop variables.

Lower bound (level_bundle.py: update_lower_bound)
   The LP min_θ m_k(θ) is solved with scipy.optimize.linprog (HiGHS).
   An infinity-norm trust region around θ̂_k keeps the LP bounded; without
   it the cutting-plane model is unbounded below in high dimension.

Aggregate subgradient (level_bundle.py: stored as 'aggr_grad_norm')
   Computed from the proximal-QP KKT identity ĝ_k = μ (θ̂_k − θ_{k+1}).
   This is the proper stationarity certificate for non-smooth
   optimisation: the oracle norm ‖g_k‖ does NOT in general go to zero
   at a stationary point, but ‖ĝ_k‖ does.

Bundle pruning (level_bundle.py: prune_bundle)
   FIFO on non-centre cuts, with the cut at the current stability centre
   always preserved. Tested against a linearisation-error heuristic
   which interacts poorly with long stretches of null steps.