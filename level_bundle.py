import numpy as np
import time
from scipy.optimize import linprog, minimize
from neural_network import TwoLayerNN

# INITIALIZATION
def initialize(nn: TwoLayerNN,
               X: np.ndarray,
               y: np.ndarray,
               theta0: np.ndarray,
               lam=0.5,
               eps=1e-4):
    """
    Initialise all quantities needed by the Level Bundle Method
    """

    if not (0 < lam < 1):
        raise ValueError(f"Lambda must be in (0, 1), got {lam}.")
    if eps <= 0:
        raise ValueError(f"Epsilon must be positive, got {eps}.")

    x1 = theta0.copy()

    # Value of the loss function for weights x1
    f1 = nn.loss(x1, X, y)
    # Subgradient of the loss function with respect to the weights
    g1 = nn.gradient(x1, X, y)

    # Initial bundle B_1 = { (x_1, f(x_1), g_1) }
    bundle = [{'x': x1.copy(), 'f': float(f1), 'g': g1.copy()}]

    f_up = float(f1)
    f_low = f_up - 1.0   # placeholder; will be refined once the LP is bounded
    gap = f_up - f_low

    state = {
        'x':      x1.copy(),
        'lam':    lam,
        'eps':    eps,
        'bundle': bundle,
        'f_up':   f_up,
        'f_low':  f_low,
        'gap':    gap,
    }

    return state

# MODEL & BOUNDS
def cutting_plane_model(bundle: list, x: np.ndarray) -> float:
    """
    Evaluate the cutting-plane model at a point x:
        m_k(x) = max_{j in B_k} { f(x_j) + <g_j, x - x_j> }
    """
    values = [bp['f'] + bp['g'] @ (x - bp['x']) for bp in bundle]
    return float(np.max(values))

def update_upper_bound(f_up: float, f_new: float) -> float:
    """
    Upper bound f_k^up = min_{j <= k} f(x_j)
    """
    return min(f_up, f_new)

def update_lower_bound(bundle: list,
                       n: int,
                       theta_hat: np.ndarray = None,
                       tr_radius: float = 10.0) -> float:
    """
    Update the lower bound on f* by minimising the cutting-plane model
    inside a trust region around the current stability centre:

        f_k^low = min_x  m_k(x)
                  s.t.   ||x - theta_hat||_inf <= tr_radius

    Reformulated as an LP (variable t encodes the max)

        minimise t
        s.t.     g_j^T x - t <= -f_j + g_j^T x_j   for each j in B_k
                 theta_hat_i - R <= x_i <= theta_hat_i + R  for each i.

    Why a trust region? In high dimension the pure cutting-plane model is
    only a local approximation of f. Without a compact search region the
    LP is unbounded whenever 0 is not in the convex hull of the bundle
    subgradients, and even when it is bounded the LP minimum is attained
    very far from theta_hat - producing an unrealistically pessimistic
    f_low and an unreachable level L_k.

    For theta_hat = None (or first iteration) we fall back to a box
    centred at zero with the same radius.
    """
    c = np.zeros(n + 1)
    c[-1] = 1.0

    A_ub = []
    b_ub = []
    for bp in bundle:
        row = np.zeros(n + 1)
        row[:n] = bp['g']
        row[-1] = -1.0
        A_ub.append(row)
        b_ub.append(-bp['f'] + bp['g'] @ bp['x'])

    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)

    if theta_hat is None:
        bounds = [(-tr_radius, tr_radius)] * n + [(None, None)]
    else:
        bounds = [(float(theta_hat[i] - tr_radius),
                   float(theta_hat[i] + tr_radius)) for i in range(n)] \
                 + [(None, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method='highs', options={'disp': False})

    if res.success:
        return float(res.fun)
    return -np.inf

def check_stopping(f_up: float, f_low: float, eps: float) -> tuple:
    """Delta_k = f_up - f_low; return (gap, converged)."""
    gap = f_up - f_low
    return gap, gap <= eps

# QP SUBPROBLEM (STEP 1.1)
def solve_qp_subproblem(bundle: list,
                        theta_hat: np.ndarray,
                        L_k: float,
                        prox_weight: float = 0.0,
                        qp_tol: float = 1e-10,
                        qp_maxiter: int = 300):
    """
    Solve the level-set projection subproblem

        theta_{k+1} = argmin_theta   0.5 * ||theta - theta_hat||^2
                     subject to     m_k(theta) <= L_k                (1)

    with an optional proximal-regularisation mode (prox_weight > 0):

        theta_{k+1} = argmin_theta   m_k(theta)
                                   + 0.5 * prox_weight * ||theta - theta_hat||^2   (2)

    Mode (1) is the standard Level Bundle Method of Lemarechal,
    Nemirovskii & Nesterov (1995): objective = distance to theta_hat,
    constraint = level set of the model. For convex f this yields a
    feasible QP because L_k >= f_low = min m_k.

    Mode (2) is the proximal-bundle variant (Kiwiel, 1985, Ch. 4). It
    replaces the hard constraint on the model by a quadratic penalty.
    We use mode (2) as a fallback for non-convex f, where the level set
    {theta : m_k(theta) <= L_k} can be empty or pathological (the model
    under-approximates f poorly far from theta_hat).

    Mode selection is controlled by prox_weight: 0 --> mode (1), >0 --> mode (2).
    """

    if prox_weight > 0.0:
        # Proximal mode: unconstrained smooth QP on an epigraph LP
        # Introduce t = m_k(theta), unfold max into linear constraints:
        #     minimise  t + (prox_weight/2) * ||theta - theta_hat||^2
        #     s.t.      f_j + g_j^T (theta - x_j) <= t, for each j.
        n = theta_hat.shape[0]

        def objective(v):
            theta = v[:n]
            t = v[n]
            diff = theta - theta_hat
            return t + 0.5 * prox_weight * np.dot(diff, diff)

        def objective_grad(v):
            theta = v[:n]
            grad = np.zeros_like(v)
            grad[:n] = prox_weight * (theta - theta_hat)
            grad[n] = 1.0
            return grad

        constraints = []
        for bp in bundle:
            constraints.append({
                'type': 'ineq',
                'fun':  (lambda v, bp=bp, n=n: v[n] - (bp['f'] + bp['g'] @ (v[:n] - bp['x']))),
                'jac':  (lambda v, bp=bp, n=n: np.concatenate([-bp['g'], [1.0]])),
            })

        # Warm start: theta_hat + model value at theta_hat
        m_val = cutting_plane_model(bundle, theta_hat)
        v0 = np.concatenate([theta_hat, [m_val]])
        res = minimize(
            objective, v0, jac=objective_grad,
            method='SLSQP', constraints=constraints,
            options={'maxiter': qp_maxiter, 'ftol': qp_tol, 'disp': False},
        )
        return res.x[:n], bool(res.success)

    # Standard level-set mode
    def objective(theta):
        diff = theta - theta_hat
        return 0.5 * np.dot(diff, diff)

    def objective_grad(theta):
        return theta - theta_hat

    # SLSQP convention: 'ineq' means fun(theta) >= 0
    # We need L_k - (f_j + g_j^T (theta - x_j)) >= 0
    # Closures bind bp explicitly to avoid the classic late-binding bug
    constraints = []
    for bp in bundle:
        constraints.append({
            'type': 'ineq',
            'fun':  (lambda theta, bp=bp: L_k - (bp['f'] + bp['g'] @ (theta - bp['x']))),
            'jac':  (lambda theta, bp=bp: -bp['g']),
        })

    # theta_hat is typically infeasible (m_k(theta_hat) >= f_up > L_k), so SLSQP projects it onto the level set
    res = minimize(
        objective, theta_hat.copy(),
        jac=objective_grad,
        method='SLSQP',
        constraints=constraints,
        options={'maxiter': qp_maxiter, 'ftol': qp_tol, 'disp': False},
    )

    return res.x, bool(res.success)

# BUNDLE MANAGEMENT (STEP 1.3)
def prune_bundle(bundle: list,
                 theta_hat: np.ndarray,
                 B_max: int) -> list:
    """
    Keep at most B_max bundle elements, with two rules:

    1. The element whose x equals the current stability centre theta_hat
       is always kept. Its linearisation at theta_hat is tight
       (e_j = 0) and the model needs it to be consistent at the centre.

    2. Among the remaining elements, keep the B_max - 1 most recent ones
       (FIFO: drop the oldest null-step cuts). This lets the bundle
       refresh during long stretches of null steps instead of freezing
       on an early set of cuts.

    A sorted-by-linearisation-error heuristic is appealing for convex f
    but in our non-convex setting it can keep the bundle frozen around
    theta_hat while new, informative cuts from rejected candidates are
    discarded. Recency is simpler and empirically more robust here.
    """
    if len(bundle) <= B_max:
        return bundle

    # Locate the centre element, if any
    centre_idx = None
    for i, bp in enumerate(bundle):
        if np.allclose(bp['x'], theta_hat, atol=1e-14):
            centre_idx = i
            break

    if centre_idx is None:
        # No cut at theta_hat: just FIFO keep the last B_max.
        return bundle[-B_max:]

    centre_bp = bundle[centre_idx]
    others = [bp for i, bp in enumerate(bundle) if i != centre_idx]
    # Keep the most recent B_max - 1 non-centre cuts
    kept_others = others[-(B_max - 1):]

    return [centre_bp] + kept_others

# MAIN LOOP (STEP 1.4)
def level_bundle_optimize(nn: TwoLayerNN,
                          X: np.ndarray,
                          y: np.ndarray,
                          theta0: np.ndarray,
                          lam: float = 0.5,
                          eps: float = 1e-4,
                          max_iter: int = 200,
                          B_max: int = 50,
                          tr_radius: float = 5.0,
                          prox_weight: float = 0.0,
                          verbose: bool = False,
                          print_every: int = 10):
    """
    Level Bundle Method applied to
        f(theta) = (1/N) * sum_i || F_theta(x_i) - y_i ||^2 + regulariser

    Parameters:
    nn          : TwoLayerNN
    X, y        : training data
    theta0      : initial parameter vector
    lam         : level parameter lambda in (0, 1)
    eps         : stopping tolerance on the gap Delta_k
    max_iter    : iteration budget
    B_max       : maximum bundle size
    tr_radius   : infinity-norm radius of the trust region around theta_hat
                  used by the LP that computes f_low
    prox_weight : if 0, use the standard LBM (constraint m_k(theta) <= L_k);
                  if > 0, switch to the proximal-bundle variant
                  min_theta m_k(theta) + 0.5 * prox_weight * ||theta - theta_hat||^2.
                  The prox variant is recommended for strongly non-convex f
                  where the level set may be empty or pathological

    Returns:
    theta_hat  : best iterate found (last serious step)
    history    : dict with per-iteration diagnostics
    total_time : wall-clock time in seconds
    """

    state = initialize(nn, X, y, theta0, lam=lam, eps=eps)

    theta_hat = state['x'].copy()
    bundle    = state['bundle']
    f_up      = state['f_up']
    f_low     = state['f_low']
    n         = len(theta0)

    history = {
        'f_up':            [f_up],
        'f_low':           [],
        'gap':             [],
        'L_k':             [],
        'bundle_size':     [len(bundle)],
        'step_type':       [],   # 'serious' | 'null'
        'iter_time':       [],
        'cum_time':        [],
        'qp_success':      [],
        'aggr_grad_norm':  [],   # ‖ĝ_k‖ = ‖Σ λ_j g_j‖; see below
        'grad_norm':       [],   # oracle ‖g_k‖ at the current stability centre
    }

    # Oracle subgradient norm at the current centre. Refreshed on serious
    # steps (centre moves to theta_next, gradient there is g_new), held
    # constant on null steps (centre unchanged).
    last_grad_norm = float(np.linalg.norm(bundle[0]['g']))

    t_total = time.perf_counter()

    for k in range(1, max_iter + 1):
        t_iter = time.perf_counter()

        # 1. Lower bound via LP (trust region around theta_hat)
        # For convex f the LP value would be a valid lower bound on f* and
        # the sequence would be non-decreasing. Our f is non-convex: the LP
        # value is only a descent target, and we recompute it fresh each
        # iteration (no monotonicity). The infinity-norm trust region
        # makes the LP well-posed and the minimum attainable in practice.
        f_low = update_lower_bound(bundle, n=n,
                                   theta_hat=theta_hat,
                                   tr_radius=tr_radius)

        # 2. Gap and stopping test
        gap = f_up - f_low
        history['f_low'].append(f_low)
        history['gap'].append(gap)

        # Converged only when the gap is "positive" and small: a negative
        # gap signals non-convex over-estimation by the LP, not optimality
        if np.isfinite(f_low) and 0.0 <= gap <= eps:
            if verbose:
                print(f"[iter {k}] converged: gap = {gap:.3e} <= eps = {eps}")
            history['iter_time'].append(time.perf_counter() - t_iter)
            history['cum_time'].append(time.perf_counter() - t_total)
            break

        # 3. Level parameter
        # Two regimes:
        #   (a) LP gave f_low < f_up: use the standard formula
        #       L_k = lam*f_up + (1-lam)*f_low.
        #   (b) f_low >= f_up (non-convex over-estimation) or f_low = -inf:
        #       the LP is unreliable at this iteration. Use a modest
        #       descent target L_k = f_up - delta, where delta adapts to
        #       the scale of f_up. This keeps the method progressing
        #       instead of stagnating on L_k = f_up.
        if np.isfinite(f_low) and f_low < f_up:
            L_k = lam * f_up + (1.0 - lam) * f_low
        else:
            delta = (1.0 - lam) * max(abs(f_up), 1e-3)
            L_k = f_up - delta
        history['L_k'].append(L_k)

        # 4. Projection QP (or proximal step if prox_weight > 0)
        theta_next, qp_ok = solve_qp_subproblem(bundle, theta_hat, L_k,
                                                prox_weight=prox_weight)
        history['qp_success'].append(qp_ok)

        # Aggregate subgradient (Clarke-stationarity certificate)
        # The master QP implicitly computes a convex combination of the
        # bundle subgradients, ĝ_k = Σ_j λ_j^* g_j, with Σ λ_j^* = 1
        # By KKT for the proximal variant:
        #     μ (θ_{k+1} - θ̂_k) + ĝ_k = 0        =>  ĝ_k = μ (θ̂_k - θ_{k+1})
        # For the level-set variant the same relation holds with μ replaced by the active
        # Lagrange multiplier on the level constraint (empirically recovered as ĝ_k = (θ̂_k - θ_{k+1}) up to scale)
        # Unlike the oracle subgradient ‖g_k‖, ‖ĝ_k‖ → 0 IS the proper stationarity certificate for
        # non-smooth optimisation: it says that 0 is in the convex hull of the accumulated subgradients,
        # which is the computable approximation of 0 ∈ ∂f(θ̂)
        if prox_weight > 0.0:
            aggr_grad = prox_weight * (theta_hat - theta_next)
        else:
            # Level-set variant: direction θ̂ - θ_next is parallel to ĝ_k (normal to the active
            # face of the level set). Report its norm scaled by the Lagrange multiplier's
            # typical magnitude; for diagnostics a dimensionless approximation is enough
            aggr_grad = (theta_hat - theta_next)
        aggr_norm = float(np.linalg.norm(aggr_grad))
        history['aggr_grad_norm'].append(aggr_norm)

        # 5. Serious vs. null step
        f_new = nn.loss(theta_next, X, y)
        g_new = nn.gradient(theta_next, X, y)

        if prox_weight > 0.0:
            # Proximal variant (Kiwiel, 1985, Ch. 4):
            # accept as serious when f_new achieves a sufficient fraction
            # of the model's predicted descent. Armijo-style with m = 0.1
            m_armijo = 0.1
            m_next = cutting_plane_model(bundle, theta_next)
            predicted_descent = f_up - m_next   # nominal descent delta_k
            actual_descent = f_up - f_new
            # Sufficient descent criterion
            serious_ok = actual_descent >= m_armijo * predicted_descent \
                         and predicted_descent > 0
        else:
            # Standard LBM criterion
            serious_ok = (f_new <= L_k + 1e-8)

        if serious_ok:
            step_type = 'serious'
            theta_hat = theta_next.copy()
            f_up = update_upper_bound(f_up, f_new)
            last_grad_norm = float(np.linalg.norm(g_new))
        else:
            step_type = 'null'
            # theta_hat unchanged; the fresh cut will sharpen the model

        bundle.append({'x': theta_next.copy(),
                       'f': float(f_new),
                       'g': g_new.copy()})

        # 6. Bundle management
        if len(bundle) > B_max:
            bundle = prune_bundle(bundle, theta_hat, B_max)

        # 7. Bookkeeping
        history['f_up'].append(f_up)
        history['bundle_size'].append(len(bundle))
        history['step_type'].append(step_type)
        history['grad_norm'].append(last_grad_norm)
        history['iter_time'].append(time.perf_counter() - t_iter)
        history['cum_time'].append(time.perf_counter() - t_total)

        if verbose and (k % print_every == 0 or k == 1):
            print(f"[iter {k:4d}] f_up={f_up:.6e}  f_low={f_low: .3e}  "
                  f"gap={gap: .2e}  step={step_type:7s}  |B|={len(bundle):3d}  "
                  f"qp_ok={qp_ok}")

    total_time = time.perf_counter() - t_total
    return theta_hat, history, total_time

# DEMO
if __name__ == "__main__":

    np.random.seed(42)

    # Small problem to eyeball the behaviour quickly
    d, m, n_samples = 10, 20, 300
    X = np.random.randn(n_samples, d)
    w = np.random.randn(d)
    y = X @ w + 0.1 * np.random.randn(n_samples)

    nn = TwoLayerNN(d=d, m=m, lam=1e-3)
    theta_dim = m * d + m + m + 1
    theta0 = 0.01 * np.random.randn(theta_dim)

    theta_hat, history, t_total = level_bundle_optimize(
        nn, X, y, theta0,
        lam=0.5, eps=1e-4,
        max_iter=80, B_max=50,
        verbose=True, print_every=5,
    )

    n_serious = sum(1 for s in history['step_type'] if s == 'serious')
    n_null    = sum(1 for s in history['step_type'] if s == 'null')

    print("\n===== Summary =====")
    print(f"  iterations      : {len(history['step_type'])}")
    print(f"  serious / null  : {n_serious} / {n_null}")
    print(f"  final f_up      : {history['f_up'][-1]:.6e}")
    print(f"  final gap       : {history['gap'][-1]:.3e}")
    print(f"  wall-clock time : {t_total:.3f} s")