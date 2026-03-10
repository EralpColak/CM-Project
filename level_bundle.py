import numpy as np
from scipy.optimize import linprog
from neural_network import TwoLayerNN


#Initialise all quantities needed by the Level Bundle Method
def initialize(nn: TwoLayerNN, 
               X: np.ndarray, 
               y: np.ndarray,
               theta0: np.ndarray,
               lam = 0.5,
               eps = 1e-4):

    if not (0 < lam < 1):
        raise ValueError(f"Lambda must be in (0, 1), got {lam}.")
    if eps <= 0:
        raise ValueError(f"Epsilon must be positive, got {eps}.")

    x1 = theta0.copy()

    # Calculates the current value of the loss function for weights x1
    f1 = nn.loss(x1, X, y)
    # Calculates the gradient or subgradient of the loss function with respect to the weights
    g1 = nn.gradient(x1, X, y)

    # Bundle B_1 = { (x_1, f(x_1), g_1) }
    bundle = [{'x': x1.copy(), 'f': float(f1), 'g': g1.copy()}]

    # Upper bound
    f_up = float(f1)

    # Lower bound
    f_low = f_up - 1.0

    gap = f_up - f_low

    state = {
        'x':      x1.copy(),    # current iteration x_k
        'lam':    lam,          # lambda parameter (0 < lam < 1)
        'eps':    eps,          # epsilon parameter (eps <= 0)
        'bundle': bundle,       # list of dictionaries {'x': ..., 'f': ..., 'g': ...}
        'f_up':   f_up,         # est (lowest) function value seen so far
        'f_low':  f_low,        # lower bound on f*
        'gap':    gap,          # f_up − f_low
    }

    print("===== Initialization =====")
    print(f"  lambda      = {lam}")
    print(f"  epsilon      = {eps}")
    print(f"  f(x_1) = {f_up:.6f}")
    print(f"  f_up   = {f_up:.6f}")
    print(f"  f_low  = {f_low:.6f}")
    print(f"  gap    = {gap:.6f}")
    print(f"  |B_1|  = {len(bundle)}")

    return state


def cutting_plane_model(bundle: list, x: np.ndarray) -> float:
    """
    Evaluate the cutting-plane model at a point x
        f_k^M(x) = max_{j ∈ B_k} { f(x_j) + <g_j, x − x_j> }

    This is a convex, piecewise-linear lower approximation of f
        f_k^M(x) ≤ f(x)  for all x  (when f is convex)

    Return:
    float — value of f_k^M(x)
    """
    values = [bp['f'] + bp['g'] @ (x - bp['x']) for bp in bundle]
    return float(np.max(values))


def update_upper_bound(f_up: float, f_new: float) -> float:
    """
    Update the upper bound on f* (the upper bound is non-increasing)
        f_k^up = min_{j = 1, …, k} f(x_j)

    Return:
    float — updated upper bound
    """
    return min(f_up, f_new)


def update_lower_bound(bundle: list, n: int) -> float:
    """
    Update the lower bound on f* by minimising the cutting-plane model:

        f_k^low = min_{x ∈ R^n} f_k^M(x)
                = min_{x, t}  t
                  s.t.  f(x_j) + <g_j, x − x_j> ≤ t   for all j ∈ B_k

    Reformulated as a Linear Programme (LP):

        variables : v = [x  (n), t (1)]
        minimise  : c^T v = t
        s.t.      : −g_j^T x + t ≥ f(x_j) − g_j^T x_j   for each j

    Solved with scipy.optimize.linprog (simplex / HiGHS)

    Return:
    float — updated lower bound f_k^low
    """

    # Minimise t  →  c = [0, …, 0, 1]
    c = np.zeros(n + 1)
    c[-1] = 1.0

    # Constraints (in linprog form  A_ub @ v ≤ b_ub):
    #   g_j^T x − t ≤ −f(x_j) + g_j^T x_j
    A_ub = []
    b_ub = []
    for bp in bundle:
        row = np.zeros(n + 1)
        row[:n] = bp['g']        # coefficient of x
        row[-1] = -1.0           # coefficient of t
        A_ub.append(row)
        b_ub.append(-bp['f'] + bp['g'] @ bp['x'])

    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)

    # Calculating the lower bound of f_low by minimising the cutting-plane model
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (n + 1),
                  method='highs', options={'disp': False})

    if res.success:
        # Return the minimum value t, which is the new lower bound (f_low).
        return float(res.fun)
    else:
        # If LP fails, keep the previous lower bound (handled by caller)
        return -np.inf


def check_stopping(f_up: float, f_low: float, eps: float) -> tuple:
    """
    Compute the optimality gap and check the stopping criterion:

        Δ_k = f_k^up − f_k^low  ≤  ε   →  converged

    Return:
    gap       : float — Δ_k = f_up − f_low
    converged : bool  — True if Δ_k ≤ ε
    """

    gap = f_up - f_low
    # Return the value of the gap and information (True/False) whether we are within the eps tolerance
    return gap, gap <= eps


if __name__ == "__main__":

    np.random.seed(42)

    # Problem setup
    d, m, n_samples = 10, 20, 300
    X = np.random.randn(n_samples, d)
    w = np.random.randn(d)
    y = X @ w + 0.1 * np.random.randn(n_samples)

    nn = TwoLayerNN(d=d, m=m, lam=1e-3)
    theta_dim = m * d + m + m + 1
    theta0 = 0.01 * np.random.randn(theta_dim)

    # Initialization
    state = initialize(nn, X, y, theta0, lam=0.5, eps=1e-4)

    # Evaluate the cutting-plane model at x_1 itself
    f_model = cutting_plane_model(state['bundle'], state['x'])
    print(f"\n=== Cutting-Plane Model ===")
    print(f"  f_1^M(x_1) = {f_model:.6f}  (should equal f(x_1) for |B|=1)")

    # Update bounds (with the single initial point)
    f_low_new = update_lower_bound(state['bundle'], n=len(theta0))
    state['f_low'] = max(state['f_low'], f_low_new)
    state['f_up']  = update_upper_bound(state['f_up'], state['bundle'][0]['f'])

    print(f"\n=== Bound Update ===")
    print(f"  f_up  = {state['f_up']:.6f}")
    print(f"  f_low = {state['f_low']:.6f}")

    # Step 3 — Stopping criterion
    gap, converged = check_stopping(state['f_up'], state['f_low'], state['eps'])
    state['gap'] = gap

    print(f"\n=== Stopping Criterion ===")
    print(f"  gap = f_up − f_low = {gap:.6f}")
    print(f"  epsilon = {state['eps']}")
    print(f"  Converged: {converged}")