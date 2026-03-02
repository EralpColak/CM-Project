import numpy as np
from neural_network import TwoLayerNN


def generate_small_dataset(n=5, d=4, seed=0):
    np.random.seed(seed)
    X = np.random.randn(n, d)
    true_w = np.random.randn(d)
    y = X @ true_w
    return X, y


def finite_difference_gradient(nn, theta, X, y, eps=1e-6):

    grad_numeric = np.zeros_like(theta)

    for i in range(len(theta)):

        theta_plus = theta.copy()
        theta_minus = theta.copy()

        theta_plus[i] += eps
        theta_minus[i] -= eps

        f_plus = nn.loss(theta_plus, X, y)
        f_minus = nn.loss(theta_minus, X, y)

        grad_numeric[i] = (f_plus - f_minus) / (2 * eps)

    return grad_numeric


def run_gradient_check():

    d = 4
    m = 3
    lam = 1e-3

    X, y = generate_small_dataset()

    nn = TwoLayerNN(d=d, m=m, lam=lam)

    theta_dim = m*d + m + m + 1

    # Küçük initialization (çok önemli)
    theta = 0.01 * np.random.randn(theta_dim)

    grad_analytic = nn.gradient(theta, X, y)
    grad_numeric = finite_difference_gradient(nn, theta, X, y)

    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = np.linalg.norm(grad_numeric)

    relative_error = diff / (denom + 1e-12)

    print("||g_analytic - g_numeric|| =", diff)
    print("Relative error =", relative_error)


if __name__ == "__main__":
    run_gradient_check()