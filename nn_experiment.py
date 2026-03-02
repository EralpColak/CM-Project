import numpy as np
import matplotlib.pyplot as plt
import time
from neural_network import TwoLayerNN
from heavy_ball_optimizer import heavy_ball


# ============================================================
# Gradient Descent
# ============================================================
def gradient_descent(grad_func,
                     loss_func,
                     theta0,
                     args=(),
                     alpha=5e-5,
                     max_iter=5000,
                     tol=1e-8):

    theta = theta0.copy()
    history = {"grad_norm": [], "loss": []}

    start = time.perf_counter()

    for k in range(max_iter):

        g = grad_func(theta, *args)
        grad_norm = np.linalg.norm(g)
        loss_val = loss_func(theta, *args)

        history["grad_norm"].append(grad_norm)
        history["loss"].append(loss_val)

        if grad_norm < tol:
            break

        theta = theta - alpha * g

    total_time = time.perf_counter() - start

    return theta, history, total_time, k+1


# ============================================================
# Dataset
# ============================================================
def generate_dataset(n=300, d=10, noise_std=0.1, seed=42):
    np.random.seed(seed)
    X = np.random.randn(n, d)
    true_w = np.random.randn(d)
    y = X @ true_w + noise_std * np.random.randn(n)
    return X, y


# ============================================================
# Experiment
# ============================================================
def run_experiment():

    print("\n================ NEURAL NETWORK EXPERIMENT ================\n")

    d = 10
    m = 20
    lam = 1e-3

    X, y = generate_dataset()
    nn = TwoLayerNN(d=d, m=m, lam=lam)

    theta_dim = m*d + m + m + 1
    theta0 = 0.01 * np.random.randn(theta_dim)

    # ---------------------------------------------------------
    # Gradient Descent
    # ---------------------------------------------------------
    theta_gd, hist_gd, time_gd, iter_gd = gradient_descent(
        nn.gradient,
        nn.loss,
        theta0,
        args=(X, y),
        alpha=5e-5
    )

    # ---------------------------------------------------------
    # Heavy Ball (constant step)
    # ---------------------------------------------------------
    theta_hb_const, hist_hb_const, time_hb_const, iter_hb_const = \
        heavy_ball(
            nn.gradient,
            nn.loss,
            theta0,
            args=(X, y),
            alpha0=5e-4,
            beta=0.5,
            gamma=0.0
        )

    # ---------------------------------------------------------
    # Heavy Ball (decay step)
    # ---------------------------------------------------------
    theta_hb_decay, hist_hb_decay, time_hb_decay, iter_hb_decay = \
        heavy_ball(
            nn.gradient,
            nn.loss,
            theta0,
            args=(X, y),
            alpha0=5e-4,
            beta=0.5,
            gamma=1e-4
        )

    # ---------------------------------------------------------
    # Print Results
    # ---------------------------------------------------------
    print("Final gradient norms:")
    print("GD:", hist_gd["grad_norm"][-1])
    print("HB (constant):", hist_hb_const["grad_norm"][-1])
    print("HB (decay):", hist_hb_decay["grad_norm"][-1])

    print("\nFinal loss values:")
    print("GD:", hist_gd["loss"][-1])
    print("HB (constant):", hist_hb_const["loss"][-1])
    print("HB (decay):", hist_hb_decay["loss"][-1])

    print("\nCPU time:")
    print("GD:", time_gd, "| iterations:", iter_gd)
    print("HB (constant):", time_hb_const, "| iterations:", iter_hb_const)
    print("HB (decay):", time_hb_decay, "| iterations:", iter_hb_decay)

    # ---------------------------------------------------------
    # Gradient Norm Plot
    # ---------------------------------------------------------
    plt.figure()
    plt.semilogy(hist_gd["grad_norm"], label="GD")
    plt.semilogy(hist_hb_const["grad_norm"], label="HB constant")
    plt.semilogy(hist_hb_decay["grad_norm"], label="HB decay")
    plt.xlabel("Iteration")
    plt.ylabel("Gradient Norm (log scale)")
    plt.title("Gradient Norm Convergence (Neural Network)")
    plt.legend()
    plt.show()

    # ---------------------------------------------------------
    # Loss Plot
    # ---------------------------------------------------------
    plt.figure()
    plt.plot(hist_gd["loss"], label="GD")
    plt.plot(hist_hb_const["loss"], label="HB constant")
    plt.plot(hist_hb_decay["loss"], label="HB decay")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Loss Convergence (Neural Network)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    run_experiment()