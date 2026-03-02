import numpy as np
import matplotlib.pyplot as plt
import time


# ============================================================
# ===================== QUADRATIC PROBLEM ====================
# ============================================================

def generate_quadratic_problem(p=50, seed=42):
    np.random.seed(seed)
    M = np.random.randn(p, p)
    A = M.T @ M + 1.0 * np.eye(p)
    b = np.random.randn(p)
    theta_star = np.linalg.solve(A, b)
    return A, b, theta_star


def quadratic_gradient(theta, A, b):
    return A @ theta - b


# ============================================================
# ========================= OPTIMIZERS ========================
# ============================================================

def gradient_descent(grad_func, theta0, args,
                     max_iter=8000, tol=1e-8,
                     alpha=1e-3, theta_star=None):

    theta = theta0.copy()
    history = {"distance": []}

    for k in range(max_iter):

        g = grad_func(theta, *args)

        if theta_star is not None:
            history["distance"].append(np.linalg.norm(theta - theta_star))

        if np.linalg.norm(g) < tol:
            break

        theta = theta - alpha * g

    return theta, history, k+1


def heavy_ball(grad_func, theta0, args,
               max_iter=8000, tol=1e-8,
               alpha=1e-3, beta=0.9,
               theta_star=None):

    theta_prev = theta0.copy()
    theta_curr = theta0.copy()

    history = {"distance": []}

    for k in range(max_iter):

        g = grad_func(theta_curr, *args)

        if theta_star is not None:
            history["distance"].append(np.linalg.norm(theta_curr - theta_star))

        if np.linalg.norm(g) < tol:
            break

        if k == 0:
            theta_next = theta_curr - alpha * g
        else:
            theta_next = theta_curr - alpha * g + beta * (theta_curr - theta_prev)

        theta_prev = theta_curr
        theta_curr = theta_next

    return theta_curr, history, k+1


# ============================================================
# ======================= EXPERIMENT ==========================
# ============================================================

def run_quadratic_experiment():

    print("\n================ QUADRATIC EXPERIMENT (p=50) ================\n")

    A, b, theta_star = generate_quadratic_problem(p=50)
    theta0 = np.random.randn(A.shape[0])

    # ================= CONDITION NUMBER =================

    eigs = np.linalg.eigvalsh(A)
    L = np.max(eigs)
    mu = np.min(eigs)
    kappa = L / mu

    print("L =", L)
    print("mu =", mu)
    print("Condition number κ =", kappa)

    # ================= OPTIMAL PARAMETERS =================

    alpha_gd_opt = 2.0 / (L + mu)
    alpha_hb_opt = 4.0 / ((np.sqrt(L) + np.sqrt(mu))**2)
    beta_hb_opt = ((np.sqrt(L) - np.sqrt(mu)) /
                   (np.sqrt(L) + np.sqrt(mu)))**2

    print("\nOptimal parameters:")
    print("alpha_GD* =", alpha_gd_opt)
    print("alpha_HB* =", alpha_hb_opt)
    print("beta_HB* =", beta_hb_opt)

    # ================= RUN ALGORITHMS =================

    # GD manual
    start = time.perf_counter()
    theta_gd_manual, hist_gd_manual, it_gd_manual = gradient_descent(
        quadratic_gradient, theta0, args=(A, b),
        alpha=1e-3, theta_star=theta_star
    )
    t_gd_manual = time.perf_counter() - start

    # GD optimal
    start = time.perf_counter()
    theta_gd_opt, hist_gd_opt, it_gd_opt = gradient_descent(
        quadratic_gradient, theta0, args=(A, b),
        alpha=alpha_gd_opt, theta_star=theta_star
    )
    t_gd_opt = time.perf_counter() - start

    # HB optimal
    start = time.perf_counter()
    theta_hb_opt, hist_hb_opt, it_hb_opt = heavy_ball(
        quadratic_gradient, theta0, args=(A, b),
        alpha=alpha_hb_opt, beta=beta_hb_opt,
        theta_star=theta_star
    )
    t_hb_opt = time.perf_counter() - start

    # ================= FINAL DISTANCES =================

    print("\nFinal distances:")
    print("GD (manual):", np.linalg.norm(theta_gd_manual - theta_star))
    print("GD (optimal):", np.linalg.norm(theta_gd_opt - theta_star))
    print("HB (optimal):", np.linalg.norm(theta_hb_opt - theta_star))

    # ================= EMPIRICAL RATE =================

    def estimate_rate(history, label):

        distances = np.array(history["distance"]) + 1e-14
        distances = distances[10:]

        if len(distances) > 50:
            distances = distances[-50:]

        k_vals = np.arange(len(distances))
        log_d = np.log(distances)

        slope, _ = np.polyfit(k_vals, log_d, 1)
        rho_emp = np.exp(slope)

        print(f"\nEmpirical rate for {label}:")
        print("rho_emp =", rho_emp)

        return rho_emp

    rho_gd_manual = estimate_rate(hist_gd_manual, "GD manual")
    rho_gd_opt = estimate_rate(hist_gd_opt, "GD optimal")
    rho_hb_opt = estimate_rate(hist_hb_opt, "HB optimal")

    # ================= THEORETICAL RATE =================

    rho_gd_theory = (kappa - 1) / (kappa + 1)
    rho_hb_theory = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)

    print("\nTheoretical rates:")
    print("rho_GD_theory =", rho_gd_theory)
    print("rho_HB_theory =", rho_hb_theory)

    # ================= CPU TIME =================

    print("\nCPU Time Results:")
    print("GD (manual):", t_gd_manual,
          "| iterations:", it_gd_manual)
    print("GD (optimal):", t_gd_opt,
          "| iterations:", it_gd_opt)
    print("HB (optimal):", t_hb_opt,
          "| iterations:", it_hb_opt)

    print("\nAverage time per iteration:")
    print("GD (manual):", t_gd_manual / it_gd_manual)
    print("GD (optimal):", t_gd_opt / it_gd_opt)
    print("HB (optimal):", t_hb_opt / it_hb_opt)

    # ================= PLOT =================

    plt.figure()
    plt.semilogy(hist_gd_manual["distance"], label="GD (manual)")
    plt.semilogy(hist_gd_opt["distance"], label="GD (optimal)")
    plt.semilogy(hist_hb_opt["distance"], label="HB (optimal)")
    plt.title("Quadratic Test (p=50)")
    plt.xlabel("Iteration")
    plt.ylabel("Distance to optimum (log scale)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    run_quadratic_experiment()