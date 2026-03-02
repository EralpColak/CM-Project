import numpy as np
import time


def heavy_ball(grad_func,
               loss_func,
               theta0,
               args=(),
               alpha0=5e-4,
               beta=0.5,
               gamma=0.0,
               max_iter=5000,
               tol=1e-8):
    """
    Heavy Ball optimizer with optional learning rate decay.

    Parameters:
        grad_func  : function returning gradient
        loss_func  : function returning loss
        theta0     : initial parameter vector
        args       : arguments for gradient/loss
        alpha0     : initial step size
        beta       : momentum parameter
        gamma      : decay parameter (0 = constant step)
        max_iter   : maximum iterations
        tol        : stopping tolerance on gradient norm

    Returns:
        theta      : final parameter vector
        history    : dictionary with grad_norm and loss history
        total_time : total CPU time
        iterations : number of iterations performed
    """

    theta_prev = theta0.copy()
    theta_curr = theta0.copy()

    history = {
        "grad_norm": [],
        "loss": []
    }

    start = time.perf_counter()

    for k in range(max_iter):

        # Compute gradient and loss
        g = grad_func(theta_curr, *args)
        grad_norm = np.linalg.norm(g)
        loss_val = loss_func(theta_curr, *args)

        history["grad_norm"].append(grad_norm)
        history["loss"].append(loss_val)

        if grad_norm < tol:
            break

        # Learning rate with optional decay
        alpha_k = alpha0 / (1.0 + gamma * k)

        # Update rule
        if k == 0:
            theta_next = theta_curr - alpha_k * g
        else:
            theta_next = (
                theta_curr
                - alpha_k * g
                + beta * (theta_curr - theta_prev)
            )

        theta_prev = theta_curr
        theta_curr = theta_next

    total_time = time.perf_counter() - start

    return theta_curr, history, total_time, k + 1