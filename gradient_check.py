import numpy as np
from losses import mse_loss, mse_loss_grad
from model import MLP


def gradient_check(mlp, X, y, eps=1e-5, verbose=True):
    """
    Numerically check the correctness of backprop gradients for the given MLP model.

    Parameters
    ----------
    mlp : MLP
        Your MLP instance.
    X : np.ndarray
        Input data of shape (N, input_dim).
    y : np.ndarray
        Target values of shape (N,) or (N,1).
    eps : float
        Small epsilon for finite-difference approximation.
    verbose : bool
        If True, prints norms and relative error.

    Returns
    -------
    rel_error : float
        Relative error between numerical and analytic gradients.
    """

    total_layers = len(mlp.layers) - 1
    param_keys = []
    for i in range(1, total_layers + 1):
        param_keys.append(f"W{i}")
        param_keys.append(f"b{i}")

    # ----- Helper functions: pack/unpack parameters -----

    def pack_params():
        """Flatten all parameters into a single vector theta."""
        theta_list = []
        shapes = {}
        sizes = {}

        for key in param_keys:
            val = mlp.params[key]
            shapes[key] = val.shape
            flat = val.ravel()
            sizes[key] = flat.size
            theta_list.append(flat)

        theta = np.concatenate(theta_list)
        return theta, shapes, sizes

    def unpack_params(theta, shapes, sizes):
        """Set mlp.params from a flattened theta vector."""
        offset = 0
        for key in param_keys:
            size = sizes[key]
            flat = theta[offset:offset + size]
            offset += size
            mlp.params[key] = flat.reshape(shapes[key])

    # ----- Loss function (MSE + L2) -----

    def compute_loss():
        """
        Compute scalar loss f(theta) = MSE + (l2/2) * sum ||W||^2
        using current mlp.params.
        """
        y_pred, _ = mlp.forward(X)
        y_res = y.reshape(-1, 1)

        mse = mse_loss(y_res, y_pred)

        l2_term = 0.0
        if mlp.l2 != 0.0:
            for i in range(1, total_layers + 1):
                W = mlp.params[f"W{i}"]
                l2_term += 0.5 * mlp.l2 * np.sum(W ** 2)

        return mse + l2_term

    # ----- Analytic gradient (backprop) -----

    # Forward pass
    y_pred, cache = mlp.forward(X)
    y_res = y.reshape(-1, 1)

    # dL/d(output) for MSE with linear last layer
    grad_output = mse_loss_grad(y_res, y_pred)

    # Backward pass (gives dW, db for each layer)
    grads = mlp.backward(grad_output, cache)

    # Add L2 contribution to dW gradients: d/dW [ (l2/2) ||W||^2 ] = l2 * W
    if mlp.l2 != 0.0:
        for i in range(1, total_layers + 1):
            Wi = mlp.params[f"W{i}"]
            grads[f"dW{i}"] += mlp.l2 * Wi

    # Pack analytic gradient into a single vector
    grad_list = []
    for i in range(1, total_layers + 1):
        dW = grads[f"dW{i}"].ravel()
        db = grads[f"db{i}"].ravel()
        grad_list.append(dW)
        grad_list.append(db)

    g_analytic = np.concatenate(grad_list)

    # ----- Numerical gradient (finite differences) -----

    theta0, shapes, sizes = pack_params()
    g_num = np.zeros_like(theta0)

    for k in range(theta0.size):
        theta_plus = theta0.copy()
        theta_minus = theta0.copy()

        theta_plus[k] += eps
        theta_minus[k] -= eps

        # f(theta + eps e_k)
        unpack_params(theta_plus, shapes, sizes)
        f_plus = compute_loss()

        # f(theta - eps e_k)
        unpack_params(theta_minus, shapes, sizes)
        f_minus = compute_loss()

        g_num[k] = (f_plus - f_minus) / (2.0 * eps)

    # Restore original parameters
    unpack_params(theta0, shapes, sizes)

    # ----- Compare numeric vs analytic -----

    diff_norm = np.linalg.norm(g_num - g_analytic)
    num_norm = np.linalg.norm(g_num)
    ana_norm = np.linalg.norm(g_analytic)
    rel_error = diff_norm / (num_norm + ana_norm + 1e-12)

    if verbose:
        print("Gradient check:")
        print("  ||g_num||      =", num_norm)
        print("  ||g_analytic|| =", ana_norm)
        print("  ||diff||       =", diff_norm)
        print("  relative error =", rel_error)

    return rel_error