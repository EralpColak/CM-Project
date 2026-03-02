import numpy as np


class TwoLayerNN:

    def __init__(self, d, m, lam=0.0):
        self.d = d
        self.m = m
        self.lam = lam

    # --------------------------------------------------
    # PARAMETER UNPACK
    # --------------------------------------------------
    def unpack(self, theta):
        d, m = self.d, self.m

        idx = 0
        W1 = theta[idx:idx + m * d].reshape(m, d)
        idx += m * d

        b1 = theta[idx:idx + m]
        idx += m

        W2 = theta[idx:idx + m].reshape(1, m)
        idx += m

        b2 = theta[idx]

        return W1, b1, W2, b2

    # --------------------------------------------------
    # FORWARD
    # --------------------------------------------------
    def forward(self, theta, X):

        W1, b1, W2, b2 = self.unpack(theta)

        Z1 = X @ W1.T + b1
        H = np.maximum(0, Z1)  # ReLU
        output = H @ W2.T + b2

        return output.squeeze(), H, Z1

    # --------------------------------------------------
    # LOSS
    # --------------------------------------------------
    def loss(self, theta, X, y):

        n = X.shape[0]
        output, _, _ = self.forward(theta, X)
        residual = output - y

        mse = 0.5 / n * np.dot(residual, residual)
        reg = 0.5 * self.lam * np.dot(theta, theta)

        return mse + reg

    # --------------------------------------------------
    # GRADIENT
    # --------------------------------------------------
    def gradient(self, theta, X, y):

        n = X.shape[0]
        d, m = self.d, self.m

        W1, b1, W2, b2 = self.unpack(theta)
        output, H, Z1 = self.forward(theta, X)

        residual = output - y

        # Output layer gradients
        dW2 = (1.0 / n) * residual @ H
        db2 = (1.0 / n) * np.sum(residual)

        # Hidden layer
        relu_mask = (Z1 > 0).astype(float)
        delta_hidden = np.outer(residual, W2.squeeze()) * relu_mask

        dW1 = (1.0 / n) * delta_hidden.T @ X
        db1 = (1.0 / n) * np.sum(delta_hidden, axis=0)

        # Flatten
        grad = np.concatenate([
            dW1.flatten(),
            db1,
            dW2.flatten(),
            np.array([db2])
        ])

        # Regularization
        grad += self.lam * theta

        return grad