import numpy as np
from model import MLP
from gradient_check import gradient_check

layers = [3, 5, 1]
mlp = MLP(layers, activation="relu", weight_init="he", l2=0.1, seed=0)

N = 4
X = np.random.randn(N, 3)
y = np.random.randn(N, 1)

rel_error = gradient_check(mlp, X, y, eps=1e-5, verbose=True)
print("Final relative error:", rel_error)