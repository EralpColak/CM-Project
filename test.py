import numpy as np

X = np.random.randn(300,10)
w = np.random.randn(10)
y = X @ w

print("Max abs:", np.max(np.abs(y)))