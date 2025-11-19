import numpy as np
from neuraln_single import SingleNN   # SingleNN sınıfını kendi dosyandan içe aktarıyoruz

# 1. Yapay (random) veri oluşturalım
N = 5   # örnek sayısı
d = 3   # feature sayısı (input_dimension)

X = np.random.randn(N, d)  # X shape: (5, 3)

# 2. Modeli oluşturalım
hidden_dim = 20
output_dim = 1

model = SingleNN(
    input_dimension=d,
    hidden_dimension=hidden_dim,
    output_dimension=output_dim,
    weight_scale=0.01
)

# 3. Forward pass çalıştır
out, z1, h = model.forward(X)

# 4. Şekilleri yazdıralım
print("X shape:   ", X.shape)
print("z1 shape:  ", z1.shape)
print("h shape:   ", h.shape)
print("out shape: ", out.shape)

# 5. Örnek birkaç değer gösterelim
print("\nFirst input sample X[0]:")
print(X[0])

print("\nFirst hidden pre-activation z1[0]:")
print(z1[0])

print("\nFirst hidden activation h[0] (ReLU uygulanmış hali):")
print(h[0])

print("\nFirst output out[0]:")
print(out[0])


# ... daha önceki forward test kodunun altına ekleyebilirsin ...

# Yapay hedef değerler (y)
y = np.random.randn(N, 1)  # regressiyon için random gerçek değerler

lam = 0.1  # regularization katsayısı
loss_value = model.compute_loss(X, y, lam=lam)

print("\nLoss value with lambda =", lam, ":", loss_value)
grads = model.compute_gradients(X, y, lam=lam)

print("\nGradient shapes:")
print("dW1 shape:", grads["W1"].shape)
print("db1 shape:", grads["b1"].shape)
print("dW2 shape:", grads["W2"].shape)
print("db2 shape:", grads["b2"].shape)