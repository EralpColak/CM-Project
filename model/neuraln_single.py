import numpy as np

class SingleNN:
    def __init__(self, input_dimension, hidden_dimension=20, output_dimension=1, weight_scale=0.01):
        self.input_dimension = input_dimension
        self.hidden_dimension = hidden_dimension
        self.output_dimension = output_dimension

        # Parameters
        self.W1 = weight_scale * np.random.randn(hidden_dimension, input_dimension)#input
        self.b1 = np.zeros(hidden_dimension)#hidden layer bias vector
        self.W2 = weight_scale * np.random.randn(output_dimension, hidden_dimension)#output
        self.b2 = np.zeros(output_dimension)#outputbias

    def relu(self, z):
        return np.maximum(0, z)

    def forward(self, X):
        z1 = X @ self.W1.T + self.b1  
        h = self.relu(z1)             
        out = h @ self.W2.T + self.b2  
        return out, z1, h
    
    def compute_loss(self, X, y, lam=0.0):
      
        # 1. Forward pass: tahminleri al
        out, _, _ = self.forward(X)   # out shape: (N, output_dimension)

        # 2. y'yi (N, 1) şekline sok (güvenli olması için)
        y = y.reshape(-1, 1)          # (N,) -> (N, 1)

        # 3. MSE loss
        N = X.shape[0]
        mse = (1.0 / N) * np.sum((out - y) ** 2)

        # 4. L2 regularization (sadece W1 ve W2 üzerinde)
        l2_W1 = np.sum(self.W1 ** 2)
        l2_W2 = np.sum(self.W2 ** 2)
        r2_regularization = 0.5 * lam * (l2_W1 + l2_W2)

        # 5. Toplam loss
        total_loss = mse + r2_regularization
        return total_loss
    
    
    def compute_gradients(self, X, y, lam=0.0):
        """
        X: shape (N, input_dimension)
        y: shape (N,) or (N, 1)
        lam: L2 regularization coefficient (lambda)

        Çıktı:
            grads: dict
                grads["W1"], grads["b1"], grads["W2"], grads["b2"]
        """
        N = X.shape[0]

        # 1) Forward pass: out, z1, h al
        out, z1, h = self.forward(X)  # out: (N, 1), z1: (N, hidden), h: (N, hidden)

        # 2) y'yi (N,1) şekline getir
        y = y.reshape(-1, 1)

        # 3) dL/dout (çıkışa göre türev)  -> (N, 1)
        dL_dout = (2.0 / N) * (out - y)

        # 4) W2 ve b2 gradientleri
        # dL/dW2: (1, hidden_dimension)
        dW2 = dL_dout.T @ h + lam * self.W2

        # dL/db2: (1,)  (tüm örnekler üzerinden toplam)
        db2 = np.sum(dL_dout, axis=0)

        # 5) dL/dh  (hidden aktivasyonlarına geri yayılım)
        # (N, hidden_dimension)
        dL_dh = dL_dout @ self.W2

        # 6) ReLU türevi: mask
        relu_mask = (z1 > 0).astype(float)  # z1>0 ise 1, else 0

        # 7) dL/dz1 = dL/dh ∘ ReLU'(z1)
        dL_dz1 = dL_dh * relu_mask  # (N, hidden_dimension)

        # 8) W1 ve b1 gradientleri
        # dL/dW1: (hidden_dimension, input_dimension)
        dW1 = dL_dz1.T @ X + lam * self.W1

        # dL/db1: (hidden_dimension,)
        db1 = np.sum(dL_dz1, axis=0)

        # 9) Hepsini bir dict'te topla
        grads = {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
        }
        return grads