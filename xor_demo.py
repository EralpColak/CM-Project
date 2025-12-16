import numpy as np
from train import train
from model import MLP
from losses import mse_loss, mse_loss_grad

X_XOR = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
], dtype=np.float32)

Y_XOR = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

X_VAL_EMPTY = np.empty((0, X_XOR.shape[1]), dtype=np.float32)
Y_VAL_EMPTY = np.empty((0, Y_XOR.shape[1]), dtype=np.float32)

XOR_LAYERS = [2,4,1]

xor_model = MLP(
                XOR_LAYERS, 
                activation="tanh", 
                weight_init="xavier", 
                l2=0.0, 
                seed=42)

print("--- Start of XOR Training ---")

train(xor_model, X_XOR, Y_XOR, X_VAL_EMPTY, Y_VAL_EMPTY)

print("--- End of XOR Training ---")

# Forward pass for final loss
Y_pred_XOR, _ = xor_model.forward(X_XOR)

# Calculate the final loss
final_loss = mse_loss(Y_XOR, Y_pred_XOR)

print("\n--- XOR results ---")
print(f"Final loss (MSE): {final_loss:.6f}")

# Preparation for display
results = []
for i in range(X_XOR.shape[0]):
    # Input values (0.0), (0.1) ...
    input_pair = X_XOR[i]
    # Expected output (0 or 1)
    target = Y_XOR[i, 0]
    # Predictive output
    prediction = Y_pred_XOR[i, 0]

    results.append((input_pair, target, prediction))

# Display results in a table
print("\n| {:^16} | {:^14} | {:^22} |".format("Input (x1, x2)", "Expected (Y)", "Prediction (Y_pred)"))
print("|:{:-^16}:|:{:-^14}:|:{:-^22}:|".format("", "", ""))

for input_pair, target, prediction in results:
    rounded_pred = round(prediction)
    input_str = f"{input_pair[0]}, {input_pair[1]}"
    prediction_str = f"{prediction:.4f} (Rnd: {rounded_pred})"
    
    print(f"| {input_str:^16} | {target:^14.1f} | {prediction_str:^22} |")