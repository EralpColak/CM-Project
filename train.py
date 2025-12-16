import numpy as np
from model import MLP
from losses import mse_loss, mse_loss_grad

EPOCHS = 500
BATCH_SIZE = 32
LEARNING_RATE = 0.01
MOMENTUM_BETA = 0.9

def initialize_velocities(params):
    '''Initialises the V velocity dictionary to zero, with the same shape as the parameters'''
    
    velocities = {}
    for key, value in params.items():
        velocities[f"V{key}"] = np.zeros_like(value)
    return velocities

def train(model, X_train, Y_train, X_val, Y_val):
    '''The main training loop, which iteratively adjusts the weights of the MLP model
    using mini-batch Stochastic Gradient Descent with Momentum'''
    
    # Initialising speed for momentum
    velocities = initialize_velocities(model.params)
    
    N = X_train.shape[0]
    # (N + BATCH_SIZE - 1) because we don't want to skip the last incomplete batch
    num_batches = (N + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"Start training on {N} samples, {EPOCHS} epochs.")

    for epoch in range(1, EPOCHS + 1):
        # Mixing data before each epoch
        permutation = np.random.permutation(N)
        X_shuffled = X_train[permutation]
        Y_shuffled = Y_train[permutation]
        
        epoch_loss = 0.0
        
        for i in range(num_batches):
            # Creating a batch
            start_index = i * BATCH_SIZE
            # We ensure that the batch size is not larger than the entire collection
            end_index = min((i + 1) * BATCH_SIZE, N)
            X_batch = X_shuffled[start_index:end_index]
            Y_batch = Y_shuffled[start_index:end_index]
            # Forward Pass
            Y_pred, cache = model.forward(X_batch)
            # Calculation of loss and loss gradient
            loss = mse_loss(Y_batch, Y_pred)
            # Calculating the L2 regularisation loss
            l2_term = 0.0
            if model.l2 > 0:
                for layer in range(1, len(model.layers)):
                    W = model.params[f"W{layer}"]
                    # Sum of squares of all weights in the network
                    l2_term += np.sum(W**2)
                    # Adding regularisation loss to batch loss
                loss += (model.l2 / 2.0) * l2_term

            grad_output = mse_loss_grad(Y_batch, Y_pred)
            epoch_loss += loss
            # Backward Pass
            gradients = model.backward(grad_output, cache)
            # Updating Parameters with Momentum
            for layer in range(1, len(model.layers)):
                W_key = f"W{layer}"
                b_key = f"b{layer}"
                # We use VW and Vb for clarity
                VW_key = f"V{W_key}" 
                Vb_key = f"V{b_key}"
                # Weight Update (W)
                grad_W = gradients[f"dW{layer}"]
                # Velocity update W
                velocities[VW_key] = (MOMENTUM_BETA * velocities[VW_key] + (1 - MOMENTUM_BETA) * grad_W) 
                # Updating the W parameter
                model.params[W_key] -= LEARNING_RATE * velocities[VW_key]
                # Bias Update (b)
                grad_b = gradients[f"db{layer}"]
                # Velocity update b
                velocities[Vb_key] = (MOMENTUM_BETA * velocities[Vb_key] +  (1 - MOMENTUM_BETA) * grad_b) 
                # Updating the b parameter
                model.params[b_key] -= LEARNING_RATE * velocities[Vb_key]

            Y_pred_val, _ = model.forward(X_val)
            val_loss = mse_loss(Y_val, Y_pred_val)
            l2_term_val = 0.0
            if model.l2 > 0:
                for layer in range(1, len(model.layers)):
                    W = model.params[f"W{layer}"]
                    # Sum of squares of all weights in the network
                    l2_term_val += np.sum(W**2)
                    # Adding regularisation loss to batch loss
                val_loss += (model.l2 / 2.0) * l2_term_val

        avg_train_loss = epoch_loss / num_batches
        print(f"Epoch {epoch}/{EPOCHS}, Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}")

    print("Training completed")

