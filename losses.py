import numpy as np

def mse_loss(y_true, y_pred):
    '''Calculates the Mean Squared Error (MSE) loss value'''
    
    # N is the number of samples (batch_size)
    N = y_true.shape[0]

    # Loss: sum((y_pred - y_true)**2) / N
    error = y_pred - y_true
    loss = np.sum(error**2) / N
    return loss


def mse_loss_grad(y_true, y_pred):
    '''Calculates the MSE loss gradient relative to the prediction (for the backward method)'''
    
    # N is the number of samples (batch_size)
    N = y_true.shape[0]
    
    # Gradient: 2 * (y_pred - y_true) / N
    # Important: the order (y_pred - y_true) is crucial for the sign
    grad_output = (2.0 / N) * (y_pred - y_true)
    return grad_output
