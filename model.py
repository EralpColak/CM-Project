import numpy as np

class MLP:
    def __init__(self, layers, activation="tanh", weight_init="xavier", l2=0.001, seed=0):
        self.layers = layers
        self.activation = activation
        self.weight_init = weight_init
        self.l2 = l2
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.params = {}
        self.initialize_params()

    def initialize_params(self):
        """Initialize weights and biases for all layers."""

        for i in range(1, len(self.layers)):
            fan_in = self.layers[i - 1]
            fan_out = self.layers[i]

            # Select initialization method(we can decide which one we would use and delete the if conditions)
            if self.weight_init == "he":
                scale = np.sqrt(2.0 / fan_in)
            elif self.weight_init == "xavier":
                scale = np.sqrt(2.0 / (fan_in + fan_out))#updated.i used normal xavier but uniform has different usage and need for it with 6/fan_in+fan_out 
            else:
                raise ValueError("Unknown weight initialization type.")

            # Create parameters(same as other project)
            W = self.rng.normal(0, scale, size=(fan_out, fan_in))
            b = np.zeros(fan_out)

            # Save to dictionary
            self.params[f"W{i}"] = W
            self.params[f"b{i}"] = b

    def forward(self, input_data):
        """
        Perform a forward pass through the MLP
        
        Parameters:
            input_data (np.ndarray): Input matrix of shape (N, input_dim)

        Returns:
            network_output (np.ndarray): Output predictions of the network
            cache (dict): Dictionary storing intermediate results for backprop
        """

        cache = {}
        post_activation = input_data
        cache["A0"] = post_activation
    
        total_layers = len(self.layers) - 1   # number of trainable layers
    
        for layer_index in range(1, total_layers + 1):
    
            # Retrieve parameters for this layer
            weights_layer = self.params[f"W{layer_index}"]
            bias_layer = self.params[f"b{layer_index}"]
    
            # Linear combination: Z = W @ A_prev + b
            pre_activation = post_activation @ weights_layer.T + bias_layer
            cache[f"Z{layer_index}"] = pre_activation
    
            # Activation function (except last layer: linear output)
            if layer_index == total_layers:
                post_activation = pre_activation   # last layer remains linear
            else:
                if self.activation == "relu":
                    post_activation = np.maximum(0, pre_activation)
    
                elif self.activation == "tanh":
                    post_activation = np.tanh(pre_activation)
    
                elif self.activation == "sigmoid":
                    post_activation = 1.0 / (1.0 + np.exp(-pre_activation))
    
                else:
                    raise ValueError("Unsupported activation function.")
    
            cache[f"A{layer_index}"] = post_activation
    
        network_output = post_activation
        return network_output, cache


    def backward(self, grad_output, cache):
        """
        Perform backpropagation through the MLP.
        
        Parameters:
            grad_output (np.ndarray): Gradient of the loss w.r.t. final output.
            cache (dict): Stored intermediate values from forward pass.

        Returns:
            gradients (dict): Contains dW and db for each layer.
        """

        gradients = {}
        grad_post_activation = grad_output

        total_layers = len(self.layers) - 1

        for layer_index in reversed(range(1, total_layers + 1)):

            post_activation_prev = cache[f"A{layer_index-1}"]
            pre_activation = cache[f"Z{layer_index}"]
            weights_layer = self.params[f"W{layer_index}"]

            # Derivative w.r.t. Z (pre-activation)
            if layer_index == total_layers:
                grad_pre_activation = grad_post_activation
            else:
                if self.activation == "relu":
                    grad_pre_activation = grad_post_activation * (pre_activation > 0)

                elif self.activation == "tanh":
                    grad_pre_activation = grad_post_activation * (1 - np.tanh(pre_activation)**2)

                elif self.activation == "sigmoid":
                    sigmoid_val = 1 / (1 + np.exp(-pre_activation))
                    grad_pre_activation = grad_post_activation * sigmoid_val * (1 - sigmoid_val)

            # Gradients for parameters
            grad_weights = grad_pre_activation.T @ post_activation_prev
            grad_bias = np.sum(grad_pre_activation, axis=0)
            
            # Adding the L2 Regularisation component (Weight Decay) 
            if self.l2 > 0:
                grad_weights += self.l2 * weights_layer

            gradients[f"dW{layer_index}"] = grad_weights
            gradients[f"db{layer_index}"] = grad_bias

            # Gradient propagated to previous layer
            grad_post_activation = grad_pre_activation @ weights_layer

        return gradients
