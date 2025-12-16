import numpy as np

def save_model(model, filename, x_statistics, y_statistics, train_config=None):
    """
    Saves model weights, full configuration, normalisation statistics, and optional training parameters.
    x_statistics: (mean, std) for input
    y_statistics: (mean, std) for output
    train_config: dictionary containing training parameters
    """
    # Collect weights into one dictionary
    save_dictionary = model.params.copy()
    
    # Add parameters
    save_dictionary['layers'] = np.array(model.layers)
    # Saving scalars as single-element arrays to save them using the savez method
    save_dictionary['activation'] = np.array([model.activation]) 
    save_dictionary['weight_init'] = np.array([model.weight_init]) 
    save_dictionary['l2'] = np.array([model.l2]) 
    save_dictionary['seed'] = np.array([model.seed]) 

    # Normalisation statistics
    save_dictionary['x_mean'] = x_statistics[0]
    save_dictionary['x_std'] = x_statistics[1]
    save_dictionary['y_mean'] = y_statistics[0]
    save_dictionary['y_std'] = y_statistics[1]
    
    # Training Configuration (for documentation/researcher)
    if train_config:
        # Save every key from the dictionary with the prefix 'train_'
        for key, value in train_config.items():
            save_dictionary[f'train_{key}'] = np.array([value])

    np.savez(filename, **save_dictionary)
    print(f"Model saved to {filename}")

def load_model(filename, model_class):
    """
    Reproduce the model with the same configuration as during training.
    """
    # allow_pickle needed for strings/object arrays
    model_data = np.load(filename, allow_pickle=True) 
    
    # Recreating architecture
    layers = model_data['layers'].tolist()
    activation = str(model_data['activation'][0])
    
    if 'weight_init' in model_data:
        weight_init = str(model_data['weight_init'][0])
    else:
        # Default value if not present in the file
        weight_init = "xavier" 
        print(f'Note: No full configuration in the file. I am using the default settings. Default: Weight init = {weight_init}')
    if 'l2' in model_data:
        l2 = float(model_data['l2'][0])
    else:
        l2 = 0.001 
        print(f'Note: No full configuration in the file. I am using the default settings. Default: l2 = {l2}')
    if 'seed' in model_data:
        seed = int(model_data['seed'][0])
    else:
        seed = 0
        print(f'Note: No full configuration in the file. I am using the default settings. Default: seed = {seed}')
    
    # Initialising a new instance
    model = model_class(
        layers=layers, 
        activation=activation,
        weight_init = weight_init,
        l2=l2,
        seed = seed
    )
    
    # Loading weights
    for key in model.params.keys():
        model.params[key] = model_data[key]
        
    # Statistics
    x_statistics = (model_data['x_mean'], model_data['x_std'])
    y_statistics = (model_data['y_mean'], model_data['y_std'])
    
    return model, x_statistics, y_statistics
