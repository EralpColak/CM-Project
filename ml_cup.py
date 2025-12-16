import numpy as np
from train import train
from model import MLP

def load_ml_cup_data(file_path):
    '''Reads numerical data from a CSV file, skipping comment lines and the ID column, and compiles it into a single NumPy array'''
    ml_cup_data = []
    
    with open(file_path, 'r') as file:
        for line in file:
            # Remove white characters and skip comment lines or empty lines
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # Divide the line into elements (values)
            try:
                # Convert each element to float and skip ID
                values = [float(x) for x in line.split(',')[1:]]
                ml_cup_data.append(values)
            except ValueError:
                # Skip the line if the conversion fails
                continue
    # Convert a Python list to a NumPy array    
    ml_cup_matrix = np.array(ml_cup_data, dtype=np.float64)
    return ml_cup_matrix

def run_ml_cup(file_path):

    # LOADING DATA
    print('Loading data...')

    ml_cup_matrix = load_ml_cup_data(file_path)
    # 12 inputs (first 12 columns excluding ID)
    X_data = ml_cup_matrix[:, :12]
    # 4 outputs (last 4 columns)
    Y_data = ml_cup_matrix[:, 12:]

    print(f'Data loaded. Shape X: {X_data.shape}, Shape Y: {Y_data.shape}')

    # ------------------------ Test ---------------------------
    # Listing the first 3 samples (rows) from X_data
    np.set_printoptions(precision=16, suppress=True)
    print("\n--- First 3 lines X_data (Inputs) ---")
    print(X_data[:3, :]) 

    # Listing the first 3 samples (rows) from Y_data
    print("\n--- First 3 lines Y_data (Outputs) ---")
    print(Y_data[:3, :])
    np.set_printoptions(precision=8, suppress=False)
    # ----------------------------------------------------------

    print('Data normalisation...')
    # Calculating the mean and standard deviation for each input feature
    X_mean = np.mean(X_data, axis=0)
    X_std = np.std(X_data, axis=0)
    # Prevent division by zero: if std is 0, set it to 1.0, for example
    X_std[X_std == 0] = 1.0 
    X_data_normalized = (X_data - X_mean) / X_std
    # Calculating the mean and standard deviation for each  output feature
    Y_mean = np.mean(Y_data, axis=0)
    Y_std = np.std(Y_data, axis=0)
    Y_std[Y_std == 0] = 1.0 
    Y_data_normalized = (Y_data - Y_mean) / Y_std

    print('Division into training and validation sets...')

    VAL_RATIO = 0.15
    N = X_data_normalized.shape[0]
    # Creating a random permutation of indexes
    rng = np.random.default_rng(seed=42)
    permutation = rng.permutation(N)
    X_shuffled = X_data_normalized[permutation]
    Y_shuffled = Y_data_normalized[permutation]
    # Calculation of the limit index
    val_size = int(N * VAL_RATIO)
    split_index = N - val_size
    # Division into sets
    X_train = X_shuffled[:split_index]
    Y_train = Y_shuffled[:split_index]

    X_val = X_shuffled[split_index:]
    Y_val = Y_shuffled[split_index:]

    print(f'Training data: {X_train.shape[0]} samples. Validation data: {X_val.shape[0]} samples.')

    print("Initialisation and start of training...")
    # Example architecture definition: 12 inputs -> hidden layer -> 4 outputs
    ML_CUP_LAYERS = [12, 32, 16, 4] 
    
    model = MLP(
        layers=ML_CUP_LAYERS,
        activation="relu", 
        weight_init="he",
        l2=0.001,
        seed=42
    )
    
    # Starting the training loop
    train(model, X_train, Y_train, X_val, Y_val)

FILE_NAME = 'ML-CUP25-TR.csv'
if __name__ == "__main__":
    run_ml_cup("src/" + FILE_NAME)

        
    