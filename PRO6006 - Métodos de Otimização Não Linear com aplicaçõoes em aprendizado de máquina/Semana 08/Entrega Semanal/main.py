import pandas as pd
import numpy as np
import tensorflow as tf
from data_loader import load_and_prepare_data
from model import build_model, evaluate_model_config
from tuners import grid_search, random_search, simulated_annealing

seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)

X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_data()
datasets = {
    'X_train': X_train,
    'y_train': y_train, 
    'X_val': X_val,
    'y_val': y_val
}

param_space = {
    'h': [16, 32, 64],
    'p': [0.1, 0.2, 0.3],
    'learning_rate': [1e-4, 1e-3],
    'batch_size': [32, 64]
}
grid_param_space_small = {
    'h': [32, 64], 'p': [0.2], 'learning_rate': [1e-3], 'batch_size': [32]
}

best_gs, gs_duration = grid_search(grid_param_space_small, evaluate_model_config, datasets)
best_rs, rs_duration = random_search(param_space, evaluate_model_config, datasets, n_iterations=8)
best_sa, sa_duration = simulated_annealing(param_space, evaluate_model_config, datasets, n_iterations=10)


print("\n--- TUNING RESULTS ON VALIDATION SET ---")
results_df = pd.DataFrame({
    'Method': ['Grid Search', 'Random Search', 'Simulated Annealing'],
    'Best MSE': [best_gs['mse'], best_rs['mse'], best_sa['mse']],
    'Best Params': [best_gs['params'], best_rs['params'], best_sa['params']],
    'Duration (s)': [gs_duration, rs_duration, sa_duration]
})
pd.set_option('display.max_colwidth', None)
print(results_df)
