import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def read_data(file_path='input/data.xlsx', sheet_name='DART'):
    raw_df = pd.read_excel(file_path, sheet_name=sheet_name)
    raw_df = raw_df[['x', 'y']]
    
    X = raw_df['x'].values.astype(np.float32).reshape(-1, 1)
    y = raw_df['y'].values.astype(np.float32).reshape(-1, 1)
    
    return X, y

def plot_results(X_train, y_train, X_test, y_test, x_viz, y_samples):
    y_upper_limit = y_train.max() * 1.1
    y_lower_limit = y_train.min() * 1.1
    x_upper_limit = X_train.max() * 1.1
    x_lower_limit = X_train.min() * 1.1
    
    plt.figure(figsize=(12, 8))
    
    plt.scatter(X_train, y_train, alpha=0.1, color='gray', label='Training Data')
    plt.scatter(X_test, y_test, alpha=0.3, color='darkred', marker='x', s=20, label='Test Data')

    num_viz_samples = y_samples.shape[0]
    for i in range(num_viz_samples):
        plt.scatter(x_viz, y_samples[i, :], alpha=0.1, color='dodgerblue', s=5)
        
    plt.scatter(x_viz, y_samples[0, :], alpha=0.2, color='dodgerblue', s=5, label='Samples from Learned Distribution')

    plt.title('MDN Predictions vs. Actual Data', fontsize=16)
    plt.xlabel('Input (x) - DA Price')
    plt.ylabel('Output (y) - DA-RT Spread')
    plt.legend()
    plt.ylim(y_lower_limit, y_upper_limit)
    plt.xlim(x_lower_limit, x_upper_limit)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()