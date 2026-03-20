#importação de bibliotecas
from tensorflow              import keras
import tensorflow as tf
import pandas     as pd
import numpy      as np


excel_path  = 'input/data.xlsx'

raw_df    = pd.read_excel(excel_path, sheet_name='Quadrática')
raw_df    = raw_df[['x', 'y']]
raw_df    = raw_df.sort_values(by='x').reset_index(drop=True)

size = 50 
window = 2 * size + 1

raw_df['x_rolling_mean'] = raw_df['x'].rolling(window=window, center=True, min_periods=size).mean()
raw_df['y_rolling_std'] = raw_df['y'].rolling(window=window, center=True, min_periods=size).std()


target_column       = ['x_rolling_mean', 'y_rolling_std']
training_columns    = ['x']

X_train = raw_df[training_columns].values
y_train = raw_df[target_column].values

model = keras.Sequential([
    keras.Input(shape=(len(training_columns),)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(len(target_column), activation='linear')
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
history = model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

X_test = np.arange(1, 101)

prediction = model.predict(X_test)

mse, mae = model.evaluate(X_train, y_train, verbose=0)
print(f"Mean Squared Error (MSE) on training data: {mse}")
print(f"Mean Absolute Error (MAE) on training data: {mae}")

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(X_test, prediction[:, 0], color='gray', linestyle='-', label='Predicted x_rolling_mean')
plt.plot(X_test, prediction[:, 1], color='black', linestyle='-', label='Predicted y_rolling_std')

plt.xlabel('X_test')
plt.ylabel('Prediction')
plt.title('Line Plot of Predictions')
plt.legend()
plt.show()
