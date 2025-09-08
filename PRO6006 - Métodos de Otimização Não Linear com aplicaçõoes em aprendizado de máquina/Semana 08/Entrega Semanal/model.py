from tensorflow import keras

def build_model(h, p, learning_rate, input_shape):
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        keras.layers.Dense(h, activation='relu'),
        keras.layers.Dropout(p),
        keras.layers.Dense(1, activation='linear')
    ])
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model

def evaluate_model_config(params, datasets):
    model = build_model(
        h=params['h'],
        p=params['p'],
        learning_rate=params['learning_rate'],
        input_shape=(datasets['X_train'].shape[1],)
    )
    model.fit(datasets['X_train'], datasets['y_train'],
              epochs=20,
              batch_size=params['batch_size'],
              validation_data=(datasets['X_val'], datasets['y_val']),
              verbose=0)
    val_mse = model.evaluate(datasets['X_val'], datasets['y_val'], verbose=0)[0]
    return val_mse
