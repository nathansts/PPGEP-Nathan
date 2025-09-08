import pandas as pd
from sklearn.preprocessing import StandardScaler

def create_features(df, lag=5):
    df_new = df.copy()
    for i in range(1, lag + 1):
        df_new[f'lag_{i}'] = df_new['AEP_MW'].shift(i)
    df_new = df_new.dropna() 
    return df_new

def load_and_prepare_data():
    print("--> Loading and preprocessing AEP_hourly.csv...")
    
    path = 'input/AEP_hourly.csv'
    df = pd.read_csv(path, index_col='Datetime', parse_dates=True)
    df = df.sort_index()

    df_featured = create_features(df, lag=5)

    predictors = [f'lag_{i}' for i in range(1, 6)]
    target = 'AEP_MW'
    X = df_featured[predictors]
    y = df_featured[target]

    train_size = int(len(X) * 0.6)
    val_size = int(len(X) * 0.2)
    
    X_train, y_train = X.iloc[:train_size], y.iloc[:train_size]
    X_val, y_val     = X.iloc[train_size:train_size+val_size], y.iloc[train_size:train_size+val_size]
    X_test, y_test   = X.iloc[train_size+val_size:], y.iloc[train_size+val_size:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"Data ready: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test