import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import joblib
import os

def train():
    print("Loading data...")
    dataset_path = '../mental_health.csv'
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        return
    
    df = pd.read_csv(dataset_path)
    
    # Select more impactful features
    features = [
        'Age',
        'Sleep_Hours', 
        'Work_Study_Hours', 
        'Social_Media_Usage',
        'Physical_Activity',
        'Anxiety',
        'Depression',
        'Burnout'
    ]
    target = 'Stress_Level'
    
    # Drop rows with NaN
    df = df.dropna(subset=features + [target])
    
    # Preprocessing: Map Physical_Activity to numerical
    activity_map = {'Low': 0, 'Medium': 1, 'High': 2}
    df['Physical_Activity'] = df['Physical_Activity'].map(activity_map)
    
    X = df[features]
    y = df[target]

    print("Preprocessing data...")
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Train test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    print("Building ANN model...")
    # L2 regularization to prevent overfitting and improve generalization
    l2_reg = tf.keras.regularizers.l2(0.001)
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2_reg, input_shape=(X_train.shape[1],)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2_reg),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=l2_reg),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='linear')
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    # Callbacks: Early stopping and Learning Rate reduction
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.00001)

    print("Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=500,
        batch_size=32,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    print("Evaluating model...")
    y_pred = model.predict(X_test).flatten()
    
    # Calculate metrics and round to 3 decimals
    mae = round(float(mean_absolute_error(y_test, y_pred)), 3)
    mse = round(float(mean_squared_error(y_test, y_pred)), 3)
    r2 = round(float(r2_score(y_test, y_pred)), 3)
    
    # Determine model status based on updated thresholds
    train_loss = history.history['loss'][-1]
    val_loss = history.history['val_loss'][-1]
    
    status = "Good Fit"
    if val_loss > train_loss * 1.5:
        status = "Overfitting"
    elif r2 >= 0.18:
        status = "Good Fit"
    elif r2 >= 0.10:
        status = "Fair Fit"
    else:
        status = "Underfitting"
        
    print(f"Metrics - MAE: {mae}, MSE: {mse}, R2: {r2}, Status: {status}")
    
    # Save chart sample (Top 30 samples)
    actual_vs_predicted = [
        {"actual": float(round(float(a), 3)), "predicted": float(round(float(p), 3))}
        for a, p in zip(y_test[:30], y_pred[:30])
    ]
    
    metrics_data = {
        "mae": mae,
        "mse": mse,
        "r2": r2,
        "status": status,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "chart_data": actual_vs_predicted
    }
    
    print("Saving model and metrics...")
    model.save('model.keras')
    joblib.dump(scaler, 'scaler.pkl')
    with open('metrics.json', 'w') as f:
        json.dump(metrics_data, f)
    
    print("Done!")

if __name__ == '__main__':
    train()
