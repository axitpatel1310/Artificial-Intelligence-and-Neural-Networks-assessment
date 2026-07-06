import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from math import sqrt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Load Dataset
df = pd.read_csv("Stock_Price_Data_[3921].csv")
print(df.head())
print(df.info())


# Data Pre-processing
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
dataset = df[['Adj Close']].values
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(dataset)

# Create Sequences
sequence_length = 60
X = []
y = []
for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i,0])
    y.append(scaled_data[i,0])
X = np.array(X)
y = np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Train Test Split
split = int(len(X)*0.8)
X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]

# LSTM MODEL
lstm_model = Sequential()
lstm_model.add(LSTM(64,
                    return_sequences=True,
                    input_shape=(X_train.shape[1],1)))
lstm_model.add(Dropout(0.2))
lstm_model.add(LSTM(64))
lstm_model.add(Dropout(0.2))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer='adam', loss='mean_squared_error')
early_stop = EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True)
history_lstm = lstm_model.fit(X_train, y_train, epochs=50, batch_size=32,
    validation_split=0.1, callbacks=[early_stop], verbose=1 )

# LSTM Prediction
lstm_predictions = lstm_model.predict(X_test)
lstm_predictions = scaler.inverse_transform(lstm_predictions)
actual_prices = scaler.inverse_transform(y_test.reshape(-1,1))
lstm_rmse = sqrt(mean_squared_error(actual_prices,lstm_predictions))
print("LSTM RMSE :", lstm_rmse)


# GRU MODEL
gru_model = Sequential()
gru_model.add(GRU(64,return_sequences=True,input_shape=(X_train.shape[1],1)))
gru_model.add(Dropout(0.2))
gru_model.add(GRU(64))
gru_model.add(Dropout(0.2))
gru_model.add(Dense(1))
gru_model.compile(optimizer='adam',loss='mean_squared_error')
history_gru = gru_model.fit(X_train,y_train,epochs=50,batch_size=32,
    validation_split=0.1,callbacks=[early_stop],verbose=1)

# GRU Prediction
gru_predictions = gru_model.predict(X_test)
gru_predictions = scaler.inverse_transform(gru_predictions)
gru_rmse = sqrt(mean_squared_error(actual_prices,gru_predictions))
print("GRU RMSE :", gru_rmse)


# Compare Models
print("\n========================")
print("Model Comparison")
print("========================")
print("LSTM RMSE :", lstm_rmse)
print("GRU RMSE  :", gru_rmse)
if lstm_rmse < gru_rmse:
    print("LSTM performed better.")
else:
    print("GRU performed better.")


# ==========================================================
# Plot Predictions
# ==========================================================

plt.figure(figsize=(12,6))
plt.plot(actual_prices, label='Actual Price')
plt.plot(lstm_predictions, label='LSTM Prediction')
plt.plot(gru_predictions, label='GRU Prediction')
plt.title("Stock Price Prediction")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()

# ==========================================================
# Training Loss - LSTM
# ==========================================================

plt.figure(figsize=(10,5))
plt.plot(history_lstm.history['loss'], label='Training Loss')
plt.plot(history_lstm.history['val_loss'], label='Validation Loss')
plt.title("LSTM Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# ==========================================================
# Training Loss - GRU
# ==========================================================

plt.figure(figsize=(10,5))
plt.plot(history_gru.history['loss'], label='Training Loss')
plt.plot(history_gru.history['val_loss'], label='Validation Loss')
plt.title("GRU Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
print("\nProject Completed Successfully.")