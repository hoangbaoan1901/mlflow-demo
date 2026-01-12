import numpy as np
import pandas as pd
import tensorflow as tf
import sklearn
from datetime import datetime, date
from tensorflow.keras.models import *
from tensorflow.keras.layers import *
from tensorflow.keras.metrics import *
from sklearn.metrics import r2_score

import mlflow

mlflow.autolog()

data = pd.read_csv('~/minio-data/jrfm-2156907-cleaned.csv')
data.head()

data["Date"] = pd.to_datetime(data["Date"])

# Split data into 2 periods
start_day_p1 = pd.Timestamp(2015, 8, 7)
test_day_p1 = pd.Timestamp(2018, 4, 1)
end_day_p1 = pd.Timestamp(2018, 9, 30)

period1 = data[(data["Date"] >= start_day_p1) & (data["Date"] <= end_day_p1) ].reset_index(drop = True)
train_dataset_p1 = period1[period1["Date"] < test_day_p1].reset_index(drop = True)
test_dataset_p1 = period1[period1["Date"] >= test_day_p1].reset_index(drop = True)


start_day_p2 = pd.Timestamp(2018, 10, 1)
test_day_p2 = pd.Timestamp(2021, 10, 1)
end_day_p2 = pd.Timestamp(2022, 4, 1)

period2 = data[(data["Date"] >= start_day_p2) & (data["Date"] <= end_day_p2) ].reset_index(drop = True)
train_dataset_p2 = period2[period2["Date"] < test_day_p2].reset_index(drop = True)
test_dataset_p2 = period2[period2["Date"] >= test_day_p2].reset_index(drop = True)

train_dataset_p1 = train_dataset_p1.drop("Date", axis=1)
test_dataset_p1 = test_dataset_p1.drop("Date", axis=1)
train_dataset_p2 = train_dataset_p2.drop("Date", axis=1)
test_dataset_p2 = test_dataset_p2.drop("Date", axis=1)


print(period1.shape, period2.shape)

# Metrics
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import accuracy_score

def directional_accuracy(y_true, y_pred):
	y_test_da = np.array(y_true)
	y_pred_0 = y_pred[1:] - y_test_da[:-1]
	y_test_0 = y_true[1:] - y_test_da[:-1]
	DA = (y_pred_0<0) == (y_test_0<0)
	return np.mean(DA)*100
# Scaler
from sklearn.preprocessing import MinMaxScaler

# Random Forest
from sklearn.ensemble import RandomForestRegressor


def create_data_RF(train_dataset, test_dataset):
	X_train = train_dataset[:-1]
	Y_train = train_dataset["BTC_Close"][1:]
	X_test = test_dataset[:-1]
	Y_test = test_dataset["BTC_Close"][1:]
	return X_train, Y_train, X_test, Y_test


def train_model_RF(X_train, Y_train, X_test):
	rfr = RandomForestRegressor(max_depth=10, n_estimators=500)
	rfr.fit(X_train, Y_train)
	pred_y = rfr.predict(X_test)
	return pred_y

# LSTM
def create_data_LSTM(train_dataset, test_dataset, scaled=True, time_step=1):
	def create_sequences(data, target, time_step):
		X, y = [], []
		for i in range(len(data) - time_step):
			X.append(data[i:(i + time_step)])
			y.append(target[i + time_step])
		return np.array(X), np.array(y)

	X_train = train_dataset
	Y_train = train_dataset["BTC_Close"]
	X_test = test_dataset
	Y_test = test_dataset["BTC_Close"]
	X_train, Y_train = create_sequences(X_train, Y_train, time_step=time_step)
	X_test, Y_test = create_sequences(X_test, Y_test, time_step=time_step)
	if (scaled == True):
		scaler = MinMaxScaler()
		X_train_scaled = scaler.fit_transform(
			X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
		X_test_scaled = scaler.transform(
			X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
		X_train = X_train_scaled
		X_test = X_test_scaled

	return X_train, Y_train, X_test, Y_test

from tensorflow.keras.callbacks import EarlyStopping # type: ignore
def train_model_lstm(X_train, Y_train, X_test, epochs=30):
	model = tf.keras.Sequential([
		tf.keras.layers.LSTM(128, activation='relu', input_shape=(
			X_train.shape[1], X_train.shape[2]), return_sequences=True),
		tf.keras.layers.Dropout(0.2),
		tf.keras.layers.LSTM(128, activation='relu', return_sequences=True),
		tf.keras.layers.Dropout(0.3),
		tf.keras.layers.LSTM(256, activation='relu', return_sequences=True),
		tf.keras.layers.Dropout(0.4),
		tf.keras.layers.LSTM(256, activation='relu', return_sequences=False),
		tf.keras.layers.Dropout(0.5),
		tf.keras.layers.Dense(1)
	])
	model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae', 'mse'])
	early_stopping = EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)
	history = model.fit(X_train, Y_train, epochs=epochs)
	prediction = model.predict(X_test)
	return prediction


# Create data
## Random Forest
X_train_RF_p1, Y_train_RF_p1, X_test_RF_p1, Y_test_RF_p1 = create_data_RF(train_dataset_p1, test_dataset_p1)
## LSTM
X_train_LSTM_l1_p1, Y_train_LSTM_l1_p1, X_test_LSTM_l1_p1, Y_test_LSTM_l1_p1 = create_data_LSTM(train_dataset_p1, test_dataset_p1, True, 1)
X_train_LSTM_l3_p1, Y_train_LSTM_l3_p1, X_test_LSTM_l3_p1, Y_test_LSTM_l3_p1 = create_data_LSTM(train_dataset_p1, test_dataset_p1, True, 3)
X_train_LSTM_l7_p1, Y_train_LSTM_l7_p1, X_test_LSTM_l7_p1, Y_test_LSTM_l7_p1 = create_data_LSTM(train_dataset_p1, test_dataset_p1, True, 7)
X_train_LSTM_l14_p1, Y_train_LSTM_l14_p1, X_test_LSTM_l14_p1, Y_test_LSTM_l14_p1 = create_data_LSTM(train_dataset_p1, test_dataset_p1, True, 14)

## Random Forest
X_train_RF_p2, Y_train_RF_p2, X_test_RF_p2, Y_test_RF_p2 = create_data_RF(train_dataset_p2, test_dataset_p2)
## LSTM
X_train_LSTM_l1_p2, Y_train_LSTM_l1_p2, X_test_LSTM_l1_p2, Y_test_LSTM_l1_p2 = create_data_LSTM(train_dataset_p2, test_dataset_p2, True, 1)
X_train_LSTM_l3_p2, Y_train_LSTM_l3_p2, X_test_LSTM_l3_p2, Y_test_LSTM_l3_p2 = create_data_LSTM(train_dataset_p2, test_dataset_p2, True, 3)
X_train_LSTM_l7_p2, Y_train_LSTM_l7_p2, X_test_LSTM_l7_p2, Y_test_LSTM_l7_p2 = create_data_LSTM(train_dataset_p2, test_dataset_p2, True, 7)
X_train_LSTM_l14_p2, Y_train_LSTM_l14_p2, X_test_LSTM_l14_p2, Y_test_LSTM_l14_p2 = create_data_LSTM(train_dataset_p2, test_dataset_p2, True, 14)


RF_p1_results = []
LSTM_l1_p1_results = []
LSTM_l3_p1_results = []
LSTM_l7_p1_results = []
LSTM_l14_p1_results = []
RF_p2_results = []
LSTM_l1_p2_results = []
LSTM_l3_p2_results = []
LSTM_l7_p2_results = []
LSTM_l14_p2_results = []

for i in range(1):
	rf_p1_result = train_model_RF(X_train_RF_p1, Y_train_RF_p1, X_test_RF_p1)
	lstm_l1_p1_result = train_model_lstm(X_train_LSTM_l1_p1, Y_train_LSTM_l1_p1, X_test_LSTM_l1_p1)
	lstm_l3_p1_result = train_model_lstm(X_train_LSTM_l3_p1, Y_train_LSTM_l3_p1, X_test_LSTM_l3_p1)
	lstm_l7_p1_result = train_model_lstm(X_train_LSTM_l7_p1, Y_train_LSTM_l7_p1, X_test_LSTM_l7_p1)
	lstm_l14_p1_result = train_model_lstm(X_train_LSTM_l14_p1, Y_train_LSTM_l14_p1, X_test_LSTM_l14_p1)
	rf_p2_result = train_model_RF(X_train_RF_p2, Y_train_RF_p2, X_test_RF_p2)
	lstm_l1_p2_result = train_model_lstm(X_train_LSTM_l1_p2, Y_train_LSTM_l1_p2, X_test_LSTM_l1_p2, epochs=10)
	lstm_l3_p2_result = train_model_lstm(X_train_LSTM_l3_p2, Y_train_LSTM_l3_p2, X_test_LSTM_l3_p2, epochs=10)
	lstm_l7_p2_result = train_model_lstm(X_train_LSTM_l7_p2, Y_train_LSTM_l7_p2, X_test_LSTM_l7_p2, epochs=10)
	lstm_l14_p2_result = train_model_lstm(X_train_LSTM_l14_p2, Y_train_LSTM_l14_p2, X_test_LSTM_l14_p2, epochs=10)
	RF_p1_results.append(rf_p1_result)
	LSTM_l1_p1_results.append(lstm_l1_p1_result)
	LSTM_l3_p1_results.append(lstm_l3_p1_result)
	LSTM_l7_p1_results.append(lstm_l7_p1_result)
	LSTM_l14_p1_results.append(lstm_l14_p1_result)

	RF_p2_results.append(rf_p2_result)
	LSTM_l1_p2_results.append(lstm_l1_p2_result)
	LSTM_l3_p2_results.append(lstm_l3_p2_result)
	LSTM_l7_p2_results.append(lstm_l7_p2_result)
	LSTM_l14_p2_results.append(lstm_l14_p2_result)
	

# RMSE
print("="*50 + "RMSE" + "="*50)
print("RMSE RF p1: ", root_mean_squared_error(Y_test_RF_p1, RF_p1_results[0]))
print("RMSE LSTM 1 timestep p1: ", root_mean_squared_error(Y_test_LSTM_l1_p1, LSTM_l1_p1_results[0]))
print("RMSE LSTM 3 timesteps p1: ", root_mean_squared_error(Y_test_LSTM_l3_p1, LSTM_l3_p1_results[0]))
print("RMSE LSTM 7 timesteps p1: ", root_mean_squared_error(Y_test_LSTM_l7_p1, LSTM_l7_p1_results[0]))
print("RMSE LSTM 14 timesteps p1: ", root_mean_squared_error(Y_test_LSTM_l14_p1, LSTM_l14_p1_results[0]))

print("RMSE RF p2: ", root_mean_squared_error(Y_test_RF_p2, RF_p2_results[0]))
print("RMSE LSTM 1 timestep p2: ", root_mean_squared_error(Y_test_LSTM_l1_p2, LSTM_l1_p2_results[0]))
print("RMSE LSTM 3 timesteps p2: ", root_mean_squared_error(Y_test_LSTM_l3_p2, LSTM_l3_p2_results[0]))
print("RMSE LSTM 7 timesteps p2: ", root_mean_squared_error(Y_test_LSTM_l7_p2, LSTM_l7_p2_results[0]))
print("RMSE LSTM 14 timesteps p2: ", root_mean_squared_error(Y_test_LSTM_l14_p2, LSTM_l14_p2_results[0]))

# MAPE
print("="*50 + "MAPE" + "="*50)
print("MAPE RF p1: ", mean_absolute_percentage_error(Y_test_RF_p1, RF_p1_results[0]))
print("MAPE LSTM 1 timestep p1: ", mean_absolute_percentage_error(Y_test_LSTM_l1_p1, LSTM_l1_p1_results[0]))
print("MAPE LSTM 3 timesteps p1: ", mean_absolute_percentage_error(Y_test_LSTM_l3_p1, LSTM_l3_p1_results[0]))
print("MAPE LSTM 7 timesteps p1: ", mean_absolute_percentage_error(Y_test_LSTM_l7_p1, LSTM_l7_p1_results[0]))
print("MAPE LSTM 14 timesteps p1: ", mean_absolute_percentage_error(Y_test_LSTM_l14_p1, LSTM_l14_p1_results[0]))

print("MAPE RF p2: ", mean_absolute_percentage_error(Y_test_RF_p2, RF_p2_results[0]))
print("MAPE LSTM 1 timestep p2: ", mean_absolute_percentage_error(Y_test_LSTM_l1_p2, LSTM_l1_p2_results[0]))
print("MAPE LSTM 3 timesteps p2: ", mean_absolute_percentage_error(Y_test_LSTM_l3_p2, LSTM_l3_p2_results[0]))
print("MAPE LSTM 7 timesteps p2: ", mean_absolute_percentage_error(Y_test_LSTM_l7_p2, LSTM_l7_p2_results[0]))
print("MAPE LSTM 14 timesteps p2: ", mean_absolute_percentage_error(Y_test_LSTM_l14_p2, LSTM_l14_p2_results[0]))


# DA
print("="*50 + "DA" + "="*50)
print("DA RF p1: ", directional_accuracy(Y_test_RF_p1, RF_p1_results[0]))
print("DA LSTM 1 timestep p1: ", directional_accuracy(Y_test_LSTM_l1_p1, LSTM_l1_p1_results[0]))
print("DA LSTM 3 timesteps p1: ", directional_accuracy(Y_test_LSTM_l3_p1, LSTM_l3_p1_results[0]))
print("DA LSTM 7 timesteps p1: ", directional_accuracy(Y_test_LSTM_l7_p1, LSTM_l7_p1_results[0]))
print("DA LSTM 14 timesteps p1: ", directional_accuracy(Y_test_LSTM_l14_p1, LSTM_l14_p1_results[0]))

print("DA RF p2: ", directional_accuracy(Y_test_RF_p2, RF_p2_results[0]))
print("DA LSTM 1 timestep p2: ", directional_accuracy(Y_test_LSTM_l1_p2, LSTM_l1_p2_results[0]))
print("DA LSTM 3 timesteps p2: ", directional_accuracy(Y_test_LSTM_l3_p2, LSTM_l3_p2_results[0]))
print("DA LSTM 7 timesteps p2: ", directional_accuracy(Y_test_LSTM_l7_p2, LSTM_l7_p2_results[0]))
print("DA LSTM 14 timesteps p2: ", directional_accuracy(Y_test_LSTM_l14_p2, LSTM_l14_p2_results[0]))
