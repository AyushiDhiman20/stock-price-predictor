# stock_price_predictor.py

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1. Load data
ticker = 'AAPL'  # You can change this to any stock like 'TSLA', 'GOOGL', etc.
data = yf.download(ticker, start='2015-01-01', end='2023-01-01')

# 2. Prepare data
data = data[['Close']]
data['Prediction'] = data[['Close']].shift(-30)  # Predict 30 days into the future

# 3. Create feature and label sets
X = data.drop(['Prediction'], axis=1)[:-30]
y = data['Prediction'][:-30]

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 5. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Test model
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
print(f"Mean Squared Error: {mse}")

# 7. Predict future 30 days
future = data.drop(['Prediction'], axis=1)[-30:]
forecast = model.predict(future)

# 8. Plot
plt.figure(figsize=(10, 6))
plt.title(f'{ticker} - Stock Price Prediction (next 30 days)')
plt.plot(np.arange(len(data)), data['Close'], label='Actual Price')
plt.plot(np.arange(len(data)-30, len(data)), forecast, label='Predicted Price', color='red')
plt.legend()
plt.xlabel('Days')
plt.ylabel('Price')
plt.show()
