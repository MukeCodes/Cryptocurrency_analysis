import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import matplotlib.pyplot as plt
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime, timedelta

# Function to generate mock sentiment data
def generate_mock_sentiment_data(start_date, end_date):
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    sentiment_scores = np.random.uniform(-1, 1, len(dates))
    sentiment_data = pd.DataFrame({'Date': dates, 'Sentiment Score': sentiment_scores})
    sentiment_data.set_index('Date', inplace=True)
    return sentiment_data

# Function to fetch cryptocurrency data
def get_crypto_data(symbol, start_date, end_date):
    try:
        # Download data from Yahoo Finance
        data = yf.download(symbol, start=start_date, end=end_date)
        if data.empty:
            raise ValueError("Downloaded data is empty. Check the symbol or date range.")
        
        # Flatten multi-level columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(1)
        
        # Calculate daily returns and rolling volatility
        data['Daily Return'] = data['Close'].pct_change()
        data['Volatility (7d)'] = data['Daily Return'].rolling(window=7).std()
        data['Volatility (30d)'] = data['Daily Return'].rolling(window=30).std()
        return data
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None

# Step 1: Get cryptocurrency data
crypto_data = get_crypto_data('BTC-USD', '2020-01-01', '2023-12-31')
if crypto_data is None:
    print("Failed to download cryptocurrency data. Exiting.")
    exit()

# Step 2: Generate mock sentiment data
sentiment_data = generate_mock_sentiment_data('2020-01-01', '2023-12-31')

# Reset indices to clean them
crypto_data = crypto_data.reset_index()
sentiment_data = sentiment_data.reset_index()

# Convert date columns to datetime
crypto_data['Date'] = pd.to_datetime(crypto_data['Date'])
sentiment_data['Date'] = pd.to_datetime(sentiment_data['Date'])

# Set Date as index for both datasets
crypto_data.set_index('Date', inplace=True)
sentiment_data.set_index('Date', inplace=True)

# Merge sentiment data with cryptocurrency data
crypto_data_with_sentiment = pd.concat([crypto_data, sentiment_data], axis=1)

# Step 3: Prepare data for modeling
# Add lagged features
crypto_data_with_sentiment['Lagged Sentiment'] = crypto_data_with_sentiment['Sentiment Score'].shift(1)
crypto_data_with_sentiment['Lagged Return'] = crypto_data_with_sentiment['Daily Return'].shift(1)

# Drop rows with NaN values (caused by lagging)
model_data = crypto_data_with_sentiment.dropna()

# Features (independent variables)
X = model_data[['Lagged Sentiment', 'Lagged Return', 'Volatility (7d)', 'Volatility (30d)']]

# Target (dependent variable: daily return)
y = model_data['Daily Return']

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train the model
reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

# Step 5: Evaluate the model
y_pred = reg_model.predict(X_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

# Step 6: Visualizations

# Plot Closing Price
plt.figure(figsize=(12, 6))
plt.plot(crypto_data_with_sentiment.index, crypto_data_with_sentiment['Close'], label='Closing Price', linewidth=1.5)
plt.title('Cryptocurrency Closing Price Over Time')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()

# Plot Daily Returns
plt.figure(figsize=(12, 6))
plt.plot(crypto_data_with_sentiment.index, crypto_data_with_sentiment['Daily Return'], label='Daily Returns', linewidth=1)
plt.axhline(0, color='red', linestyle='--', linewidth=0.8)
plt.title('Cryptocurrency Daily Returns Over Time')
plt.xlabel('Date')
plt.ylabel('Daily Returns')
plt.legend()
plt.show()

# Plot Rolling Volatility
plt.figure(figsize=(12, 6))
plt.plot(crypto_data_with_sentiment.index, crypto_data_with_sentiment['Volatility (7d)'], label='7-Day Rolling Volatility', linewidth=1)
plt.plot(crypto_data_with_sentiment.index, crypto_data_with_sentiment['Volatility (30d)'], label='30-Day Rolling Volatility', linewidth=1)
plt.title('Rolling Volatility Over Time')
plt.xlabel('Date')
plt.ylabel('Volatility (Standard Deviation)')
plt.legend()
plt.show()

# Plot Sentiment Scores
plt.figure(figsize=(12, 6))
plt.plot(crypto_data_with_sentiment.index, crypto_data_with_sentiment['Sentiment Score'], label='Sentiment Score', color='orange', linewidth=1)
plt.title('Sentiment Score Over Time')
plt.xlabel('Date')
plt.ylabel('Sentiment Score')
plt.legend()
plt.show()

# Scatter plot: Actual vs. Predicted Returns
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.title('Actual vs. Predicted Daily Returns')
plt.xlabel('Actual Returns')
plt.ylabel('Predicted Returns')
plt.grid(True)
plt.show()
