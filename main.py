import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

# Fetch historical cryptocurrency data
def get_crypto_data(symbol, start_date, end_date):
    # Fetch 30 days extra data before the start date to avoid initial NaN values
    start_dt = datetime.strptime(start_date, '%Y-%m-%d') - timedelta(days=31)
    data = yf.download(symbol, start=start_dt, end=end_date)
    data['Daily Return'] = data['Close'].pct_change()
    data['Volatility (7d)'] = data['Daily Return'].rolling(window=7, min_periods=1).std()
    data['Volatility (30d)'] = data['Daily Return'].rolling(window=30, min_periods=1).std()
    # Filter to keep only the requested date range
    return data[start_date:]

# Example: Fetching Bitcoin Data
crypto_data = get_crypto_data('BTC-USD', start_date='2020-01-01', end_date='2023-12-31')

# Display the first few rows of data
print("Cryptocurrency Price and Volatility Data:")
print(crypto_data.head())
