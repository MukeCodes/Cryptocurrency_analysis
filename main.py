import ssl
import argparse
import matplotlib.pyplot as plt
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime, timedelta

# SSL context for yfinance download
ssl._create_default_https_context = ssl._create_unverified_context

def generate_mock_sentiment_data(start_date, end_date):
    """Generates mock sentiment data for a given date range."""
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    sentiment_scores = np.random.uniform(-1, 1, len(dates))
    sentiment_data = pd.DataFrame({'Date': dates, 'Sentiment Score': sentiment_scores})
    sentiment_data.set_index('Date', inplace=True)
    return sentiment_data

def get_crypto_data(symbol, start_date, end_date):
    """Fetches cryptocurrency data from Yahoo Finance and calculates technical indicators."""
    try:
        data = yf.download(symbol, start=start_date, end=end_date)
        if data.empty:
            raise ValueError("Downloaded data is empty. Check the symbol or date range.")
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(1)
            
        # Standard features
        data['Daily Return'] = data['Close'].pct_change()
        data['Volatility (7d)'] = data['Daily Return'].rolling(window=7).std()
        data['Volatility (30d)'] = data['Daily Return'].rolling(window=30).std()

        # Calculate MACD
        ema_12 = data['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = data['Close'].ewm(span=26, adjust=False).mean()
        data['MACD'] = ema_12 - ema_26
        data['Signal Line'] = data['MACD'].ewm(span=9, adjust=False).mean()

        # Calculate RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        return data
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None

def prepare_data(crypto_data, sentiment_data):
    """Merges crypto and sentiment data and prepares it for modeling."""
    crypto_data = crypto_data.reset_index()
    sentiment_data = sentiment_data.reset_index()

    crypto_data['Date'] = pd.to_datetime(crypto_data['Date'])
    sentiment_data['Date'] = pd.to_datetime(sentiment_data['Date'])

    crypto_data.set_index('Date', inplace=True)
    sentiment_data.set_index('Date', inplace=True)

    merged_data = pd.concat([crypto_data, sentiment_data], axis=1)
    merged_data['Lagged Sentiment'] = merged_data['Sentiment Score'].shift(1)
    merged_data['Lagged Return'] = merged_data['Daily Return'].shift(1)
    merged_data['Lagged MACD'] = merged_data['MACD'].shift(1)
    merged_data['Lagged RSI'] = merged_data['RSI'].shift(1)
    
    return merged_data.dropna()

def train_and_evaluate_model(model_data):
    """Trains a linear regression model and evaluates its performance."""
    X = model_data[['Lagged Sentiment', 'Lagged Return', 'Volatility (7d)', 'Volatility (30d)', 'Lagged MACD', 'Lagged RSI']]
    y = model_data['Daily Return']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
    reg_model.fit(X_train, y_train)
    y_pred = reg_model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Mean Squared Error: {mse}")
    print(f"R-squared: {r2}")
    
    return y_test, y_pred

def plot_results(data, y_test, y_pred):
    """Generates and displays plots for the analysis."""
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['Close'], label='Closing Price', linewidth=1.5)
    plt.title('Cryptocurrency Closing Price Over Time')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['Daily Return'], label='Daily Returns', linewidth=1)
    plt.axhline(0, color='red', linestyle='--', linewidth=0.8)
    plt.title('Cryptocurrency Daily Returns Over Time')
    plt.xlabel('Date')
    plt.ylabel('Daily Returns')
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['Volatility (7d)'], label='7-Day Rolling Volatility', linewidth=1)
    plt.plot(data.index, data['Volatility (30d)'], label='30-Day Rolling Volatility', linewidth=1)
    plt.title('Rolling Volatility Over Time')
    plt.xlabel('Date')
    plt.ylabel('Volatility (Standard Deviation)')
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['Sentiment Score'], label='Sentiment Score', color='orange', linewidth=1)
    plt.title('Sentiment Score Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sentiment Score')
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.title('Actual vs. Predicted Daily Returns')
    plt.xlabel('Actual Returns')
    plt.ylabel('Predicted Returns')
    plt.grid(True)
    plt.show()

    # Plot MACD
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['MACD'], label='MACD', color='blue')
    plt.plot(data.index, data['Signal Line'], label='Signal Line', color='red')
    plt.title('MACD and Signal Line Over Time')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.show()

    # Plot RSI
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['RSI'], label='RSI', color='purple')
    plt.axhline(70, color='red', linestyle='--', linewidth=0.8)
    plt.axhline(30, color='green', linestyle='--', linewidth=0.8)
    plt.title('RSI Over Time')
    plt.xlabel('Date')
    plt.ylabel('RSI')
    plt.legend()
    plt.show()

def main(symbol, start_date, end_date):
    """Main function to run the cryptocurrency analysis."""
    print(f"Fetching data for {symbol} from {start_date} to {end_date}...")
    crypto_data = get_crypto_data(symbol, start_date, end_date)
    if crypto_data is None:
        print("Failed to download cryptocurrency data. Exiting.")
        return

    print("Generating mock sentiment data...")
    sentiment_data = generate_mock_sentiment_data(start_date, end_date)

    print("Preparing data for modeling...")
    model_data = prepare_data(crypto_data, sentiment_data)

    print("Training and evaluating model...")
    y_test, y_pred = train_and_evaluate_model(model_data)

    print("Plotting results...")
    # Pass the merged data with sentiment for plotting
    crypto_data_with_sentiment = pd.concat([crypto_data, sentiment_data], axis=1).dropna()
    plot_results(crypto_data_with_sentiment, y_test, y_pred)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Cryptocurrency Analysis Tool')
    parser.add_argument('--symbol', type=str, default='BTC-USD', help='Cryptocurrency symbol (e.g., BTC-USD)')
    parser.add_argument('--start_date', type=str, default='2020-01-01', help='Start date in YYYY-MM-DD format')
    parser.add_argument('--end_date', type=str, default='2023-12-31', help='End date in YYYY-MM-DD format')
    args = parser.parse_args()

    main(args.symbol, args.start_date, args.end_date)