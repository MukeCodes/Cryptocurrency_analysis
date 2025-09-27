import ssl
import argparse
import matplotlib.pyplot as plt
from pycoingecko import CoinGeckoAPI
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from datetime import datetime, timedelta



def get_real_sentiment_data(start_date, end_date):
    """ 
    Performs sentiment analysis on a sample of headlines.
    
    This is a placeholder function. To use real data, you would replace the 
    `sample_headlines` list with data fetched from a news API or social media.
    """
    print("Performing sentiment analysis on sample data...")
    sia = SentimentIntensityAnalyzer()

    # --- Placeholder: Replace this with your actual data source ---
    # Example: Fetch news from NewsAPI, Twitter, Reddit, etc.
    # For demonstration, we use a static list of headlines with dates.
    sample_headlines = [
        {'date': '2025-09-26', 'headline': 'Bitcoin surges past $50,000, showing strong bullish momentum.'},
        {'date': '2025-09-25', 'headline': 'Ethereum developers announce successful merge, critics remain skeptical.'},
        {'date': '2025-09-24', 'headline': 'Regulatory uncertainty continues to cast a shadow over the crypto market.'},
        {'date': '2025-09-23', 'headline': 'Altcoins like Solana and Cardano see massive gains this week.'},
        {'date': '2025-09-22', 'headline': 'Major financial institution announces plans to adopt blockchain technology.'},
        {'date': '2025-09-21', 'headline': 'Fears of inflation drive more investors towards cryptocurrency as a hedge.'},
        {'date': '2025-09-20', 'headline': 'A new DeFi protocol was exploited for millions, highlighting security risks.'},
    ]
    # --- End of Placeholder ---

    # Analyze sentiment and create a DataFrame
    sentiment_data = []
    for item in sample_headlines:
        score = sia.polarity_scores(item['headline'])['compound']
        sentiment_data.append({'Date': pd.to_datetime(item['date']), 'Sentiment Score': score})
    
    df = pd.DataFrame(sentiment_data)
    df.set_index('Date', inplace=True)
    
    # Forward-fill sentiment scores to cover the entire date range
    all_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    df = df.reindex(all_dates, method='ffill').fillna(0)

    return df

def get_crypto_data(symbol, start_date, end_date):
    """Fetches cryptocurrency data from CoinGecko and calculates technical indicators."""
    try:
        cg = CoinGeckoAPI()
        
        # Basic symbol mapping
        symbol_map = {
            'BTC-USD': {'id': 'bitcoin', 'vs': 'usd'},
            'ETH-USD': {'id': 'ethereum', 'vs': 'usd'},
        }
        
        if symbol not in symbol_map:
            raise ValueError(f"Symbol {symbol} not supported. Please use one of {list(symbol_map.keys())}")

        coin_id = symbol_map[symbol]['id']
        vs_currency = symbol_map[symbol]['vs']

        # Convert dates to timestamps
        from_timestamp = datetime.strptime(start_date, '%Y-%m-%d').timestamp()
        to_timestamp = datetime.strptime(end_date, '%Y-%m-%d').timestamp()

        # Fetch data
        chart = cg.get_coin_market_chart_range_by_id(
            id=coin_id, 
            vs_currency=vs_currency, 
            from_timestamp=from_timestamp, 
            to_timestamp=to_timestamp
        )

        if not chart or not chart.get('prices'):
            raise ValueError("Downloaded data is empty. Check the symbol or date range.")

        # Process data into DataFrame, resampling to ensure unique daily entries
        prices = chart['prices']
        data = pd.DataFrame(prices, columns=['Date', 'Close'])
        data['Date'] = pd.to_datetime(data['Date'], unit='ms')
        data = data.set_index('Date').resample('D').last()
        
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
    # Normalize index to midnight for proper alignment
    crypto_data.index = crypto_data.index.normalize()
    sentiment_data.index = sentiment_data.index.normalize()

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

    print("Getting real sentiment data...")
    sentiment_data = get_real_sentiment_data(start_date, end_date)

    print("Preparing data for modeling...")
    model_data = prepare_data(crypto_data, sentiment_data)

    print("Training and evaluating model...")
    y_test, y_pred = train_and_evaluate_model(model_data)

    print("Plotting results...")
    # Pass the merged data with sentiment for plotting
    crypto_data_with_sentiment = pd.concat([crypto_data, sentiment_data], axis=1).dropna()
    plot_results(crypto_data_with_sentiment, y_test, y_pred)

if __name__ == '__main__':
    # Calculate dynamic default dates (last 90 days)
    today = datetime.now()
    end_date_default = today.strftime('%Y-%m-%d')
    start_date_default = (today - timedelta(days=90)).strftime('%Y-%m-%d')

    parser = argparse.ArgumentParser(description='Cryptocurrency Analysis Tool')
    parser.add_argument('--symbol', type=str, default='BTC-USD', help='Cryptocurrency symbol (e.g., BTC-USD)')
    parser.add_argument('--start_date', type=str, default=start_date_default, help='Start date in YYYY-MM-DD format')
    parser.add_argument('--end_date', type=str, default=end_date_default, help='End date in YYYY-MM-DD format')
    args = parser.parse_args()

    main(args.symbol, args.start_date, args.end_date)