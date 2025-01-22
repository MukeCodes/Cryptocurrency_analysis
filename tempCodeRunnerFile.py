    data['Volatility (7d)'] = data['Daily Return'].rolling(window=7).std()
    data['Volatility (30d)'] = data['Daily Return'].rolling(window=30).std()