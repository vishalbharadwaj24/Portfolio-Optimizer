import yfinance as yf
import pandas as pd

def get_stock_data(stocks):

    all_data = []

    for stock in stocks:
        try:
            df = yf.download(stock, period="1y")

            # Extract Close column properly
            df = df[["Close"]]

            # Rename column to stock name
            df.columns = [stock]

            all_data.append(df)

        except Exception as e:
            print(f"Failed to download {stock}: {e}")

    if len(all_data) == 0:
        raise ValueError("No valid stock data fetched")

    # Combine all stocks
    data = pd.concat(all_data, axis=1)

    data = data.dropna()

    return data