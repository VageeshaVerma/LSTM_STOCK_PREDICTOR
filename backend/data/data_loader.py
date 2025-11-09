# backend/data/data_loader.py
import yfinance as yf
import pandas as pd
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def fetch_history_df(ticker: str, period: str = "6mo", interval: str = "1d"):
    """
    Returns a DataFrame with Date column and columns: Open, High, Low, Close, Volume
    If there is no data, returns None.
    """
    try:
        if not ticker:
            logger.error("fetch_history_df called with empty ticker")
            return None

        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval, auto_adjust=True)

        if df is None or df.empty:
            logger.warning("No data returned from yfinance for %s (period=%s interval=%s)", ticker, period, interval)
            return None

        # Make sure expected columns exist
        cols = ["Open", "High", "Low", "Close", "Volume"]
        for c in cols:
            if c not in df.columns:
                logger.warning("Missing column %s in fetched data for %s", c, ticker)
                df[c] = pd.NA

        df = df.reset_index()  # Date becomes a column
        # Ensure Date is datetime (yfinance usually gives datetime index)
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)
        df["Date"] = pd.to_datetime(df["Date"])

        # Keep only relevant columns, ensure order
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]

        return df
    except Exception as e:
        logger.exception("Error fetching data for %s: %s", ticker, e)
        return None
