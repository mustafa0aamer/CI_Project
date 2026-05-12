"""
data_loader.py — Market Data Download & Preprocessing
======================================================
Downloads historical stock prices from Yahoo Finance (yfinance),
computes annualized returns and covariance matrix, and builds
sector mappings for the constraint system.

This module is INDEPENDENT of the PSO algorithm — it only prepares data.

Data flow:
  yfinance API → daily prices → daily returns → annualized mean + covariance

References:
  - yfinance library: https://pypi.org/project/yfinance/
  - Annualization: multiply daily mean by 252, daily cov by 252
    (252 = approximate trading days per year)
"""

import numpy as np
import pandas as pd
import yfinance as yf


def download_market_data(tickers, start_date="2022-01-01", end_date="2025-01-01"):
    """
    Download historical adjusted close prices from Yahoo Finance.

    Parameters
    ----------
    tickers : list of str
        Stock ticker symbols (e.g., ["AAPL", "MSFT", "GOOGL"]).
    start_date : str
        Start date in "YYYY-MM-DD" format.
    end_date : str
        End date in "YYYY-MM-DD" format.

    Returns
    -------
    prices : pd.DataFrame
        Daily adjusted close prices, shape (days, N_stocks).
        Columns = ticker symbols, Index = dates.
    """
    print(f"  Downloading prices for {len(tickers)} tickers...")
    print(f"  Period: {start_date} to {end_date}")

    # Download from Yahoo Finance
    data = yf.download(tickers, start=start_date, end=end_date,
                       auto_adjust=True, progress=False)

    # Extract close prices
    if len(tickers) == 1:
        prices = data[["Close"]].copy()
        prices.columns = tickers
    else:
        prices = data["Close"].copy()

    # Drop any tickers that have no data (delisted, wrong symbol, etc.)
    missing = prices.columns[prices.isna().all()]
    if len(missing) > 0:
        print(f"  WARNING: No data for {list(missing)}. Dropping them.")
        prices = prices.drop(columns=missing)

    # Drop rows with any NaN (incomplete trading days)
    prices = prices.dropna()

    print(f"  Downloaded {len(prices)} trading days for {len(prices.columns)} stocks.")
    return prices


def compute_returns_and_covariance(prices):
    """
    Compute annualized mean returns and covariance matrix from daily prices.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily adjusted close prices (from download_market_data).

    Returns
    -------
    mean_returns : np.ndarray, shape (N,)
        Annualized mean return per stock.
    cov_matrix : np.ndarray, shape (N, N)
        Annualized covariance matrix.
    tickers : list of str
        List of ticker symbols (in order matching the arrays).
    """
    # Daily returns: (price_today - price_yesterday) / price_yesterday
    daily_returns = prices.pct_change().dropna()

    # Annualize: multiply by 252 trading days
    # This is standard practice (Markowitz framework assumes annualized values)
    mean_returns = daily_returns.mean().values * 252
    cov_matrix = daily_returns.cov().values * 252

    tickers = list(prices.columns)

    print(f"  Computed returns & covariance for {len(tickers)} stocks.")
    print(f"  Return range: [{mean_returns.min():.4f}, {mean_returns.max():.4f}]")

    return mean_returns, cov_matrix, tickers


def load_dataset(tickers, sector_map_dict, start_date="2022-01-01",
                 end_date="2025-01-01"):
    """
    One-call function: download data + compute everything needed for PSO.

    Parameters
    ----------
    tickers : list of str
        Stock tickers to download.
    sector_map_dict : dict
        {ticker: sector_name}. E.g., {"AAPL": "Technology"}.
    start_date, end_date : str
        Date range for historical prices.

    Returns
    -------
    data : dict
        Contains: mean_returns, cov_matrix, tickers, sector_map (as list).
    """
    # Step 1: Download prices
    prices = download_market_data(tickers, start_date, end_date)

    # Step 2: Compute returns and covariance
    mean_returns, cov_matrix, valid_tickers = compute_returns_and_covariance(prices)

    # Step 3: Build sector map as a LIST (index-aligned with tickers)
    # sector_map[i] = sector name for asset i
    sector_map = []
    for t in valid_tickers:
        sector = sector_map_dict.get(t, "Other")
        sector_map.append(sector)

    # Print sector summary
    from collections import Counter
    sector_counts = Counter(sector_map)
    print(f"  Sectors: {dict(sector_counts)}")

    return {
        "mean_returns": mean_returns,
        "cov_matrix": cov_matrix,
        "tickers": valid_tickers,
        "sector_map": sector_map,
        "n_assets": len(valid_tickers),
    }


# =============================================================================
# PRE-DEFINED TICKER LISTS & SECTOR MAPS
# =============================================================================
# These are ready-to-use datasets. Just call load_dataset() with them.

# --- SMALL DATASET: 10 US Large-Cap Stocks ---
TICKERS_SMALL = [
    "AAPL",   # Apple - Technology
    "MSFT",   # Microsoft - Technology
    "GOOGL",  # Alphabet - Technology
    "JNJ",    # Johnson & Johnson - Healthcare
    "PFE",    # Pfizer - Healthcare
    "JPM",    # JPMorgan Chase - Financial Services
    "BAC",    # Bank of America - Financial Services
    "XOM",    # ExxonMobil - Energy
    "PG",     # Procter & Gamble - Consumer Defensive
    "KO",     # Coca-Cola - Consumer Defensive
]

SECTORS_SMALL = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "JNJ": "Healthcare", "PFE": "Healthcare",
    "JPM": "Financial Services", "BAC": "Financial Services",
    "XOM": "Energy",
    "PG": "Consumer Defensive", "KO": "Consumer Defensive",
}

# --- MEDIUM DATASET: 30 US Stocks (Dow Jones-like) ---
TICKERS_MEDIUM = [
    # Technology (7)
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "INTC",
    # Healthcare (5)
    "JNJ", "PFE", "UNH", "MRK", "ABBV",
    # Financial Services (5)
    "JPM", "BAC", "GS", "V", "MA",
    # Energy (3)
    "XOM", "CVX", "COP",
    # Consumer Defensive (4)
    "PG", "KO", "PEP", "WMT",
    # Consumer Discretionary (3)
    "AMZN", "HD", "NKE",
    # Industrials (3)
    "CAT", "BA", "HON",
]
# Remove duplicate AMZN
TICKERS_MEDIUM = list(dict.fromkeys(TICKERS_MEDIUM))

SECTORS_MEDIUM = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "AMZN": "Technology", "META": "Technology", "NVDA": "Technology",
    "INTC": "Technology",
    "JNJ": "Healthcare", "PFE": "Healthcare", "UNH": "Healthcare",
    "MRK": "Healthcare", "ABBV": "Healthcare",
    "JPM": "Financial Services", "BAC": "Financial Services",
    "GS": "Financial Services", "V": "Financial Services",
    "MA": "Financial Services",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "PG": "Consumer Defensive", "KO": "Consumer Defensive",
    "PEP": "Consumer Defensive", "WMT": "Consumer Defensive",
    "HD": "Consumer Discretionary", "NKE": "Consumer Discretionary",
    "CAT": "Industrials", "BA": "Industrials", "HON": "Industrials",
}

# --- LARGE DATASET: 100 US Stocks (S&P 500 subset) ---
TICKERS_LARGE = [
    # Technology (20)
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "INTC", "CSCO",
    "ORCL", "CRM", "ADBE", "AMD", "QCOM", "TXN", "AVGO", "NOW",
    "INTU", "AMAT", "MU", "SNPS",
    # Healthcare (15)
    "JNJ", "PFE", "UNH", "MRK", "ABBV", "TMO", "ABT", "DHR",
    "LLY", "BMY", "AMGN", "GILD", "ISRG", "MDT", "SYK",
    # Financial Services (15)
    "JPM", "BAC", "GS", "V", "MA", "WFC", "MS", "BLK",
    "SCHW", "AXP", "C", "USB", "PNC", "CME", "ICE",
    # Energy (8)
    "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "VLO", "MPC",
    # Consumer Defensive (10)
    "PG", "KO", "PEP", "WMT", "COST", "PM", "MO", "CL",
    "KMB", "GIS",
    # Consumer Discretionary (10)
    "HD", "NKE", "MCD", "SBUX", "TGT", "LOW", "TJX", "ROST",
    "YUM", "DG",
    # Industrials (10)
    "CAT", "BA", "HON", "UNP", "RTX", "DE", "LMT", "GD",
    "MMM", "GE",
    # Utilities (5)
    "NEE", "DUK", "SO", "D", "AEP",
    # Real Estate (4)
    "AMT", "PLD", "CCI", "EQIX",
    # Communication (3)
    "DIS", "CMCSA", "NFLX",
]

SECTORS_LARGE = {}
_sector_assignments = [
    (["AAPL","MSFT","GOOGL","AMZN","META","NVDA","INTC","CSCO","ORCL","CRM",
      "ADBE","AMD","QCOM","TXN","AVGO","NOW","INTU","AMAT","MU","SNPS"], "Technology"),
    (["JNJ","PFE","UNH","MRK","ABBV","TMO","ABT","DHR","LLY","BMY",
      "AMGN","GILD","ISRG","MDT","SYK"], "Healthcare"),
    (["JPM","BAC","GS","V","MA","WFC","MS","BLK","SCHW","AXP",
      "C","USB","PNC","CME","ICE"], "Financial Services"),
    (["XOM","CVX","COP","SLB","EOG","PSX","VLO","MPC"], "Energy"),
    (["PG","KO","PEP","WMT","COST","PM","MO","CL","KMB","GIS"], "Consumer Defensive"),
    (["HD","NKE","MCD","SBUX","TGT","LOW","TJX","ROST","YUM","DG"], "Consumer Discretionary"),
    (["CAT","BA","HON","UNP","RTX","DE","LMT","GD","MMM","GE"], "Industrials"),
    (["NEE","DUK","SO","D","AEP"], "Utilities"),
    (["AMT","PLD","CCI","EQIX"], "Real Estate"),
    (["DIS","CMCSA","NFLX"], "Communication"),
]
for tickers_list, sector_name in _sector_assignments:
    for t in tickers_list:
        SECTORS_LARGE[t] = sector_name
