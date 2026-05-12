
import numpy as np
import pandas as pd
import yfinance as yf


def download_market_data(tickers, start_date="2022-01-01", end_date="2025-01-01"):
    print(f"  Downloading prices for {len(tickers)} tickers...")
    print(f"  Period: {start_date} to {end_date}")

    data = yf.download(tickers, start=start_date, end=end_date,
                       auto_adjust=True, progress=False)

    if len(tickers) == 1:
        prices = data[["Close"]].copy()
        prices.columns = tickers
    else:
        prices = data["Close"].copy()

    missing = prices.columns[prices.isna().all()]
    if len(missing) > 0:
        print(f"  WARNING: No data for {list(missing)}. Dropping them.")
        prices = prices.drop(columns=missing)

    prices = prices.dropna()

    print(f"  Downloaded {len(prices)} trading days for {len(prices.columns)} stocks.")
    return prices


def compute_returns_and_covariance(prices):
    daily_returns = prices.pct_change().dropna()

    mean_returns = daily_returns.mean().values * 252
    cov_matrix = daily_returns.cov().values * 252

    tickers = list(prices.columns)

    print(f"  Computed returns & covariance for {len(tickers)} stocks.")
    print(f"  Return range: [{mean_returns.min():.4f}, {mean_returns.max():.4f}]")

    return mean_returns, cov_matrix, tickers


def load_dataset(tickers, sector_map_dict, start_date="2022-01-01",
                 end_date="2025-01-01"):
    prices = download_market_data(tickers, start_date, end_date)

    mean_returns, cov_matrix, valid_tickers = compute_returns_and_covariance(prices)

    sector_map = []
    for t in valid_tickers:
        sector = sector_map_dict.get(t, "Other")
        sector_map.append(sector)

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


TICKERS_SMALL = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "JNJ",
    "PFE",
    "JPM",
    "BAC",
    "XOM",
    "PG",
    "KO",
]

SECTORS_SMALL = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "JNJ": "Healthcare", "PFE": "Healthcare",
    "JPM": "Financial Services", "BAC": "Financial Services",
    "XOM": "Energy",
    "PG": "Consumer Defensive", "KO": "Consumer Defensive",
}

TICKERS_MEDIUM = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "INTC",
    "JNJ", "PFE", "UNH", "MRK", "ABBV",
    "JPM", "BAC", "GS", "V", "MA",
    "XOM", "CVX", "COP",
    "PG", "KO", "PEP", "WMT",
    "AMZN", "HD", "NKE",
    "CAT", "BA", "HON",
]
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

TICKERS_LARGE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "INTC", "CSCO",
    "ORCL", "CRM", "ADBE", "AMD", "QCOM", "TXN", "AVGO", "NOW",
    "INTU", "AMAT", "MU", "SNPS",
    "JNJ", "PFE", "UNH", "MRK", "ABBV", "TMO", "ABT", "DHR",
    "LLY", "BMY", "AMGN", "GILD", "ISRG", "MDT", "SYK",
    "JPM", "BAC", "GS", "V", "MA", "WFC", "MS", "BLK",
    "SCHW", "AXP", "C", "USB", "PNC", "CME", "ICE",
    "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "VLO", "MPC",
    "PG", "KO", "PEP", "WMT", "COST", "PM", "MO", "CL",
    "KMB", "GIS",
    "HD", "NKE", "MCD", "SBUX", "TGT", "LOW", "TJX", "ROST",
    "YUM", "DG",
    "CAT", "BA", "HON", "UNP", "RTX", "DE", "LMT", "GD",
    "MMM", "GE",
    "NEE", "DUK", "SO", "D", "AEP",
    "AMT", "PLD", "CCI", "EQIX",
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
