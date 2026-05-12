# Data Strategy: How the Code Gets Its Data

## Question 1: How Does the Code Receive Data?

### The Standard Approach

The code gets data from **3 different sources**, depending on the type:

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA SOURCES                                  │
├─────────────────────┬───────────────────┬───────────────────────┤
│   FROM THE MARKET   │  FROM YOU (POLICY) │  FROM THE BENCHMARK  │
│   (calculated)      │  (hard-coded)      │  (read from file)    │
├─────────────────────┼───────────────────┼───────────────────────┤
│ • Mean returns μᵢ   │ • Cardinality K   │ • OR-Library .txt     │
│ • Covariance σᵢⱼ    │ • Min bound εᵢ    │   files (Hang Seng,   │
│ • Trading volume    │ • Max bound δᵢ    │   DAX, etc.)          │
│                     │ • Sector mapping   │                       │
│  ↓ via yfinance     │ • Sector limits Uₛ│  ↓ via CSV/TXT reader │
│  (API download)     │ • Transaction cost │  (file read)          │
│                     │ • Lambda λ         │                       │
└─────────────────────┴───────────────────┴───────────────────────┘
```

### Concretely, your code will work like this:

```python
# ============================================================
# config.py — ALL user-defined parameters in ONE place
# ============================================================

CONFIG = {
    # --- Investment Policy (YOU decide these) ---
    "K": 10,                          # Select exactly 10 stocks
    "epsilon": 0.02,                  # Min 2% per stock
    "delta_default": 0.20,            # Max 20% per stock (default)
    "transaction_cost": 0.001,        # 0.1% broker fee
    "lambda_values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    
    # --- Sector limits (YOU decide these) ---
    "sector_limits": {
        "Technology": 0.40,
        "Healthcare": 0.30,
        "Financial Services": 0.30,
        "Energy": 0.25,
        "Consumer Discretionary": 0.25,
    },
    "default_sector_limit": 0.20,      # For sectors not listed above
    
    # --- PSO Parameters (from Chen 2021) ---
    "swarm_size": 50,
    "max_iterations": 500,
    "w": 0.7298,
    "c1": 1.49618,
    "c2": 1.49618,
    "v_max": 0.5,
}
```

```python
# ============================================================
# data_loader.py — Market data (AUTOMATIC from yfinance)
# ============================================================

import yfinance as yf
import pandas as pd
import numpy as np

def load_market_data(tickers, start_date, end_date):
    """Download price data and compute returns + covariance."""
    
    # 1. Download prices (this is the ONLY external data source)
    prices = yf.download(tickers, start=start_date, end=end_date)["Adj Close"]
    
    # 2. Calculate daily returns
    returns = prices.pct_change().dropna()
    
    # 3. Compute the two things PSO needs:
    mean_returns = returns.mean() * 252          # Annualized mean return
    cov_matrix = returns.cov() * 252              # Annualized covariance
    
    # 4. Get volume data (for liquidity-adjusted bounds)
    volume_data = yf.download(tickers, start=start_date, end=end_date)["Volume"]
    avg_volume = volume_data.mean()
    
    return mean_returns, cov_matrix, avg_volume


def build_sector_map():
    """YOU manually define which stock belongs to which sector."""
    return {
        "AAPL": "Technology",
        "MSFT": "Technology",
        "GOOGL": "Technology",
        "AMZN": "Consumer Discretionary",
        "JNJ": "Healthcare",
        "PFE": "Healthcare",
        "JPM": "Financial Services",
        "BAC": "Financial Services",
        "XOM": "Energy",
        "CVX": "Energy",
        # ... etc for all stocks
    }


def build_liquidity_bounds(avg_volume, default_delta=0.20):
    """Set max weight based on trading volume."""
    delta = {}
    volume_75th = avg_volume.quantile(0.75)
    volume_25th = avg_volume.quantile(0.25)
    
    for ticker in avg_volume.index:
        if avg_volume[ticker] >= volume_75th:
            delta[ticker] = 0.25    # High liquidity → allow up to 25%
        elif avg_volume[ticker] >= volume_25th:
            delta[ticker] = 0.15    # Medium liquidity → up to 15%
        else:
            delta[ticker] = 0.10    # Low liquidity → up to 10%
    
    return delta
```

```python
# ============================================================
# main.py — Putting it all together
# ============================================================

from config import CONFIG
from data_loader import load_market_data, build_sector_map, build_liquidity_bounds
from pso_portfolio import run_pso

# --- Step 1: Define your stock universe ---
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "JNJ", "PFE", 
           "JPM", "BAC", "XOM", "CVX"]  # 10 stocks for small example

# --- Step 2: Load market data (automatic) ---
mean_returns, cov_matrix, avg_volume = load_market_data(
    tickers, "2023-01-01", "2025-12-31"
)

# --- Step 3: Build constraint parameters ---
sector_map = build_sector_map()
delta = build_liquidity_bounds(avg_volume)

# --- Step 4: Run PSO ---
best_portfolio = run_pso(
    mean_returns=mean_returns,
    cov_matrix=cov_matrix,
    K=CONFIG["K"],
    epsilon=CONFIG["epsilon"],
    delta=delta,
    sector_map=sector_map,
    sector_limits=CONFIG["sector_limits"],
    transaction_cost=CONFIG["transaction_cost"],
    pso_params=CONFIG,
)
```

### So to directly answer your question:

| Question | Answer |
|----------|--------|
| Does the user input parameters? | **No.** Everything is in `config.py`. Change the config → re-run. |
| Does it read from CSV files? | **For yfinance data: No** (it downloads via API). **For OR-Library benchmarks: Yes** (read from `.txt` files). |
| Is data hard-coded? | **Stock tickers + sector mapping: Yes** (you define them). **Prices + returns: No** (downloaded automatically). |
| What format is the data? | **yfinance gives you pandas DataFrames** (internally). No CSV needed. |

---

## Question 2: The "Missing Data" Problem — Is It Real?

### Yes, you're right to think about this. Here's the full breakdown:

Every parameter in your model falls into one of **3 categories**:

### Category A: Calculated from Market Data ✅ (No problem)

| Parameter | Source | How |
|-----------|--------|-----|
| Mean return $\mu_i$ | `yfinance` prices | `returns.mean() * 252` |
| Covariance $\sigma_{ij}$ | `yfinance` prices | `returns.cov() * 252` |
| Trading volume | `yfinance` volume data | `volume["AAPL"].mean()` |

**These are always available** for any publicly traded stock.

### Category B: YOUR Design Choices ✅ (No problem — you SET them)

These are **not data** — they are **investment policy decisions**. You choose them, and you justify them in your report.

| Parameter | You Set It To | Justification |
|-----------|--------------|---------------|
| Cardinality $K$ | 10 | "A manageable portfolio size for a retail investor" |
| Min bound $\epsilon_i$ | 0.02 (2%) | "Minimum meaningful investment per asset" |
| Max bound $\delta_i$ | 0.10–0.25 | "Based on asset liquidity (see Section X)" |
| Sector limits $U_s$ | 0.25–0.40 | "Standard diversification practice" |
| Transaction cost $c_i$ | 0.001 (0.1%) | "Typical online broker commission rate" |
| Lambda $\lambda$ | 0 to 1 | "Trade-off parameter for efficient frontier" |
| Swarm size | 50 | "Standard for portfolio problems (Chen 2021)" |

> [!IMPORTANT]
> **This is NOT a weakness — it's how ALL portfolio optimization works in practice.**
>
> In the real world, a fund manager decides: "I want exactly 15 stocks, max 25% in tech, broker fee is 0.1%." These are POLICY inputs, not data.
> 
> In your report, you simply write:
> *"The investment policy parameters were set as follows: K=10, ε=0.02, δ varies by liquidity..."*
> and cite realistic values.

### Category C: Sector Mapping ⚠️ (Needs manual work, but solvable)

**The problem:** `yfinance` gives you prices, but does NOT tell you which sector a stock belongs to.

**The solution (3 options):**

#### Option 1: Manual mapping (Easiest — Recommended)
For 10–30 stocks, just Google the sector and hard-code it:
```python
sector_map = {
    "AAPL": "Technology",
    "JNJ": "Healthcare",
    "JPM": "Financial Services",
    # ... manually for each stock
}
```
This takes 10 minutes and is perfectly acceptable for a course project.

#### Option 2: Use `yfinance` info (Automatic but slower)
```python
import yfinance as yf
ticker = yf.Ticker("AAPL")
sector = ticker.info.get("sector", "Unknown")  # Returns "Technology"
```
This works but is slow (one API call per stock) and sometimes returns errors.

#### Option 3: Use a pre-built CSV
Download a free S&P 500 stock list with sectors from Wikipedia or similar:
```python
sp500 = pd.read_csv("sp500_stocks.csv")  # columns: Ticker, Sector
sector_map = dict(zip(sp500["Ticker"], sp500["Sector"]))
```

### Summary: Is the missing data a real problem?

| Parameter | Available? | Solution |
|-----------|-----------|----------|
| Prices & Returns | ✅ Always | `yfinance` API |
| Covariance Matrix | ✅ Always | Computed from returns |
| Volume (Liquidity) | ✅ Always | `yfinance` API |
| Transaction Cost Rate | ❌ Not in any dataset | ✅ **You set it** (e.g., 0.1% — realistic) |
| Sector Mapping | ❌ Not in price data | ✅ **Manual mapping** or `yfinance .info` |
| Sector Limits | ❌ Not in any dataset | ✅ **You set it** (investment policy) |
| Cardinality K | ❌ Not in any dataset | ✅ **You set it** (your choice) |
| Min/Max Bounds | ❌ Not in any dataset | ✅ **You set it** + justify with liquidity |

> [!TIP]
> **Bottom line: There is NO missing data problem.** The market gives you returns and covariance (the hard part). Everything else is YOUR investment policy that you define and justify. This is standard practice in every portfolio optimization paper.

---

## For the OR-Library Benchmarks (Hang Seng etc.)

The benchmark files contain:
- Number of assets
- Mean return per asset
- Standard deviation per asset
- Full correlation matrix

They do **NOT** contain sector info or transaction costs. That's fine:

1. **Run PSO without sector/transaction constraints first** → compare with Cura's results
2. **Then add your own sector assignments + costs** → show the impact of your richer model

```python
# benchmarks.py — Reading OR-Library data
def load_or_library(filepath):
    """Parse OR-Library portfolio benchmark file."""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    n = int(lines[0].strip())  # Number of assets
    mean_returns = []
    std_devs = []
    
    for i in range(1, n + 1):
        parts = lines[i].strip().split()
        mean_returns.append(float(parts[0]))
        std_devs.append(float(parts[1]))
    
    # Read correlation matrix
    correlations = np.zeros((n, n))
    idx = n + 1
    for i in range(n):
        for j in range(i + 1):
            correlations[i][j] = float(lines[idx].strip())
            correlations[j][i] = correlations[i][j]
            idx += 1
    
    # Convert to covariance matrix
    std_devs = np.array(std_devs)
    cov_matrix = correlations * np.outer(std_devs, std_devs)
    
    return np.array(mean_returns), cov_matrix
```
