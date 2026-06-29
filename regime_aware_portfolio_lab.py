
"""
Regime-Aware Portfolio Lab — Advanced IDE-Friendly Version
Author: Adedamola Feyisetan

What this script does:
- Runs directly in Spyder, VS Code, PyCharm, or terminal.
- Attempts to pull current S&P 500 constituents from Wikipedia.
- Randomly selects a portfolio universe each run.
- Downloads live market data from Yahoo Finance.
- Calculates portfolio metrics, CAPM beta, drawdown and correlation.
- Optimises for:
    1. Maximum Sharpe portfolio
    2. Minimum variance portfolio
- Generates an efficient frontier using random portfolios.
- Runs Monte Carlo Value-at-Risk.
- Detects market regimes using KMeans clustering.
- Creates a professional text report.
- Saves CSV outputs and PNG charts automatically.

How to run:
    python regime_aware_portfolio_lab_advanced_IDE.py

Required packages:
    pip install pandas numpy scipy scikit-learn yfinance matplotlib lxml

Notes:
- If Wikipedia or Yahoo Finance fails, the script falls back safely.
- The selected stock universe changes every run unless RANDOM_SEED is fixed.
"""

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# =========================
# SETTINGS
# =========================

START_DATE = "2020-01-01"
END_DATE = None  # None means today

RISK_FREE_RATE = 0.04
TRADING_DAYS = 252

# Number of stocks randomly selected from the S&P 500.
NUMBER_OF_RANDOM_STOCKS = 18

# Number of random portfolios generated for the efficient frontier.
NUMBER_OF_RANDOM_PORTFOLIOS = 50000

# Monte Carlo VaR settings.
MONTE_CARLO_SIMULATIONS = 20000
VAR_HORIZON_DAYS = 10
VAR_CONFIDENCE = 0.95

# Set to None for different stock selection every run.
# Set to an integer, e.g. 42, if you want fully repeatable outputs.
RANDOM_SEED = None

# Market proxy used for CAPM beta.
MARKET_PROXY = "SPY"

OUTPUT_FOLDER = Path("advanced_portfolio_lab_outputs")
OUTPUT_FOLDER.mkdir(exist_ok=True)


# =========================
# UNIVERSE SELECTION
# =========================

def get_sp500_tickers():
    """
    Attempts to retrieve current S&P 500 constituents from Wikipedia.

    Returns:
        list of ticker symbols

    If the download fails, returns a fallback list of liquid large-cap stocks.
    """
    fallback_tickers = [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "GS",
        "MS", "BAC", "XOM", "CVX", "UNH", "JNJ", "PG", "KO", "PEP",
        "COST", "HD", "WMT", "V", "MA", "AVGO", "LLY", "TSLA",
        "NFLX", "ADBE", "CRM", "AMD", "INTC"
    ]

    try:
        print("Retrieving current S&P 500 constituents...")
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)

        sp500_table = tables[0]
        tickers = sp500_table["Symbol"].astype(str).tolist()

        # Yahoo Finance uses '-' instead of '.' for tickers like BRK.B.
        tickers = [ticker.replace(".", "-") for ticker in tickers]

        print(f"Retrieved {len(tickers)} S&P 500 tickers.")
        return tickers

    except Exception as error:
        print("Could not retrieve S&P 500 constituents.")
        print(f"Reason: {error}")
        print("Using fallback stock universe.")
        return fallback_tickers


def select_random_stock_universe(tickers, number_of_stocks, random_seed=None):
    """
    Randomly selects a stock universe from the available ticker list.

    A different universe is selected every run if random_seed is None.
    """
    rng = np.random.default_rng(random_seed)

    number_to_select = min(number_of_stocks, len(tickers))

    selected = rng.choice(tickers, size=number_to_select, replace=False).tolist()

    # Always include SPY for market beta and benchmarking.
    if MARKET_PROXY not in selected:
        selected = [MARKET_PROXY] + selected

    return selected


# =========================
# DATA LOADING
# =========================

def get_prices(tickers, start, end=None):
    """
    Downloads adjusted close prices from Yahoo Finance.

    If Yahoo Finance fails, creates synthetic data so the project still runs.
    """
    try:
        import yfinance as yf

        print("\nDownloading market data...")
        print("Tickers:", ", ".join(tickers))

        data = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            group_by="column"
        )["Close"]

        if isinstance(data, pd.Series):
            data = data.to_frame()

        data = data.dropna(axis=1, how="all")
        data = data.ffill().dropna()

        # Remove tickers with too many missing observations.
        minimum_observations = int(len(data) * 0.85)
        data = data.dropna(axis=1, thresh=minimum_observations).ffill().dropna()

        if MARKET_PROXY not in data.columns:
            print(f"{MARKET_PROXY} missing from downloaded data. Attempting to download it separately.")
            market_data = yf.download(
                MARKET_PROXY,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False
            )["Close"]

            data[MARKET_PROXY] = market_data

        data = data.dropna()

        if data.empty or len(data.columns) < 3:
            raise ValueError("Insufficient usable market data returned.")

        print(f"Downloaded usable data for {len(data.columns)} tickers.")
        return data

    except Exception as error:
        print("Yahoo Finance download failed.")
        print(f"Reason: {error}")
        print("Using synthetic market data instead.")

        dates = pd.date_range(start=start, periods=900, freq="B")
        rng = np.random.default_rng(42)

        prices = {}

        for i, ticker in enumerate(tickers):
            drift = 0.00025 + i * 0.00002
            volatility = 0.012 + i * 0.001
            daily_returns = rng.normal(drift, volatility, len(dates))
            prices[ticker] = 100 * np.exp(np.cumsum(daily_returns))

        return pd.DataFrame(prices, index=dates)


def calculate_returns(prices):
    """
    Converts price data into daily percentage returns.
    """
    return prices.pct_change().dropna()


# =========================
# PORTFOLIO METRICS
# =========================

def annualised_return(returns):
    """
    Converts daily return into annualised return.
    """
    return returns.mean() * TRADING_DAYS


def annualised_volatility(returns):
    """
    Converts daily volatility into annualised volatility.
    """
    return returns.std() * np.sqrt(TRADING_DAYS)


def portfolio_return(weights, mean_returns):
    """
    Calculates weighted annualised portfolio return.
    """
    return float(np.dot(weights, mean_returns))


def portfolio_volatility(weights, covariance_matrix):
    """
    Calculates annualised portfolio volatility.
    """
    return float(np.sqrt(weights.T @ covariance_matrix @ weights))


def portfolio_sharpe(weights, mean_returns, covariance_matrix, risk_free_rate):
    """
    Calculates Sharpe ratio for a portfolio.
    """
    ret = portfolio_return(weights, mean_returns)
    vol = portfolio_volatility(weights, covariance_matrix)

    if vol == 0:
        return np.nan

    return (ret - risk_free_rate) / vol


def max_drawdown(portfolio_returns):
    """
    Calculates maximum drawdown from daily portfolio returns.
    """
    wealth_index = (1 + portfolio_returns).cumprod()
    previous_peak = wealth_index.cummax()
    drawdown = wealth_index / previous_peak - 1
    return float(drawdown.min())


def capm_beta(asset_returns, market_returns):
    """
    Calculates CAPM beta of an asset against the market proxy.
    """
    aligned = pd.concat([asset_returns, market_returns], axis=1).dropna()

    asset = aligned.iloc[:, 0].values
    market = aligned.iloc[:, 1].values

    return float(np.cov(asset, market)[0, 1] / np.var(market))


# =========================
# OPTIMISATION
# =========================

def negative_sharpe(weights, mean_returns, covariance_matrix, risk_free_rate):
    """
    Objective function for maximum Sharpe optimisation.

    scipy minimises functions, so this returns negative Sharpe.
    """
    sharpe = portfolio_sharpe(weights, mean_returns, covariance_matrix, risk_free_rate)

    if np.isnan(sharpe):
        return 1e9

    return -sharpe


def optimise_max_sharpe(returns, risk_free_rate):
    """
    Finds the constrained maximum Sharpe portfolio.

    Constraints:
    - weights sum to 1
    - no short selling
    - individual stock weight capped at 20%
    """
    mean_returns = annualised_return(returns).values
    covariance_matrix = returns.cov().values * TRADING_DAYS

    n_assets = len(mean_returns)
    initial_weights = np.repeat(1 / n_assets, n_assets)

    bounds = [(0, 0.20)] * n_assets
    constraints = [{"type": "eq", "fun": lambda weights: np.sum(weights) - 1}]

    result = minimize(
        negative_sharpe,
        initial_weights,
        args=(mean_returns, covariance_matrix, risk_free_rate),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if not result.success:
        print("Maximum Sharpe optimisation failed. Using equal weights.")
        return initial_weights

    return result.x


def optimise_min_variance(returns):
    """
    Finds the minimum variance portfolio.

    Constraints:
    - weights sum to 1
    - no short selling
    - individual stock weight capped at 20%
    """
    covariance_matrix = returns.cov().values * TRADING_DAYS
    n_assets = covariance_matrix.shape[0]
    initial_weights = np.repeat(1 / n_assets, n_assets)

    bounds = [(0, 0.20)] * n_assets
    constraints = [{"type": "eq", "fun": lambda weights: np.sum(weights) - 1}]

    def objective(weights):
        return portfolio_volatility(weights, covariance_matrix)

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if not result.success:
        print("Minimum variance optimisation failed. Using equal weights.")
        return initial_weights

    return result.x


# =========================
# EFFICIENT FRONTIER
# =========================

def generate_random_portfolios(returns, number_of_portfolios, risk_free_rate, random_seed=None):
    """
    Generates random portfolios to visualise the efficient frontier.

    Each random portfolio has:
    - annualised return
    - annualised volatility
    - Sharpe ratio
    """
    rng = np.random.default_rng(random_seed)

    mean_returns = annualised_return(returns).values
    covariance_matrix = returns.cov().values * TRADING_DAYS
    n_assets = len(mean_returns)

    rows = []

    for _ in range(number_of_portfolios):
        raw_weights = rng.random(n_assets)
        weights = raw_weights / raw_weights.sum()

        ret = portfolio_return(weights, mean_returns)
        vol = portfolio_volatility(weights, covariance_matrix)
        sharpe = (ret - risk_free_rate) / vol if vol != 0 else np.nan

        rows.append({
            "Return": ret,
            "Volatility": vol,
            "Sharpe": sharpe
        })

    return pd.DataFrame(rows)


# =========================
# MONTE CARLO VAR
# =========================

def monte_carlo_var(returns, weights, horizon_days, simulations, confidence):
    """
    Estimates Value-at-Risk and Conditional Value-at-Risk using Monte Carlo simulation.

    The random seed is intentionally not fixed, so this distribution can vary each run.
    """
    mean_daily_returns = returns.mean().values
    covariance_matrix = returns.cov().values

    rng = np.random.default_rng()

    simulated_returns = rng.multivariate_normal(
        mean_daily_returns,
        covariance_matrix,
        size=(simulations, horizon_days)
    )

    portfolio_paths = (simulated_returns @ weights + 1).prod(axis=1) - 1

    cutoff = np.percentile(portfolio_paths, (1 - confidence) * 100)

    var = -cutoff
    cvar = -portfolio_paths[portfolio_paths <= cutoff].mean()

    return float(var), float(cvar), portfolio_paths


# =========================
# MARKET REGIME DETECTION
# =========================

def detect_market_regimes(returns, n_regimes=3):
    """
    Detects market regimes using KMeans clustering.

    Features:
    - average market return
    - cross-asset volatility
    - rolling volatility
    - rolling momentum
    """
    features = pd.DataFrame(index=returns.index)

    features["market_return"] = returns.mean(axis=1)
    features["cross_asset_volatility"] = returns.std(axis=1)
    features["rolling_volatility"] = features["market_return"].rolling(21).std()
    features["rolling_momentum"] = features["market_return"].rolling(21).mean()

    features = features.dropna()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    model = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
    features["regime"] = model.fit_predict(scaled_features)

    summary = features.groupby("regime")[
        ["market_return", "cross_asset_volatility", "rolling_volatility", "rolling_momentum"]
    ].mean()

    median_vol = summary["rolling_volatility"].median()

    def label_regime(row):
        if row["rolling_momentum"] > 0 and row["rolling_volatility"] < median_vol:
            return "Risk-On"
        if row["rolling_momentum"] < 0 and row["rolling_volatility"] >= median_vol:
            return "Stress"
        return "Neutral"

    summary["regime_label"] = summary.apply(label_regime, axis=1)
    features["regime_name"] = features["regime"].map(summary["regime_label"].to_dict())

    return features, summary


# =========================
# CHARTING
# =========================

def save_indexed_price_chart(prices):
    """
    Saves indexed price chart.
    """
    indexed = prices / prices.iloc[0] * 100

    plt.figure(figsize=(13, 7))

    for column in indexed.columns:
        plt.plot(indexed.index, indexed[column], label=column, linewidth=1)

    plt.title("Indexed Price Performance")
    plt.xlabel("Date")
    plt.ylabel("Indexed Price")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "01_indexed_price_performance.png", dpi=300)
    plt.show()


def save_allocation_chart(allocation, filename, title):
    """
    Saves allocation bar chart.
    """
    plt.figure(figsize=(12, 6))
    plt.bar(allocation["Ticker"], allocation["Weight"])
    plt.title(title)
    plt.xlabel("Ticker")
    plt.ylabel("Weight")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / filename, dpi=300)
    plt.show()


def save_efficient_frontier_chart(frontier, max_sharpe_metrics, min_var_metrics):
    """
    Saves efficient frontier scatter chart.
    """
    plt.figure(figsize=(12, 7))

    scatter = plt.scatter(
        frontier["Volatility"],
        frontier["Return"],
        c=frontier["Sharpe"],
        s=8,
        alpha=0.6
    )

    plt.colorbar(scatter, label="Sharpe Ratio")

    plt.scatter(
        max_sharpe_metrics["Volatility"],
        max_sharpe_metrics["Return"],
        marker="*",
        s=300,
        label="Max Sharpe Portfolio"
    )

    plt.scatter(
        min_var_metrics["Volatility"],
        min_var_metrics["Return"],
        marker="X",
        s=200,
        label="Minimum Variance Portfolio"
    )

    plt.title("Efficient Frontier Simulation")
    plt.xlabel("Annualised Volatility")
    plt.ylabel("Annualised Return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "04_efficient_frontier.png", dpi=300)
    plt.show()


def save_var_chart(simulated_returns):
    """
    Saves Monte Carlo VaR distribution.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(simulated_returns, bins=80)
    plt.title("Monte Carlo 10-Day Portfolio Return Distribution")
    plt.xlabel("Simulated Return")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "05_monte_carlo_var_distribution.png", dpi=300)
    plt.show()


def save_regime_chart(regimes):
    """
    Saves market regime chart.
    """
    plt.figure(figsize=(13, 7))

    for regime_name in regimes["regime_name"].unique():
        subset = regimes[regimes["regime_name"] == regime_name]
        plt.scatter(
            subset.index,
            subset["rolling_momentum"],
            label=regime_name,
            s=15
        )

    plt.title("Detected Market Regimes")
    plt.xlabel("Date")
    plt.ylabel("Rolling Momentum")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "06_market_regimes.png", dpi=300)
    plt.show()


def save_correlation_heatmap(returns):
    """
    Saves a correlation matrix heatmap.
    """
    corr = returns.corr()

    plt.figure(figsize=(11, 9))
    plt.imshow(corr.values, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Asset Return Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "07_correlation_matrix.png", dpi=300)
    plt.show()


# =========================
# REPORTING
# =========================

def build_portfolio_summary(name, weights, returns, risk_free_rate):
    """
    Creates summary metrics for a given portfolio.
    """
    mean_returns = annualised_return(returns).values
    covariance_matrix = returns.cov().values * TRADING_DAYS
    daily_portfolio_returns = returns @ weights

    return {
        "Portfolio": name,
        "Return": portfolio_return(weights, mean_returns),
        "Volatility": portfolio_volatility(weights, covariance_matrix),
        "Sharpe": portfolio_sharpe(weights, mean_returns, covariance_matrix, risk_free_rate),
        "Max Drawdown": max_drawdown(daily_portfolio_returns)
    }


def save_text_report(
    selected_tickers,
    portfolio_metrics,
    var,
    cvar,
    regime_summary,
    max_sharpe_allocation,
    min_var_allocation
):
    """
    Saves a professional plain-text report.
    """
    report_path = OUTPUT_FOLDER / "00_executive_summary_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("REGIME-AWARE PORTFOLIO LAB — EXECUTIVE SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        file.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.write(f"Random seed: {RANDOM_SEED}\n")
        file.write(f"Selected universe: {', '.join(selected_tickers)}\n\n")

        file.write("PORTFOLIO METRICS\n")
        file.write("-" * 70 + "\n")
        file.write(portfolio_metrics.to_string(index=False))
        file.write("\n\n")

        file.write("MONTE CARLO RISK ESTIMATE\n")
        file.write("-" * 70 + "\n")
        file.write(f"{VAR_HORIZON_DAYS}-day {int(VAR_CONFIDENCE * 100)}% VaR:  {var:.2%}\n")
        file.write(f"{VAR_HORIZON_DAYS}-day {int(VAR_CONFIDENCE * 100)}% CVaR: {cvar:.2%}\n\n")

        file.write("MAXIMUM SHARPE TOP ALLOCATIONS\n")
        file.write("-" * 70 + "\n")
        file.write(max_sharpe_allocation.head(10).to_string(index=False))
        file.write("\n\n")

        file.write("MINIMUM VARIANCE TOP ALLOCATIONS\n")
        file.write("-" * 70 + "\n")
        file.write(min_var_allocation.head(10).to_string(index=False))
        file.write("\n\n")

        file.write("REGIME SUMMARY\n")
        file.write("-" * 70 + "\n")
        file.write(regime_summary.to_string())
        file.write("\n\n")

        file.write("INTERPRETATION\n")
        file.write("-" * 70 + "\n")
        file.write(
            "This project demonstrates a quantitative market analytics workflow: "
            "universe selection, data ingestion, portfolio construction, risk estimation, "
            "CAPM beta analysis, efficient frontier simulation and regime classification. "
            "The maximum Sharpe portfolio targets return per unit of risk, while the "
            "minimum variance portfolio prioritises risk reduction. Monte Carlo VaR "
            "estimates downside loss under simulated market conditions.\n"
        )


# =========================
# MAIN SCRIPT
# =========================

def main():
    print("=" * 70)
    print("REGIME-AWARE PORTFOLIO LAB — ADVANCED VERSION")
    print("=" * 70)

    # Step 1: retrieve and randomly select stocks.
    sp500_tickers = get_sp500_tickers()
    selected_tickers = select_random_stock_universe(
        sp500_tickers,
        NUMBER_OF_RANDOM_STOCKS,
        RANDOM_SEED
    )

    print("\nSelected universe:")
    print(", ".join(selected_tickers))

    # Step 2: download data.
    prices = get_prices(selected_tickers, START_DATE, END_DATE)
    returns = calculate_returns(prices)

    # Exclude market proxy from optimisation, but keep it for beta.
    optimisation_returns = returns.drop(columns=[MARKET_PROXY], errors="ignore")

    if optimisation_returns.shape[1] < 3:
        raise ValueError("Not enough assets for optimisation after data cleaning.")

    # Step 3: optimise portfolios.
    print("\nOptimising maximum Sharpe portfolio...")
    max_sharpe_weights = optimise_max_sharpe(optimisation_returns, RISK_FREE_RATE)

    print("Optimising minimum variance portfolio...")
    min_var_weights = optimise_min_variance(optimisation_returns)

    max_sharpe_allocation = pd.DataFrame({
        "Ticker": optimisation_returns.columns,
        "Weight": max_sharpe_weights
    }).sort_values("Weight", ascending=False)

    min_var_allocation = pd.DataFrame({
        "Ticker": optimisation_returns.columns,
        "Weight": min_var_weights
    }).sort_values("Weight", ascending=False)

    # Step 4: build summaries.
    max_sharpe_summary = build_portfolio_summary(
        "Maximum Sharpe",
        max_sharpe_weights,
        optimisation_returns,
        RISK_FREE_RATE
    )

    min_var_summary = build_portfolio_summary(
        "Minimum Variance",
        min_var_weights,
        optimisation_returns,
        RISK_FREE_RATE
    )

    portfolio_metrics = pd.DataFrame([max_sharpe_summary, min_var_summary])

    print("\nPortfolio Metrics:")
    print(portfolio_metrics.to_string(index=False))

    # Step 5: beta analysis.
    print("\nRunning CAPM beta analysis...")
    beta_rows = []

    if MARKET_PROXY in returns.columns:
        for asset in optimisation_returns.columns:
            beta_rows.append({
                "Asset": asset,
                "Market Proxy": MARKET_PROXY,
                "Beta": capm_beta(returns[asset], returns[MARKET_PROXY])
            })

        beta_table = pd.DataFrame(beta_rows).sort_values("Beta", ascending=False)
    else:
        beta_table = pd.DataFrame(columns=["Asset", "Market Proxy", "Beta"])

    print("\nCAPM Beta Table:")
    print(beta_table.to_string(index=False))

    # Step 6: efficient frontier.
    print(f"\nGenerating {NUMBER_OF_RANDOM_PORTFOLIOS:,} random portfolios for efficient frontier...")
    frontier = generate_random_portfolios(
        optimisation_returns,
        NUMBER_OF_RANDOM_PORTFOLIOS,
        RISK_FREE_RATE,
        RANDOM_SEED
    )

    # Step 7: Monte Carlo VaR for max Sharpe portfolio.
    print("\nRunning Monte Carlo Value-at-Risk...")
    var, cvar, simulated_returns = monte_carlo_var(
        optimisation_returns,
        max_sharpe_weights,
        VAR_HORIZON_DAYS,
        MONTE_CARLO_SIMULATIONS,
        VAR_CONFIDENCE
    )

    print(f"{VAR_HORIZON_DAYS}-Day {int(VAR_CONFIDENCE * 100)}% VaR:  {var:.2%}")
    print(f"{VAR_HORIZON_DAYS}-Day {int(VAR_CONFIDENCE * 100)}% CVaR: {cvar:.2%}")

    # Step 8: market regime detection.
    print("\nDetecting market regimes...")
    regimes, regime_summary = detect_market_regimes(optimisation_returns)

    print("\nRegime Summary:")
    print(regime_summary.to_string())

    # Step 9: save CSV outputs.
    print("\nSaving CSV outputs...")
    prices.to_csv(OUTPUT_FOLDER / "prices.csv")
    returns.to_csv(OUTPUT_FOLDER / "returns.csv")
    optimisation_returns.to_csv(OUTPUT_FOLDER / "optimisation_returns.csv")
    max_sharpe_allocation.to_csv(OUTPUT_FOLDER / "max_sharpe_allocation.csv", index=False)
    min_var_allocation.to_csv(OUTPUT_FOLDER / "minimum_variance_allocation.csv", index=False)
    portfolio_metrics.to_csv(OUTPUT_FOLDER / "portfolio_metrics.csv", index=False)
    beta_table.to_csv(OUTPUT_FOLDER / "capm_beta_analysis.csv", index=False)
    frontier.to_csv(OUTPUT_FOLDER / "efficient_frontier_random_portfolios.csv", index=False)
    regime_summary.to_csv(OUTPUT_FOLDER / "regime_summary.csv")

    # Step 10: save charts.
    print("Saving charts...")
    save_indexed_price_chart(prices)

    save_allocation_chart(
        max_sharpe_allocation,
        "02_max_sharpe_allocation.png",
        "Maximum Sharpe Portfolio Allocation"
    )

    save_allocation_chart(
        min_var_allocation,
        "03_minimum_variance_allocation.png",
        "Minimum Variance Portfolio Allocation"
    )

    save_efficient_frontier_chart(
        frontier,
        max_sharpe_summary,
        min_var_summary
    )

    save_var_chart(simulated_returns)
    save_regime_chart(regimes)
    save_correlation_heatmap(optimisation_returns)

    # Step 11: save report.
    save_text_report(
        selected_tickers,
        portfolio_metrics,
        var,
        cvar,
        regime_summary,
        max_sharpe_allocation,
        min_var_allocation
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print(f"Outputs saved in: {OUTPUT_FOLDER.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
