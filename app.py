{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Stock Trend Analysis and Portfolio Performance Dashboard\n",
    "**Course:** Data Analytics in Finance | **Tools:** Python, pandas, numpy, yfinance, matplotlib, seaborn\n",
    "\n",
    "**Structure**\n",
    "- Section 0: Setup and configuration (all thresholds live in ONE cell)\n",
    "- Part 1: Individual stock analysis (trend, RSI, volatility, recommendation)\n",
    "- Part 2: Portfolio performance dashboard (5 stocks vs. SPY)\n",
    "- Section 3: Written analysis answering the six questions (auto-generated from the calculated results)\n",
    "\n",
    "> All numbers are downloaded live from Yahoo Finance when you run the notebook. Nothing is hard-coded."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 0. Setup"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# Install yfinance (Colab usually has the other libraries already)\n",
    "!pip install yfinance --quiet"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# Import libraries\n",
    "import time\n",
    "import warnings\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import yfinance as yf\n",
    "import matplotlib.pyplot as plt\n",
    "import matplotlib.dates as mdates\n",
    "import seaborn as sns\n",
    "from IPython.display import display, Markdown\n",
    "\n",
    "warnings.filterwarnings(\"ignore\")\n",
    "sns.set_theme(style=\"whitegrid\", context=\"notebook\")\n",
    "plt.rcParams[\"figure.figsize\"] = (12, 5)\n",
    "pd.set_option(\"display.float_format\", lambda x: f\"{x:,.4f}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Configuration\n",
    "**IMPORTANT:** Every threshold below is a placeholder based on common textbook conventions.\n",
    "Compare each one with your professor's instructions and edit the values here. The rest of the notebook updates automatically."
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# ===================== CONFIGURATION (EDIT TO MATCH PROFESSOR'S RULES) =====================\n",
    "\n",
    "# ---- Part 1 settings ----\n",
    "STOCK_TICKER      = \"AAPL\"     # choose any publicly traded stock\n",
    "STOCK_PERIOD      = \"6mo\"      # six months of daily data\n",
    "SHORT_MA          = 20         # short moving average window (days)\n",
    "LONG_MA           = 50         # long moving average window (days)\n",
    "RSI_WINDOW        = 14         # RSI lookback (days)\n",
    "RSI_OVERBOUGHT    = 70         # RSI above this -> overbought      (VERIFY)\n",
    "RSI_OVERSOLD      = 30         # RSI below this -> oversold        (VERIFY)\n",
    "VOL_WINDOW        = 20         # volatility lookback (days)\n",
    "VOL_HIGH          = 0.40       # annualized vol above this -> High (VERIFY)\n",
    "VOL_LOW           = 0.20       # annualized vol below this -> Low  (VERIFY); in between -> Medium\n",
    "TRADING_DAYS      = 252        # trading days per year used to annualize\n",
    "\n",
    "# Trend rules (VERIFY against the professor's wording):\n",
    "#   Strong uptrend   : price > 20-day MA AND 20-day MA > 50-day MA\n",
    "#   Strong downtrend : price < 20-day MA AND 20-day MA < 50-day MA\n",
    "#   Mixed            : anything else\n",
    "\n",
    "# ---- Part 2 settings ----\n",
    "PORTFOLIO = {            # ticker: weight (must add up to exactly 100%)\n",
    "    \"AAPL\": 0.25,\n",
    "    \"MSFT\": 0.25,\n",
    "    \"JPM\":  0.20,\n",
    "    \"JNJ\":  0.15,\n",
    "    \"XOM\":  0.15,\n",
    "}\n",
    "BENCHMARK         = \"SPY\"\n",
    "PORTFOLIO_PERIOD  = \"1y\"\n",
    "RISK_FREE_RATE    = 0.04  # annual risk-free rate for Sharpe ratio (VERIFY / use professor's value)\n",
    "SHARPE_GOOD       = 1.0   # rule of thumb: Sharpe above 1 is considered good\n",
    "\n",
    "# ===========================================================================================\n",
    "assert abs(sum(PORTFOLIO.values()) - 1.0) < 1e-9, \"Portfolio weights must add up to exactly 100%!\"\n",
    "print(\"Configuration loaded. Portfolio weights sum to\", f\"{sum(PORTFOLIO.values()):.0%}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Helper function: safe data download"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "def download_prices(tickers, period, retries=3, pause=2):\n",
    "    \"\"\"\n",
    "    Download adjusted daily closing prices from Yahoo Finance.\n",
    "    - Retries on failure\n",
    "    - Drops tickers with no data\n",
    "    - Forward-fills small gaps, then drops any remaining missing rows\n",
    "    Returns a DataFrame with one column per ticker.\n",
    "    \"\"\"\n",
    "    if isinstance(tickers, str):\n",
    "        tickers = [tickers]\n",
    "    last_error = None\n",
    "    for attempt in range(1, retries + 1):\n",
    "        try:\n",
    "            raw = yf.download(tickers, period=period, auto_adjust=True,\n",
    "                              progress=False, threads=True)\n",
    "            if raw is not None and not raw.empty:\n",
    "                close = raw[\"Close\"]\n",
    "                if isinstance(close, pd.Series):\n",
    "                    close = close.to_frame(name=tickers[0])\n",
    "                # Drop tickers that returned no data at all\n",
    "                empty_cols = [c for c in close.columns if close[c].dropna().empty]\n",
    "                if empty_cols:\n",
    "                    print(f\"Warning: no data for {empty_cols}; dropping them.\")\n",
    "                    close = close.drop(columns=empty_cols)\n",
    "                if close.empty:\n",
    "                    raise ValueError(\"All requested tickers returned no data.\")\n",
    "                missing_before = int(close.isna().sum().sum())\n",
    "                close = close.sort_index().ffill().dropna()\n",
    "                print(f\"Downloaded {close.shape[0]} trading days for {list(close.columns)} \"\n",
    "                      f\"({missing_before} missing values handled).\")\n",
    "                return close\n",
    "            last_error = \"Empty response from Yahoo Finance\"\n",
    "        except Exception as e:\n",
    "            last_error = e\n",
    "        print(f\"Attempt {attempt} failed ({last_error}). Retrying...\")\n",
    "        time.sleep(pause * attempt)\n",
    "    raise RuntimeError(f\"Could not download data for {tickers}. Last error: {last_error}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Part 1: Individual Stock Analysis"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1.1 Download six months of daily data and extract closing prices"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "prices = download_prices(STOCK_TICKER, STOCK_PERIOD)\n",
    "close = prices[STOCK_TICKER].dropna()\n",
    "\n",
    "if len(close) < LONG_MA + 1:\n",
    "    raise ValueError(f\"Not enough data ({len(close)} days) to compute the {LONG_MA}-day moving average.\")\n",
    "\n",
    "display(close.tail().to_frame(\"Close\"))\n",
    "print(f\"Data range: {close.index[0].date()} to {close.index[-1].date()}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1.2 Current price and moving averages, trend classification"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "ma_short = close.rolling(SHORT_MA).mean()\n",
    "ma_long  = close.rolling(LONG_MA).mean()\n",
    "\n",
    "current_price = float(close.iloc[-1])\n",
    "current_ma20  = float(ma_short.iloc[-1])\n",
    "current_ma50  = float(ma_long.iloc[-1])\n",
    "\n",
    "def classify_trend(price, ma_s, ma_l):\n",
    "    if price > ma_s and ma_s > ma_l:\n",
    "        return \"Strong Uptrend\"\n",
    "    elif price < ma_s and ma_s < ma_l:\n",
    "        return \"Strong Downtrend\"\n",
    "    return \"Mixed Trend\"\n",
    "\n",
    "trend = classify_trend(current_price, current_ma20, current_ma50)\n",
    "print(f\"Current price : ${current_price:,.2f}\")\n",
    "print(f\"{SHORT_MA}-day MA     : ${current_ma20:,.2f}\")\n",
    "print(f\"{LONG_MA}-day MA     : ${current_ma50:,.2f}\")\n",
    "print(f\"Trend         : {trend}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1.3 14-day RSI (Relative Strength Index)"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "def compute_rsi(series, window=14):\n",
    "    \"\"\"Wilder's RSI: 100 - 100/(1 + average gain / average loss).\"\"\"\n",
    "    delta = series.diff()\n",
    "    gain = delta.clip(lower=0)\n",
    "    loss = -delta.clip(upper=0)\n",
    "    avg_gain = gain.ewm(alpha=1/window, adjust=False, min_periods=window).mean()\n",
    "    avg_loss = loss.ewm(alpha=1/window, adjust=False, min_periods=window).mean()\n",
    "    rs = avg_gain / avg_loss\n",
    "    rsi = 100 - (100 / (1 + rs))\n",
    "    return rsi\n",
    "\n",
    "rsi_series  = compute_rsi(close, RSI_WINDOW)\n",
    "current_rsi = float(rsi_series.iloc[-1])\n",
    "\n",
    "if current_rsi > RSI_OVERBOUGHT:\n",
    "    rsi_status = \"Overbought\"\n",
    "elif current_rsi < RSI_OVERSOLD:\n",
    "    rsi_status = \"Oversold\"\n",
    "else:\n",
    "    rsi_status = \"Neutral\"\n",
    "\n",
    "print(f\"{RSI_WINDOW}-day RSI: {current_rsi:.2f}  ->  {rsi_status}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1.4 20-day annualized volatility"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "daily_returns = close.pct_change().dropna()\n",
    "rolling_vol   = daily_returns.rolling(VOL_WINDOW).std() * np.sqrt(TRADING_DAYS)\n",
    "current_vol   = float(rolling_vol.iloc[-1])\n",
    "\n",
    "if current_vol > VOL_HIGH:\n",
    "    vol_status = \"High\"\n",
    "elif current_vol < VOL_LOW:\n",
    "    vol_status = \"Low\"\n",
    "else:\n",
    "    vol_status = \"Medium\"\n",
    "\n",
    "print(f\"{VOL_WINDOW}-day annualized volatility: {current_vol:.2%}  ->  {vol_status}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1.5 Combined recommendation (Buy / Hold / Sell)"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# Simple transparent scoring system (EDIT if the professor gives a different rule):\n",
    "#   Trend : +1 strong uptrend, -1 strong downtrend, 0 mixed\n",
    "#   RSI   : +1 oversold (potential rebound), -1 overbought (potential pullback), 0 neutral\n",
    "#   Vol   : -1 high volatility (extra risk), 0 otherwise\n",
    "score = 0\n",
    "score += {\"Strong Uptrend\": 1, \"Strong Downtrend\": -1, \"Mixed Trend\": 0}[trend]\n",
    "score += {\"Oversold\": 1, \"Overbought\": -1, \"Neutral\": 0}[rsi_status]\n",
    "score += -1 if vol_status == \"High\" else 0\n",
    "\n",
    "if score >= 1:\n",
    "    recommendation = \"BUY\"\n",
    "elif score <= -1:\n",
    "    recommendation = \"SELL\"\n",
    "else:\n",
    "    recommendation = \"HOLD\"\n",
    "\n",
    "summary1 = pd.DataFrame({\n",
    "    \"Metric\": [\"Ticker\", \"Current Price\", f\"{SHORT_MA}-Day MA\", f\"{LONG_MA}-Day MA\", \"Trend\",\n",
    "               f\"{RSI_WINDOW}-Day RSI\", \"RSI Status\", f\"{VOL_WINDOW}-Day Annualized Volatility\",\n",
    "               \"Volatility Level\", \"Signal Score\", \"Recommendation\"],\n",
    "    \"Value\": [STOCK_TICKER, f\"${current_price:,.2f}\", f\"${current_ma20:,.2f}\", f\"${current_ma50:,.2f}\",\n",
    "              trend, f\"{current_rsi:.2f}\", rsi_status, f\"{current_vol:.2%}\", vol_status,\n",
    "              score, recommendation]\n",
    "})\n",
    "display(summary1.style.hide(axis=\"index\").set_properties(**{\"text-align\": \"left\"}))"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1.6 Charts for Part 1"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True,\n",
    "                         gridspec_kw={\"height_ratios\": [3, 1.3, 1.3]})\n",
    "\n",
    "# Panel 1: price + moving averages\n",
    "axes[0].plot(close.index, close, label=\"Close\", color=\"#1f3b73\", linewidth=1.8)\n",
    "axes[0].plot(ma_short.index, ma_short, label=f\"{SHORT_MA}-day MA\", color=\"#e07b00\", linewidth=1.4)\n",
    "axes[0].plot(ma_long.index, ma_long, label=f\"{LONG_MA}-day MA\", color=\"#2a9d8f\", linewidth=1.4)\n",
    "axes[0].set_title(f\"{STOCK_TICKER}: Price and Moving Averages  |  {trend}\", fontsize=14, fontweight=\"bold\")\n",
    "axes[0].set_ylabel(\"Price (USD)\")\n",
    "axes[0].legend(loc=\"upper left\")\n",
    "\n",
    "# Panel 2: RSI\n",
    "axes[1].plot(rsi_series.index, rsi_series, color=\"#6a4c93\", linewidth=1.4)\n",
    "axes[1].axhline(RSI_OVERBOUGHT, color=\"red\", linestyle=\"--\", linewidth=1)\n",
    "axes[1].axhline(RSI_OVERSOLD, color=\"green\", linestyle=\"--\", linewidth=1)\n",
    "axes[1].fill_between(rsi_series.index, RSI_OVERBOUGHT, 100, color=\"red\", alpha=0.07)\n",
    "axes[1].fill_between(rsi_series.index, 0, RSI_OVERSOLD, color=\"green\", alpha=0.07)\n",
    "axes[1].set_ylim(0, 100)\n",
    "axes[1].set_ylabel(\"RSI\")\n",
    "axes[1].set_title(f\"{RSI_WINDOW}-Day RSI  (current: {current_rsi:.1f}, {rsi_status})\", fontsize=12)\n",
    "\n",
    "# Panel 3: rolling volatility\n",
    "axes[2].plot(rolling_vol.index, rolling_vol * 100, color=\"#c1121f\", linewidth=1.4)\n",
    "axes[2].axhline(VOL_HIGH * 100, color=\"gray\", linestyle=\"--\", linewidth=1, label=f\"High > {VOL_HIGH:.0%}\")\n",
    "axes[2].axhline(VOL_LOW * 100, color=\"gray\", linestyle=\":\", linewidth=1, label=f\"Low < {VOL_LOW:.0%}\")\n",
    "axes[2].set_ylabel(\"Volatility (%)\")\n",
    "axes[2].set_title(f\"{VOL_WINDOW}-Day Annualized Volatility  (current: {current_vol:.1%}, {vol_status})\", fontsize=12)\n",
    "axes[2].legend(loc=\"upper left\")\n",
    "axes[2].xaxis.set_major_formatter(mdates.DateFormatter(\"%b %Y\"))\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Part 2: Portfolio Performance Dashboard"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.1 Portfolio setup"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "tickers = list(PORTFOLIO.keys())\n",
    "weights = pd.Series(PORTFOLIO, name=\"Weight\")\n",
    "\n",
    "setup_table = weights.to_frame()\n",
    "setup_table[\"Weight\"] = setup_table[\"Weight\"].map(\"{:.0%}\".format)\n",
    "setup_table.loc[\"TOTAL\"] = f\"{weights.sum():.0%}\"\n",
    "print(f\"Benchmark: {BENCHMARK}\")\n",
    "display(setup_table)"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.2 Download one year of stock and benchmark data"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "all_prices = download_prices(tickers + [BENCHMARK], PORTFOLIO_PERIOD)\n",
    "\n",
    "# Make sure every requested ticker came back\n",
    "missing = [t for t in tickers + [BENCHMARK] if t not in all_prices.columns]\n",
    "if missing:\n",
    "    raise ValueError(f\"No data returned for: {missing}. Replace these tickers in the configuration cell.\")\n",
    "\n",
    "stock_prices = all_prices[tickers]\n",
    "bench_prices = all_prices[BENCHMARK]\n",
    "print(f\"Period: {all_prices.index[0].date()} to {all_prices.index[-1].date()}\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.3 Daily returns (each stock, portfolio, benchmark)"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "stock_returns = stock_prices.pct_change().dropna()\n",
    "bench_returns = bench_prices.pct_change().dropna()\n",
    "\n",
    "# Portfolio daily return = weighted sum of stock returns (assumes constant weights, rebalanced daily)\n",
    "w = weights.reindex(stock_returns.columns).values\n",
    "portfolio_returns = pd.Series(stock_returns.values @ w, index=stock_returns.index, name=\"Portfolio\")\n",
    "\n",
    "returns_table = stock_returns.copy()\n",
    "returns_table[\"Portfolio\"] = portfolio_returns\n",
    "returns_table[BENCHMARK] = bench_returns\n",
    "print(\"Last 5 days of daily returns:\")\n",
    "display((returns_table.tail() * 100).round(3).astype(str) + \"%\")"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.4 Performance metrics"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# Cumulative growth of $1\n",
    "cum_portfolio = (1 + portfolio_returns).cumprod()\n",
    "cum_bench     = (1 + bench_returns).cumprod()\n",
    "cum_stocks    = (1 + stock_returns).cumprod()\n",
    "\n",
    "# Total returns\n",
    "portfolio_total = float(cum_portfolio.iloc[-1] - 1)\n",
    "bench_total     = float(cum_bench.iloc[-1] - 1)\n",
    "outperformance  = portfolio_total - bench_total\n",
    "\n",
    "# Annualized volatility\n",
    "portfolio_vol = float(portfolio_returns.std() * np.sqrt(TRADING_DAYS))\n",
    "bench_vol     = float(bench_returns.std() * np.sqrt(TRADING_DAYS))\n",
    "\n",
    "# Annualized return (average daily return x 252) and Sharpe ratio\n",
    "portfolio_ann_ret = float(portfolio_returns.mean() * TRADING_DAYS)\n",
    "bench_ann_ret     = float(bench_returns.mean() * TRADING_DAYS)\n",
    "portfolio_sharpe  = (portfolio_ann_ret - RISK_FREE_RATE) / portfolio_vol\n",
    "bench_sharpe      = (bench_ann_ret - RISK_FREE_RATE) / bench_vol\n",
    "\n",
    "# Extra risk measures: max drawdown and beta\n",
    "def max_drawdown(cum):\n",
    "    return float((cum / cum.cummax() - 1).min())\n",
    "\n",
    "portfolio_mdd = max_drawdown(cum_portfolio)\n",
    "bench_mdd     = max_drawdown(cum_bench)\n",
    "beta = float(np.cov(portfolio_returns, bench_returns.reindex(portfolio_returns.index))[0, 1]\n",
    "             / bench_returns.var())\n",
    "\n",
    "metrics = pd.DataFrame({\n",
    "    \"Portfolio\": [portfolio_total, portfolio_ann_ret, portfolio_vol, portfolio_sharpe, portfolio_mdd],\n",
    "    BENCHMARK:   [bench_total,     bench_ann_ret,     bench_vol,     bench_sharpe,     bench_mdd],\n",
    "}, index=[\"Total Return\", \"Annualized Return\", \"Annualized Volatility\", \"Sharpe Ratio\", \"Max Drawdown\"])\n",
    "\n",
    "fmt = metrics.copy().astype(object)\n",
    "for row in fmt.index:\n",
    "    for col in fmt.columns:\n",
    "        v = metrics.loc[row, col]\n",
    "        fmt.loc[row, col] = f\"{v:.2f}\" if row == \"Sharpe Ratio\" else f\"{v:.2%}\"\n",
    "display(fmt)\n",
    "\n",
    "print(f\"Outperformance (Portfolio - {BENCHMARK}): {outperformance:+.2%}\")\n",
    "print(f\"Portfolio beta vs {BENCHMARK}: {beta:.2f}\")\n",
    "print(f\"Risk-free rate used: {RISK_FREE_RATE:.2%}\")\n",
    "\n",
    "# Individual stock summary\n",
    "stock_summary = pd.DataFrame({\n",
    "    \"Weight\": weights,\n",
    "    \"Total Return\": cum_stocks.iloc[-1] - 1,\n",
    "    \"Annualized Volatility\": stock_returns.std() * np.sqrt(TRADING_DAYS),\n",
    "})\n",
    "stock_summary[\"Sharpe Ratio\"] = ((stock_returns.mean() * TRADING_DAYS) - RISK_FREE_RATE) / stock_summary[\"Annualized Volatility\"]\n",
    "display(stock_summary.style.format({\"Weight\": \"{:.0%}\", \"Total Return\": \"{:.2%}\",\n",
    "                                    \"Annualized Volatility\": \"{:.2%}\", \"Sharpe Ratio\": \"{:.2f}\"}))"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.5 Dashboard charts"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "fig, axes = plt.subplots(2, 2, figsize=(15, 10))\n",
    "\n",
    "# 1) Cumulative growth vs benchmark\n",
    "axes[0, 0].plot(cum_portfolio.index, cum_portfolio * 100, label=\"Portfolio\", color=\"#1f3b73\", linewidth=2)\n",
    "axes[0, 0].plot(cum_bench.index, cum_bench * 100, label=BENCHMARK, color=\"#e07b00\", linewidth=2)\n",
    "axes[0, 0].axhline(100, color=\"gray\", linestyle=\"--\", linewidth=0.8)\n",
    "axes[0, 0].set_title(\"Growth of $100: Portfolio vs. Benchmark\", fontweight=\"bold\")\n",
    "axes[0, 0].set_ylabel(\"Value ($)\")\n",
    "axes[0, 0].legend()\n",
    "\n",
    "# 2) Drawdown\n",
    "dd_p = cum_portfolio / cum_portfolio.cummax() - 1\n",
    "dd_b = cum_bench / cum_bench.cummax() - 1\n",
    "axes[0, 1].fill_between(dd_p.index, dd_p * 100, 0, color=\"#1f3b73\", alpha=0.45, label=\"Portfolio\")\n",
    "axes[0, 1].plot(dd_b.index, dd_b * 100, color=\"#e07b00\", linewidth=1.5, label=BENCHMARK)\n",
    "axes[0, 1].set_title(\"Drawdown from Previous Peak\", fontweight=\"bold\")\n",
    "axes[0, 1].set_ylabel(\"Drawdown (%)\")\n",
    "axes[0, 1].legend()\n",
    "\n",
    "# 3) Portfolio allocation\n",
    "axes[1, 0].pie(weights, labels=weights.index, autopct=\"%1.0f%%\", startangle=90,\n",
    "               colors=sns.color_palette(\"Blues_r\", len(weights)),\n",
    "               wedgeprops={\"edgecolor\": \"white\"})\n",
    "axes[1, 0].set_title(\"Portfolio Allocation\", fontweight=\"bold\")\n",
    "\n",
    "# 4) Risk and return comparison\n",
    "x = np.arange(3)\n",
    "labels = [\"Total Return\", \"Ann. Volatility\", \"Max Drawdown (abs)\"]\n",
    "p_vals = [portfolio_total * 100, portfolio_vol * 100, abs(portfolio_mdd) * 100]\n",
    "b_vals = [bench_total * 100, bench_vol * 100, abs(bench_mdd) * 100]\n",
    "axes[1, 1].bar(x - 0.2, p_vals, 0.4, label=\"Portfolio\", color=\"#1f3b73\")\n",
    "axes[1, 1].bar(x + 0.2, b_vals, 0.4, label=BENCHMARK, color=\"#e07b00\")\n",
    "axes[1, 1].set_xticks(x)\n",
    "axes[1, 1].set_xticklabels(labels)\n",
    "axes[1, 1].set_ylabel(\"Percent (%)\")\n",
    "axes[1, 1].set_title(\"Performance and Risk Comparison\", fontweight=\"bold\")\n",
    "axes[1, 1].legend()\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))\n",
    "\n",
    "# Individual stock growth vs portfolio and benchmark\n",
    "for t in cum_stocks.columns:\n",
    "    axes[0].plot(cum_stocks.index, cum_stocks[t] * 100, linewidth=1, alpha=0.7, label=t)\n",
    "axes[0].plot(cum_portfolio.index, cum_portfolio * 100, color=\"black\", linewidth=2.5, label=\"Portfolio\")\n",
    "axes[0].plot(cum_bench.index, cum_bench * 100, color=\"red\", linewidth=2.5, linestyle=\"--\", label=BENCHMARK)\n",
    "axes[0].set_title(\"Growth of $100: Individual Stocks\", fontweight=\"bold\")\n",
    "axes[0].legend(ncol=2, fontsize=9)\n",
    "\n",
    "# Correlation heatmap\n",
    "corr = pd.concat([stock_returns, bench_returns.rename(BENCHMARK)], axis=1).corr()\n",
    "sns.heatmap(corr, annot=True, fmt=\".2f\", cmap=\"RdYlBu_r\", vmin=-1, vmax=1, ax=axes[1], square=True)\n",
    "axes[1].set_title(\"Correlation of Daily Returns\", fontweight=\"bold\")\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Section 3: Final Results and Written Analysis (auto-generated from the data)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "The cell below prints your **calculated results** and then plain-language **interpretation** for each of the six required questions.\n",
    "The sentences are built from the numbers above, so they always match your output."
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "def pct(x): return f\"{x:.2%}\"\n",
    "\n",
    "# ----- Interpretation helpers -----\n",
    "trend_text = {\n",
    "    \"Strong Uptrend\": f\"the price (${current_price:,.2f}) is above the {SHORT_MA}-day average (${current_ma20:,.2f}), which is above the {LONG_MA}-day average (${current_ma50:,.2f}). Short- and medium-term momentum are both pointing up.\",\n",
    "    \"Strong Downtrend\": f\"the price (${current_price:,.2f}) is below the {SHORT_MA}-day average (${current_ma20:,.2f}), which is below the {LONG_MA}-day average (${current_ma50:,.2f}). Sellers have been in control.\",\n",
    "    \"Mixed Trend\": f\"the price (${current_price:,.2f}), the {SHORT_MA}-day average (${current_ma20:,.2f}) and the {LONG_MA}-day average (${current_ma50:,.2f}) do not line up in one direction, so there is no clear trend.\",\n",
    "}[trend]\n",
    "\n",
    "rsi_text = {\n",
    "    \"Overbought\": f\"An RSI of {current_rsi:.1f} is above {RSI_OVERBOUGHT}, meaning the stock has risen quickly and may be due for a pullback.\",\n",
    "    \"Oversold\":   f\"An RSI of {current_rsi:.1f} is below {RSI_OVERSOLD}, meaning the stock has fallen quickly and may be due for a rebound.\",\n",
    "    \"Neutral\":    f\"An RSI of {current_rsi:.1f} sits between {RSI_OVERSOLD} and {RSI_OVERBOUGHT}, so buying or selling pressure is not extreme.\",\n",
    "}[rsi_status]\n",
    "\n",
    "vol_text = {\n",
    "    \"High\":   f\"Annualized volatility of {pct(current_vol)} is high, so price swings are large and the stock carries more risk.\",\n",
    "    \"Medium\": f\"Annualized volatility of {pct(current_vol)} is moderate, so price swings are typical, not extreme.\",\n",
    "    \"Low\":    f\"Annualized volatility of {pct(current_vol)} is low, so the price has been relatively stable.\",\n",
    "}[vol_status]\n",
    "\n",
    "perf_word = \"outperformed\" if outperformance > 0 else \"underperformed\"\n",
    "risk_word = \"more\" if portfolio_vol > bench_vol else \"less\"\n",
    "if portfolio_sharpe > bench_sharpe:\n",
    "    sharpe_cmp = f\"higher than {BENCHMARK}'s ({bench_sharpe:.2f}), so the portfolio earned more return per unit of risk\"\n",
    "else:\n",
    "    sharpe_cmp = f\"lower than {BENCHMARK}'s ({bench_sharpe:.2f}), so the portfolio earned less return per unit of risk\"\n",
    "if portfolio_sharpe >= SHARPE_GOOD:\n",
    "    sharpe_level = \"a good (efficient) level\"\n",
    "elif portfolio_sharpe > 0:\n",
    "    sharpe_level = \"positive but below the common 1.0 benchmark for 'good'\"\n",
    "else:\n",
    "    sharpe_level = \"negative, meaning the portfolio did not beat the risk-free rate\"\n",
    "\n",
    "report = f\"\"\"\n",
    "# CALCULATED RESULTS\n",
    "**Part 1 ({STOCK_TICKER}):** Price ${current_price:,.2f} | {SHORT_MA}-day MA ${current_ma20:,.2f} | {LONG_MA}-day MA ${current_ma50:,.2f} | Trend: **{trend}** | RSI {current_rsi:.1f} (**{rsi_status}**) | Volatility {pct(current_vol)} (**{vol_status}**) | Recommendation: **{recommendation}**\n",
    "\n",
    "**Part 2:** Portfolio return {pct(portfolio_total)} vs {BENCHMARK} {pct(bench_total)} ({outperformance*100:+.2f} percentage points) | Volatility {pct(portfolio_vol)} vs {pct(bench_vol)} | Sharpe {portfolio_sharpe:.2f} vs {bench_sharpe:.2f}\n",
    "\n",
    "---\n",
    "# INTERPRETATION (explanations, not calculations)\n",
    "\n",
    "**1. What does the stock analysis suggest?**\n",
    "Combining trend, RSI and volatility, the signal for {STOCK_TICKER} is **{recommendation}**. The trend is {trend.lower()}, RSI is {rsi_status.lower()}, and volatility is {vol_status.lower()}. This is a rule-based educational signal, not personal investment advice.\n",
    "\n",
    "**2. Was the stock in an uptrend, downtrend, or mixed trend?**\n",
    "**{trend}**: {trend_text}\n",
    "\n",
    "**3. What did RSI and volatility indicate?**\n",
    "{rsi_text} {vol_text}\n",
    "\n",
    "**4. Did the portfolio outperform or underperform the benchmark?**\n",
    "Over the past year the portfolio **{perf_word}** {BENCHMARK}: {pct(portfolio_total)} versus {pct(bench_total)}, a difference of {outperformance*100:+.2f} percentage points.\n",
    "\n",
    "**5. Was the portfolio more or less risky than the benchmark?**\n",
    "The portfolio was **{risk_word} risky** than {BENCHMARK} by annualized volatility ({pct(portfolio_vol)} vs. {pct(bench_vol)}). Its beta was {beta:.2f} (above 1 = moves more than the market) and its worst peak-to-trough drop was {pct(portfolio_mdd)} versus {pct(bench_mdd)} for {BENCHMARK}.\n",
    "\n",
    "**6. Based on the Sharpe ratio, was the portfolio efficient?**\n",
    "The portfolio's Sharpe ratio was **{portfolio_sharpe:.2f}**, {sharpe_cmp}. In absolute terms this is {sharpe_level}.\n",
    "\n",
    "**Overall:** The portfolio {perf_word} the market with {risk_word} risk, and its risk-adjusted performance was {\"better\" if portfolio_sharpe > bench_sharpe else \"worse\"} than {BENCHMARK}'s.\n",
    "\n",
    "*Limitations: results use one year of past data, assume constant weights (daily rebalancing), and past performance does not guarantee future results.*\n",
    "\"\"\"\n",
    "display(Markdown(report))"
   ],
   "outputs": [],
   "execution_count": null
  }
 ],
 "metadata": {
  "colab": {
   "provenance": []
  },
  "kernelspec": {
   "name": "python3",
   "display_name": "Python 3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}
