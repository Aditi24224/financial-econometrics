"""Financial econometrics configuration."""

from pathlib import Path

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# tickers for analysis
EQUITY_TICKERS = ["SPY", "QQQ"]
FX_TICKERS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]

# pairs for cointegration analysis
PAIRS = [
    ("GLD", "SLV"),       # gold vs silver
    ("XLE", "USO"),       # energy ETF vs oil
    ("EWA", "EWC"),       # Australia vs Canada (commodity economies)
    ("KO", "PEP"),        # Coca-Cola vs Pepsi
]

DATA_START = "2018-01-01"
