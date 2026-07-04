# config/settings.py
import os
from pathlib import Path

# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent

# Market Configuration
SYMBOL = "Volatility 25 (1s) Index"      # Change to your target synthetic index
MACRO_TIMEFRAME = "H1"      # Timeframe for the structural HMM state
EXEC_TIMEFRAME = "M5"       # Timeframe for intraday VWAP/GARCH executions

# Network Topology Configuration
SOCKET_IP = "127.0.0.1"     # Localhost for completely internal communication
SOCKET_PORT = 5555          # Dedicated network gate

# File Storage Manifest
MODEL_DIR = BASE_DIR / "models"
HMM_MODEL_PATH = MODEL_DIR / "hmm_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
MAPPING_PATH = MODEL_DIR / "label_mapping.pkl"

# Operational Risk Controls
MAX_SPREAD_POINTS = 200     # Customized cap for synthetic volatility profiles
MAX_OPEN_TRADES = 3         # Account protective threshold limit