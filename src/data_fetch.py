# src/data_fetch.py
import sys
from pathlib import Path

# Resolve project root path immediately to prevent 'config' module import errors
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import MetaTrader5 as mt5
from config import settings

def fetch_and_save_historical_data(bars_to_pull=15000):
    """
    Connects to the active MetaTrader 5 terminal, extracts historical OHLCV 
    candle data for the target index, and saves it cleanly to the raw data directory.
    """
    print("[DATA FETCH] Initializing connection to MetaTrader 5...")
    if not mt5.initialize():
        print(f"[CRITICAL] MT5 Initialization failed: {mt5.last_error()}")
        return False

    symbol = settings.SYMBOL
    
    # Map configuration strings to explicit MT5 internal timeframe tokens
    tf_mapping = {
        "H1": mt5.TIMEFRAME_H1,
        "M15": mt5.TIMEFRAME_M15,
        "M5": mt5.TIMEFRAME_M5,
        "M1": mt5.TIMEFRAME_M1
    }
    
    macro_tf = tf_mapping.get(settings.MACRO_TIMEFRAME, mt5.TIMEFRAME_H1)

    # Validate that the symbol is accessible in the Market Watch window
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        print(f"[ERROR] Target symbol '{symbol}' not found. Ensuring visible in Market Watch...")
        mt5.symbol_select(symbol, True)  # was mt5.select_symbol() -- not a real MT5 API method
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"[CRITICAL] Cannot access symbol '{symbol}'. Verify spelling in config or broker terminal.")
            mt5.shutdown()
            return False

    print(f"[DATA FETCH] Active target identified: {symbol}")
    print(f"[DATA FETCH] Requesting {bars_to_pull} real closed bars for macro timeframe: {settings.MACRO_TIMEFRAME}...")
    
    # Extract historical rates (starting from position 1 to capture fully closed bars only)
    macro_rates = mt5.copy_rates_from_pos(symbol, macro_tf, 1, bars_to_pull)
    
    if macro_rates is None or len(macro_rates) == 0:
        print(f"[ERROR] Failed to retrieve historical data matrices: {mt5.last_error()}")
        mt5.shutdown()
        return False

    # Convert structural matrix array directly to a clean pandas DataFrame
    df_macro = pd.DataFrame(macro_rates)
    df_macro['time'] = pd.to_datetime(df_macro['time'], unit='s')
    
    # Establish directory routes using high-cohesion storage patterns
    raw_dir = settings.BASE_DIR / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Standardize output file name formatting by stripping spaces and parentheses
    symbol_clean = symbol.replace(' ', '_').replace('(', '').replace(')', '')
    macro_file_path = raw_dir / f"{symbol_clean}_{settings.MACRO_TIMEFRAME}_raw.csv"
    
    # Export data to storage repository
    df_macro.to_csv(macro_file_path, index=False)
    print(f"[SUCCESS] Ingested {len(df_macro)} historical rows cleanly. File stored at: {macro_file_path}")
    
    mt5.shutdown()
    return True

if __name__ == "__main__":
    # Execute extraction engine instantly with expanded 15,000 bar capacity
    fetch_and_save_historical_data(bars_to_pull=15000)