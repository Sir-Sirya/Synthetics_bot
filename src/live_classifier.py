# src/live_classifier.py
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import joblib

# Resolve internal project path routing cleanly
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings
from src.features import SyntheticFeatureEngineer, calculate_position_size
from src.socket_server import TradingSocketServer

def run_live_classifier_loop():
    print("=========================================================")
    print("--- Starting Production 3-State Live Regime Classifier ---")
    print("=========================================================")
    
    # 1. Load Serialized 3-State Joblib Artifacts
    try:
        hmm_model = joblib.load(settings.HMM_MODEL_PATH)
        scaler = joblib.load(settings.SCALER_PATH)
        label_mapping = joblib.load(settings.MAPPING_PATH)
        print("[INIT] Core 3-state Joblib models synchronized flawlessly.")
    except Exception as e:
        print(f"[CRITICAL] Serialized joblib artifacts missing or unreadable: {e}")
        return

    # 2. Initialize Socket Infrastructure Gateway
    server = TradingSocketServer()
    server.start()
    server.await_connection()

    # 3. Initialize MT5 Terminal API Connection
    if not mt5.initialize():
        print(f"[CRITICAL] Live loop failed to hook MetaTrader 5 API: {mt5.last_error()}")
        server.close()
        return

    # Instantiate feature engineer matching notebook parameters exactly
    engineer = SyntheticFeatureEngineer(baseline_window=20, macro_window=100)
    print(f"[LIVE LOOP] Active tracking engaged for {settings.SYMBOL}.")

    # Pull broker-specific trade specs once at startup -- position sizing MUST
    # use these, not hardcoded assumptions, or lot sizes will be wrong/rejected
    symbol_info = mt5.symbol_info(settings.SYMBOL)
    if symbol_info is None:
        print(f"[CRITICAL] Cannot read symbol_info for {settings.SYMBOL}. Aborting.")
        mt5.shutdown()
        server.close()
        return

    volume_step = symbol_info.volume_step
    volume_min = symbol_info.volume_min
    volume_max = symbol_info.volume_max
    # Monetary value of a 1.0 price-unit move per 1.0 lot, derived from the
    # broker's own tick value/size rather than assumed -- required for correct
    # position sizing across different synthetic index contract specs
    tick_value = symbol_info.trade_tick_value
    tick_size = symbol_info.trade_tick_size
    point_value = tick_value / tick_size if tick_size else 1.0

    RISK_PERCENT = getattr(settings, "RISK_PERCENT", 1.0)   # % of equity risked per trade
    ATR_MULTIPLIER = getattr(settings, "ATR_MULTIPLIER", 2.5)
    HMM_LOOKBACK = 30  # rows fed to hmm.predict() so the transition matrix actually applies

    last_processed_time = None

    try:
        while True:
            # Determine execution timeframe token mapping
            tf_token = mt5.TIMEFRAME_M5 if settings.EXEC_TIMEFRAME == "M5" else mt5.TIMEFRAME_H1
            
            # Request recent candle rows to satisfy feature window parameters.
            # Bumped from 150 -> 300: macro_window=100 needs 100 rows of pure
            # lookback before the FIRST valid feature row, plus we now also
            # feed HMM_LOOKBACK rows into predict() for transition-matrix
            # context, so the old 150-bar buffer left almost no margin.
            rates = mt5.copy_rates_from_pos(settings.SYMBOL, tf_token, 0, 300)
            if rates is None or len(rates) == 0:
                time.sleep(2)
                continue

            # Convert structure to dataframe
            df_live = pd.DataFrame(rates)
            df_live['time'] = pd.to_datetime(df_live['time'], unit='s')
            current_candle_time = df_live['time'].iloc[-1]

            # Execute operations strictly upon definitive close of a candle interval
            if last_processed_time is None or current_candle_time != last_processed_time:
                # Capture localized EAT machine time for direct execution tracking alignment
                local_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n[NEW BAR DETECTED] Server (UTC): {current_candle_time} | Local (EAT): {local_now}")
                
                # Transform data into the mathematical feature matrix
                processed_matrix = engineer.build_feature_matrix(df_live)

                # Guard: if a data gap wipes out every row after dropna(), bail
                # this cycle instead of throwing IndexError on iloc[-1]
                if processed_matrix.empty:
                    print("[WARNING] Feature matrix empty after processing (data gap?). Skipping this bar.")
                    last_processed_time = current_candle_time
                    time.sleep(1)
                    continue

                latest_row = processed_matrix.iloc[-1]
                latest_close = latest_row['close']
                latest_vwap = latest_row['synthetic_vwap']
                latest_z_score = latest_row['z_score']
                latest_atr = latest_row['atr']

                # BUG FIX: predicting on a single row collapses Viterbi decoding
                # to pure emission-probability argmax -- the transition matrix
                # (which encodes ~93-96% same-state persistence per the training
                # notebook) has zero effect. Feed a rolling window instead so
                # the learned regime "stickiness" actually influences the live
                # call, and take the last state in the decoded path.
                window = processed_matrix.tail(HMM_LOOKBACK)
                window_features = window[['z_score', 'vol_ratio']].values
                scaled_window = scaler.transform(window_features)
                predicted_path = hmm_model.predict(scaled_window)
                predicted_state_idx = int(predicted_path[-1])
                state_label = label_mapping.get(predicted_state_idx, "UNKNOWN_REGIME")

                # --- ATR-based volatility position sizing ---
                # High ATR (volatile) -> smaller size. Low ATR (calm) -> larger
                # size. Keeps dollar risk per trade constant regardless of
                # current market conditions. See features.py for full formula
                # rationale.
                lot_size = calculate_position_size(
                    account_balance=mt5.account_info().balance,
                    risk_percent=RISK_PERCENT,
                    atr_value=latest_atr,
                    atr_multiplier=ATR_MULTIPLIER,
                    point_value=point_value,
                    volume_step=volume_step,
                    min_volume=volume_min,
                    max_volume=volume_max
                )

                # Actionable Filtering Engine (Empirical Rule Implementation)
                action = "HOLD"
                
                if state_label == "CONSOLIDATION":
                    if latest_z_score >= 2.5:
                        action = "SELL"
                    elif latest_z_score <= -2.5:
                        action = "BUY"
                        
                elif state_label == "BULLISH_ACCUMULATION":
                    if latest_close <= (latest_vwap * 1.0005):
                        action = "BUY"
                        
                elif state_label == "BEARISH_DISTRIBUTION":
                    if latest_close >= (latest_vwap * 0.9995):
                        action = "SELL"

                # Build High-Cohesion Output Payload Dict
                payload = {
                    "hmm_state": state_label,
                    "action": action,
                    "z_score": float(latest_z_score),
                    "synthetic_vwap": float(latest_vwap),
                    "atr": float(latest_atr),
                    "lot_size": float(lot_size),
                    "stop_loss_distance": float(latest_atr * ATR_MULTIPLIER)
                }

                print(f"[CLASSIFIER ENGINE] Broadcast Payload -> State: {state_label} | Z: {latest_z_score:.2f} | "
                      f"Action: {action} | ATR: {latest_atr:.4f} | Lot: {lot_size}")
                
                # --- RESILIENT TRANSMISSION GATEWAY ---
                # Attempt transmission; intercept WinError 10053/10054 dropped pipelines locally
                try:
                    if not server.send_payload(payload):
                        print("[NETWORK ERROR] Connection dropped by peer. Re-awaiting EA handshake...")
                        server.await_connection()
                except OSError as net_err:
                    print(f"[HOST INTERCEPTION] Network link aborted ({net_err}). Resetting socket gate...")
                    if server.client_socket:
                        server.client_socket.close()
                    server.client_socket = None
                    server.await_connection()
                
                last_processed_time = current_candle_time

            # Sleep briefly to ease processor load
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[SHUTDOWN] Exiting live classification loop cleanly via user command.")
    except Exception as e:
        print(f"\n[UNHANDLED SYSTEM ERROR] Critical Engine Panic: {e}")
    finally:
        mt5.shutdown()
        server.close()
        print("[SHUTDOWN] MetaTrader 5 links severed and socket servers disconnected.")

if __name__ == "__main__":
    run_live_classifier_loop()