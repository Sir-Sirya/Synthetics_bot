# src/features.py
import sys
from pathlib import Path

# Resolve project root path immediately to guarantee seamless config module routing
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from config import settings

class SyntheticFeatureEngineer:
    """
    Algorithmic feature extraction engine built specifically for continuous-time 
    stochastic processes and synthetic index volatility regimes.
    """
    def __init__(self, baseline_window=20, macro_window=100):
        self.base_w = baseline_window
        self.macro_w = macro_window

    def calculate_algorithmic_z_score(self, log_returns: pd.Series) -> pd.Series:
        """
        Computes a rolling Z-Score matrix to measure statistical exhaustion 
        relative to the 68-95-99.7 Empirical Rule layout.
        Formula: Z = (x - mu) / sigma

        FIX: previously computed on raw close price. Synthetic indices carry
        persistent structural drift, so a price-level z-score rarely reverts to
        zero and stops meaning "exhaustion" -- it just tracks trend strength.
        Computing it on log_returns instead measures genuine short-term
        statistical extremity in the move itself, independent of the drift.
        """
        rolling_mean = log_returns.rolling(window=self.base_w).mean()
        rolling_std = log_returns.rolling(window=self.base_w).std()
        
        z_score = (log_returns - rolling_mean) / rolling_std
        return z_score.fillna(0.0)

    def calculate_volatility_clustering_ratio(self, log_returns: pd.Series) -> pd.Series:
        """
        Measures structural volatility clustering by mapping the ratio of 
        short-term variance bands against long-term historic drift distributions.
        This isolates tight consolidation squeezes from explosive trend expansions.

        FIX: previously computed on raw close price, which conflates trend/drift
        magnitude with actual volatility. Using log_returns isolates the
        dispersion of price changes, which is what "volatility clustering"
        (the GARCH-style effect this feature stands in for) actually means.
        """
        short_term_std = log_returns.rolling(window=self.base_w).std()
        long_term_std = log_returns.rolling(window=self.macro_w).std()
        
        vol_ratio = short_term_std / long_term_std
        return vol_ratio.fillna(1.0)

    def calculate_smoothed_z_score(self, log_returns: pd.Series, smooth_window: int = 4) -> pd.Series:
        """
        Smoothed variant of the exhaustion z-score, aimed at fixing the
        one-bar flicker problem: a raw single-bar log_return z-score whipsaws
        between roughly +/-2 almost every bar, which gives the HMM an emission
        signal too noisy to let learned transition persistence show up in the
        decoded state path (median dwell time collapses toward 1 bar).

        Instead of z-scoring a single bar's return, this z-scores a rolling
        SUM of the last `smooth_window` bars' returns -- i.e. "how extreme has
        the last few bars' cumulative move been", not "how extreme was this
        one instant". This keeps the same exhaustion concept but removes the
        single-observation noise that was dominating the Gaussian emissions.

        smooth_window=4 is a starting point, not gospel -- if states are still
        flickering after this change, try 6-8; if they're now too sluggish to
        react to real regime shifts, try 2-3.
        """
        cumulative_return = log_returns.rolling(window=smooth_window).sum()
        rolling_mean = cumulative_return.rolling(window=self.base_w).mean()
        rolling_std = cumulative_return.rolling(window=self.base_w).std()

        z_score_smoothed = (cumulative_return - rolling_mean) / rolling_std
        return z_score_smoothed.fillna(0.0)

    def calculate_garch_volatility(self, log_returns: pd.Series, refit_every: int = 250) -> pd.Series:
        """
        Real GARCH(1,1) conditional volatility, replacing the vol_ratio proxy.

        Why this over vol_ratio: vol_ratio is a ratio of two independently
        recomputed rolling standard deviations, with no persistence mechanism
        of its own -- it's noisier than it looks, which is the likely reason
        state run-lengths collapsed toward 1 bar even after smoothing z_score.
        GARCH(1,1) is recursive by construction:

            sigma_t^2 = omega + alpha * epsilon_(t-1)^2 + beta * sigma_(t-1)^2

        Today's variance is explicitly built from yesterday's variance plus
        yesterday's shock, which is exactly the kind of persistence a 3-state
        HMM regime feature needs. It's slower to compute than vol_ratio, so
        this refits every `refit_every` bars (rolling re-estimation) rather
        than every single bar -- fine for offline training; the live version
        will need a different, incremental approach (see Stage 3 notes).

        Requires: pip install arch
        """
        from arch import arch_model

        returns_pct = log_returns.fillna(0.0) * 100  # arch expects returns in % for numerical stability
        conditional_vol = pd.Series(index=log_returns.index, dtype=float)

        start = 100  # need at least this many bars before the first fit
        n_windows = 0
        n_failed = 0
        for i in range(start, len(returns_pct), refit_every):
            n_windows += 1
            window_data = returns_pct.iloc[:i]
            try:
                model = arch_model(window_data, vol='GARCH', p=1, q=1, rescale=True)
                fit_result = model.fit(disp='off')
                block_end = min(i + refit_every, len(returns_pct))
                fitted_vol = fit_result.conditional_volatility
                conditional_vol.iloc[i:block_end] = fitted_vol.iloc[-1]
                conditional_vol.iloc[max(0, i - len(fitted_vol)):i] = fitted_vol.values
            except Exception as e:
                n_failed += 1
                continue

        if n_failed > 0:
            print(f"[GARCH WARNING] {n_failed}/{n_windows} refit windows FAILED and were filled by "
                  f"forward/backward-fill from neighbors. This can create long artificial flat stretches "
                  f"in the feature -- if n_failed is a large fraction of n_windows, don't trust downstream "
                  f"results until this is fixed (likely a scale/rescale or convergence issue).")

        result = (conditional_vol.bfill().ffill()) / 100  # back to log_return scale

        # Report NaN-before-fill coverage so silent gaps aren't invisible
        raw_nan_pct = conditional_vol.isna().mean() * 100
        if raw_nan_pct > 5:
            print(f"[GARCH WARNING] {raw_nan_pct:.1f}% of bars had no direct GARCH estimate before "
                  f"bfill/ffill -- those values are just copied from the nearest neighbor, not computed.")

        return result

    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average True Range -- the volatility input for position sizing.

        True Range per bar is the largest of:
          - current high - current low
          - abs(current high - previous close)
          - abs(current low - previous close)

        ATR is the rolling average of True Range. High ATR = wide bars =
        volatile market. Low ATR = tight bars = calm market. This is
        independent of the HMM/z-score features above -- pure volatility
        magnitude, used only for sizing, not regime classification.
        """
        prev_close = df['close'].shift(1)
        tr = pd.concat([
            df['high'] - df['low'],
            (df['high'] - prev_close).abs(),
            (df['low'] - prev_close).abs()
        ], axis=1).max(axis=1)
        
        atr = tr.rolling(window=period).mean()
        return atr.bfill()

    def calculate_synthetic_vwap(self, df: pd.DataFrame) -> pd.Series:
        """
        Computes a rolling anchor price weighted strictly by price update frequency 
        (tick_volume) to act as an execution filter for cross-session micro-deviations.
        """
        typical_price = (df['high'] + df['low'] + df['close']) / 3.0
        weighted_price = typical_price * df['tick_volume']
        
        rolling_weighted_sum = weighted_price.rolling(window=self.base_w).sum()
        rolling_volume_sum = df['tick_volume'].rolling(window=self.base_w).sum()
        
        synthetic_vwap = rolling_weighted_sum / rolling_volume_sum
        return synthetic_vwap.fillna(df['close'])

    def build_feature_matrix(self, df: pd.DataFrame, compute_garch: bool = False) -> pd.DataFrame:
        """
        Ingests raw historical records and outputs a high-cohesion feature 
        matrix optimized for unsupervised Hidden Markov Models.
        """
        processed_df = df.copy()
        
        # Calculate log returns natively for background metric tracking
        processed_df['log_returns'] = np.log(processed_df['close'] / processed_df['close'].shift(1))
        processed_df['log_returns'] = processed_df['log_returns'].fillna(0.0)
        
        # Feature 1: Statistical Exhaustion Vector (Rolling Z-Score, on returns not price)
        processed_df['z_score'] = self.calculate_algorithmic_z_score(processed_df['log_returns'])

        # Feature 1b: Smoothed variant -- z-scores a rolling multi-bar cumulative
        # return instead of a single bar. Kept as a SEPARATE column from
        # z_score (not a replacement) so both can be trained/compared directly.
        processed_df['z_score_smoothed'] = self.calculate_smoothed_z_score(processed_df['log_returns'], smooth_window=4)
        
        # Feature 2: Volatility Squeeze vs Expansion Density Ratio (on returns not price)
        processed_df['vol_ratio'] = self.calculate_volatility_clustering_ratio(processed_df['log_returns'])

        # Feature 2b: Real GARCH(1,1) conditional volatility -- kept as a
        # SEPARATE column from vol_ratio (not a replacement) so both can be
        # compared directly for which one actually gives the HMM stickier,
        # more separable regimes. This is slower to compute (refits
        # periodically), so it's off by default -- pass compute_garch=True
        # to build_feature_matrix() when you want to test it.
        
        # Target Anchor: Execution Reference Line
        processed_df['synthetic_vwap'] = self.calculate_synthetic_vwap(processed_df)

        # Position sizing input: Average True Range (independent of HMM features)
        processed_df['atr'] = self.calculate_atr(processed_df, period=14)

        if compute_garch:
            print("[FEATURES] Fitting GARCH(1,1) -- this takes longer than the other features, be patient...")
            processed_df['garch_vol'] = self.calculate_garch_volatility(processed_df['log_returns'])
        
        # Drop initial lookback rows containing NaN dependencies cleanly
        return processed_df.dropna()

def calculate_position_size(
    account_balance: float,
    risk_percent: float,
    atr_value: float,
    atr_multiplier: float = 2.5,
    point_value: float = 1.0,
    volume_step: float = 0.01,
    min_volume: float = 0.01,
    max_volume: float = 100.0
) -> float:
    """
    Volatility-adjusted position sizing: risk a FIXED percent of account equity
    on every trade, and let the ATR determine how many lots that translates to.

    Core logic (this is the standard inverse relationship, and it's the one
    that keeps your risk-per-trade constant regardless of market conditions):

        stop_loss_distance = ATR * atr_multiplier
        dollar_risk        = account_balance * (risk_percent / 100)
        position_size       = dollar_risk / (stop_loss_distance * point_value)

    Why inverse, not direct:
    - High ATR (volatile market, big swings)  -> stop_loss_distance is wide
      -> position_size shrinks. You take fewer lots so a single stop-out still
         only costs you risk_percent of equity, even though price is moving a lot.
    - Low ATR (calm market, tight range) -> stop_loss_distance is narrow
      -> position_size grows. You can afford more lots because each point of
         adverse movement costs less in absolute terms.

    This is deliberately the opposite of "bet bigger when things are moving" --
    that's how you blow up an account. Constant fractional risk is what lets
    your win rate and payoff ratio (from backtesting) translate into a stable
    equity curve instead of a noisy one dominated by whichever trades happened
    to land during a volatility spike.

    Params:
        account_balance : current account equity in account currency
        risk_percent    : how much of equity to risk per trade, e.g. 1.0 for 1%
        atr_value       : current ATR reading (same price units as the symbol)
        atr_multiplier  : how many ATRs away your stop loss sits (2.0-3.0 is
                           typical -- matches the Stage 4 EA spec of GARCH*2.5)
        point_value     : monetary value of a 1.0 price-unit move per 1.0 lot.
                           For most synthetic indices this needs to come from
                           mt5.symbol_info(symbol).trade_tick_value /
                           trade_tick_size -- do NOT assume 1.0 in production,
                           pull it live from the broker (see live_classifier
                           wiring below).
        volume_step     : broker's minimum lot increment (mt5.symbol_info().volume_step)
        min_volume      : broker's minimum tradeable lot (mt5.symbol_info().volume_min)
        max_volume      : broker's maximum tradeable lot (mt5.symbol_info().volume_max)

    Returns:
        Position size in lots, rounded down to the nearest valid volume_step,
        and clamped to [min_volume, max_volume].
    """
    if atr_value <= 0 or account_balance <= 0:
        return min_volume

    stop_loss_distance = atr_value * atr_multiplier
    dollar_risk = account_balance * (risk_percent / 100.0)

    raw_size = dollar_risk / (stop_loss_distance * point_value)

    # Snap down to the broker's allowed volume step -- brokers reject orders
    # that aren't a clean multiple of volume_step
    steps = int(raw_size / volume_step)
    sized = steps * volume_step

    # Clamp to broker limits
    sized = max(min_volume, min(sized, max_volume))
    return round(sized, 2)


if __name__ == "__main__":
    # Standard standalone file processing loop
    symbol_clean = settings.SYMBOL.replace(' ', '_').replace('(', '').replace(')', '')
    raw_path = settings.BASE_DIR / "data" / "raw" / f"{symbol_clean}_{settings.MACRO_TIMEFRAME}_raw.csv"
    
    if not raw_path.exists():
        print(f"[ERROR] Missing raw data file at: {raw_path}. Execute data_fetch.py first.")
        sys.exit(1)
        
    print(f"[FEATURES] Reading raw matrix logs from: {raw_path}")
    raw_data = pd.read_csv(raw_path)
    
    # Initialize engineer and compile metrics
    engineer = SyntheticFeatureEngineer(baseline_window=20, macro_window=100)
    feature_matrix = engineer.build_feature_matrix(raw_data, compute_garch=True)
    
    # Secure storage paths
    processed_dir = settings.BASE_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = processed_dir / f"{symbol_clean}_{settings.MACRO_TIMEFRAME}_features.csv"
    feature_matrix.to_csv(output_path, index=False)
    
    print(f"[SUCCESS] High-cohesion feature matrix built successfully.")
    print(f"[SUCCESS] Exported {len(feature_matrix)} structured rows to: {output_path}")