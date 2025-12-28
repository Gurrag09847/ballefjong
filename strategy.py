from datetime import datetime, time, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ==============================
# ENHANCED STRATEGY CONFIG
# ==============================
class StrategyConfig:
    # Session & Timing
    SESSION_START = time(7, 0)  # UTC
    OR_DURATION_MIN = 30
    TRADE_WINDOW_HOURS = 6
    MAX_TRADE_DURATION_HOURS = 4  # Force exit after this

    # Risk Management
    RISK_PER_TRADE = 0.01
    RR = 2.0
    USE_KELLY_SIZING = True
    KELLY_FRACTION = 0.25  # Use 25% of Kelly for safety

    # ATR-based stops
    ATR_PERIOD = 14
    ATR_MULT = 2.0
    ATR_TRAIL = 1.5

    # Costs
    SPREAD = 0.0
    SLIPPAGE = 0.0
    COMMISSION = 0.0

    # Trend Filters
    EMA_PERIOD = 50
    EMA_HIGHER_TF_PERIOD = 20  # For higher timeframe
    ENABLE_TREND_FILTER = True
    ENABLE_HIGHER_TF_FILTER = True

    # Opening Range Filters
    MIN_OR_RANGE_ATR = 0.5  # Skip if OR too small
    MAX_OR_RANGE_ATR = 3.0  # Skip if OR too large
    MAX_OVERNIGHT_GAP_PCT = 0.02  # Skip after large gaps (2%)

    # Volume Confirmation
    ENABLE_VOLUME_FILTER = True
    VOLUME_MA_PERIOD = 20
    VOLUME_MULT = 1.2  # Require 20% above average

    # Entry Confirmation
    REQUIRE_RETEST = True  # Wait for pullback to OR boundary
    RETEST_TOLERANCE_ATR = 0.3
    REQUIRE_STRONG_CANDLE = True
    CANDLE_BODY_RATIO = 0.6  # Body must be 60% of range

    # Risk Controls
    MAX_TRADES_PER_DAY = 1
    DAILY_LOSS_LIMIT = 0.05
    MAX_CONSECUTIVE_LOSSES = 3
    MIN_EXPECTANCY = -50  # Stop trading if expectancy drops below this

    # Capital
    START_BALANCE = 100_000

    # Debug
    DEBUG = False


# ==============================
# ENHANCED ORB BACKTESTER
# ==============================
class ORBBacktesterEnhanced:
    def __init__(self, df: pd.DataFrame, cfg=StrategyConfig()):
        self.df = df.copy()
        self.cfg = cfg

        # Ensure timestamp is UTC-aware
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"], utc=True)
        self.df.sort_values("timestamp", inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        self.df["date"] = self.df["timestamp"].dt.date

        self.trades = []
        self.equity_curve = []
        self.daily_results = []

        self._detect_timeframe()
        self.or_candles = max(1, int(self.cfg.OR_DURATION_MIN / self.candle_minutes))

        self._compute_indicators()

        # Track rolling performance
        self.recent_trades = []
        self.avg_win = 0
        self.avg_loss = 0
        self.win_rate = 0.5

    # ----------------------
    def _detect_timeframe(self):
        """Detect candle timeframe"""
        if len(self.df) < 2:
            self.candle_minutes = 1
            return
        delta = self.df.timestamp.iloc[1] - self.df.timestamp.iloc[0]
        self.candle_minutes = int(delta.total_seconds() / 60)
        if self.cfg.DEBUG:
            print(f"Detected timeframe: {self.candle_minutes} minutes")

    # ----------------------
    def _compute_indicators(self):
        """Compute all technical indicators"""
        # ATR
        h, l, c = self.df.high, self.df.low, self.df.close
        tr = pd.concat(
            [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
        ).max(axis=1)
        self.df["ATR"] = tr.rolling(self.cfg.ATR_PERIOD).mean()

        # Current timeframe EMA
        self.df["EMA"] = (
            self.df["close"].ewm(span=self.cfg.EMA_PERIOD, adjust=False).mean()
        )

        # Volume MA
        if "volume" in self.df.columns:
            self.df["volume_ma"] = (
                self.df["volume"].rolling(self.cfg.VOLUME_MA_PERIOD).mean()
            )
        else:
            self.df["volume"] = 1
            self.df["volume_ma"] = 1

        # Higher timeframe trend (resample to 1H or 4x current TF)
        if self.cfg.ENABLE_HIGHER_TF_FILTER:
            self._compute_higher_tf_trend()

        # Forward fill any NaN values
        self.df.fillna(method="ffill", inplace=True)
        self.df.fillna(method="bfill", inplace=True)

    # ----------------------
    def _compute_higher_tf_trend(self):
        """Add higher timeframe trend filter"""
        # Determine higher TF (4x current or 1H)
        higher_tf_minutes = max(60, self.candle_minutes * 4)

        df_temp = self.df.set_index("timestamp")
        h_tf = (
            df_temp.resample(f"{higher_tf_minutes}min")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna()
        )

        # Calculate higher TF EMA
        h_tf["EMA_HTF"] = (
            h_tf["close"].ewm(span=self.cfg.EMA_HIGHER_TF_PERIOD, adjust=False).mean()
        )

        # Merge back to original timeframe
        self.df = self.df.merge(
            h_tf[["EMA_HTF"]], left_on="timestamp", right_index=True, how="left"
        )

        if self.cfg.DEBUG:
            print(f"Higher TF: {higher_tf_minutes} minutes")

    # ----------------------
    def _find_swing_low(self, idx: int, lookback: int = 10) -> float:
        """Find recent swing low for better stop placement"""
        start = max(0, idx - lookback)
        return self.df.iloc[start : idx + 1]["low"].min()

    def _find_swing_high(self, idx: int, lookback: int = 10) -> float:
        """Find recent swing high for better stop placement"""
        start = max(0, idx - lookback)
        return self.df.iloc[start : idx + 1]["high"].max()

    # ----------------------
    def _is_strong_bullish_candle(self, candle) -> bool:
        """Check if candle is strongly bullish"""
        if candle.high == candle.low:
            return False

        body = candle.close - candle.open
        range_size = candle.high - candle.low

        return (
            candle.close > candle.open
            and body / range_size > self.cfg.CANDLE_BODY_RATIO
        )

    def _is_strong_bearish_candle(self, candle) -> bool:
        """Check if candle is strongly bearish"""
        if candle.high == candle.low:
            return False

        body = candle.open - candle.close
        range_size = candle.high - candle.low

        return (
            candle.close < candle.open
            and body / range_size > self.cfg.CANDLE_BODY_RATIO
        )

    # ----------------------
    def _has_volume_confirmation(self, candle) -> bool:
        """Check for volume spike confirmation"""
        if not self.cfg.ENABLE_VOLUME_FILTER:
            return True

        return candle.volume > candle.volume_ma * self.cfg.VOLUME_MULT

    # ----------------------
    def _should_trade_today(self, or_data, prev_close: float) -> Tuple[bool, str]:
        """Filter out low-probability trading days"""
        or_high = or_data.high.max()
        or_low = or_data.low.min()
        or_range = or_high - or_low

        atr = or_data.ATR.iloc[-1]

        if np.isnan(atr) or atr == 0:
            return False, "No ATR data"

        # Check OR range vs ATR
        if or_range < atr * self.cfg.MIN_OR_RANGE_ATR:
            return (
                False,
                f"OR too small: {or_range:.2f} < {atr * self.cfg.MIN_OR_RANGE_ATR:.2f}",
            )

        if or_range > atr * self.cfg.MAX_OR_RANGE_ATR:
            return (
                False,
                f"OR too large: {or_range:.2f} > {atr * self.cfg.MAX_OR_RANGE_ATR:.2f}",
            )

        # Check overnight gap
        or_open = or_data.open.iloc[0]
        if prev_close > 0:
            gap = abs(or_open - prev_close) / prev_close
            if gap > self.cfg.MAX_OVERNIGHT_GAP_PCT:
                return False, f"Large gap: {gap * 100:.2f}%"

        return True, "OK"

    # ----------------------
    def _calculate_position_size(self, balance: float, risk: float) -> float:
        """Calculate position size using Kelly or fixed risk"""
        if not self.cfg.USE_KELLY_SIZING or len(self.recent_trades) < 10:
            return (balance * self.cfg.RISK_PER_TRADE) / risk

        # Kelly Criterion
        if self.avg_loss == 0:
            kelly = self.cfg.RISK_PER_TRADE
        else:
            win_loss_ratio = abs(self.avg_win / self.avg_loss)
            kelly = (
                self.win_rate * win_loss_ratio - (1 - self.win_rate)
            ) / win_loss_ratio
            kelly = max(
                0.005, min(kelly * self.cfg.KELLY_FRACTION, self.cfg.RISK_PER_TRADE)
            )

        return (balance * kelly) / risk

    # ----------------------
    def _update_performance_stats(self, trade: Dict):
        """Update rolling performance metrics"""
        self.recent_trades.append(trade)
        if len(self.recent_trades) > 30:
            self.recent_trades.pop(0)

        if len(self.recent_trades) >= 5:
            wins = [t for t in self.recent_trades if t["result"] == "win"]
            losses = [t for t in self.recent_trades if t["result"] == "loss"]

            self.win_rate = len(wins) / len(self.recent_trades)
            self.avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
            self.avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0

    # ----------------------
    def _adaptive_stop_loss(
        self, entry: float, side: str, candle, or_high: float, or_low: float, idx: int
    ) -> float:
        """Calculate adaptive stop loss based on structure + OR"""
        atr = candle.ATR

        if side == "long":
            # Stop below OR low AND recent swing low
            swing_low = self._find_swing_low(idx, lookback=10)
            structure_stop = min(or_low - atr * 0.3, swing_low - atr * 0.2)
            atr_stop = entry - atr * self.cfg.ATR_MULT
            return min(structure_stop, atr_stop)
        else:
            # Stop above OR high AND recent swing high
            swing_high = self._find_swing_high(idx, lookback=10)
            structure_stop = max(or_high + atr * 0.3, swing_high + atr * 0.2)
            atr_stop = entry + atr * self.cfg.ATR_MULT
            return max(structure_stop, atr_stop)

    # ----------------------
    def _check_retest(
        self, candle, breakout: str, or_high: float, or_low: float
    ) -> bool:
        """Check if price has retested the OR boundary"""
        if not self.cfg.REQUIRE_RETEST:
            return True

        tolerance = candle.ATR * self.cfg.RETEST_TOLERANCE_ATR

        if breakout == "long":
            # Price should pull back near OR high
            return candle.low <= or_high + tolerance and candle.close > or_high
        elif breakout == "short":
            # Price should pull back near OR low
            return candle.high >= or_low - tolerance and candle.close < or_low

        return False

    # ----------------------
    def _check_trend_alignment(self, candle, side: str) -> bool:
        """Check multi-timeframe trend alignment"""
        if not self.cfg.ENABLE_TREND_FILTER:
            return True

        # Current TF trend
        if side == "long" and candle.close < candle.EMA:
            return False
        if side == "short" and candle.close > candle.EMA:
            return False

        # Higher TF trend
        if self.cfg.ENABLE_HIGHER_TF_FILTER and "EMA_HTF" in self.df.columns:
            if side == "long" and candle.close < candle.EMA_HTF:
                return False
            if side == "short" and candle.close > candle.EMA_HTF:
                return False

        return True

    # ----------------------
    def _check_false_breakout(
        self, candle, breakout: str, or_high: float, or_low: float
    ) -> bool:
        """Detect failed breakouts"""
        if breakout == "long":
            # Price broke above but closed back inside
            return candle.high > or_high and candle.close < or_high
        elif breakout == "short":
            # Price broke below but closed back inside
            return candle.low < or_low and candle.close > or_low
        return False

    # ----------------------
    def run(self):
        """Execute backtest with all enhancements"""
        balance = self.cfg.START_BALANCE
        peak = balance
        consecutive_losses = 0
        prev_day_close = 0

        for date in self.df.date.unique():
            day_data = self.df[self.df.date == date].reset_index(drop=True)
            trades_today = 0
            day_start_balance = balance

            # Opening Range
            or_data = day_data.iloc[: self.or_candles]
            if len(or_data) < self.or_candles:
                continue

            # Filter: Should we trade today?
            should_trade, reason = self._should_trade_today(or_data, prev_day_close)
            if not should_trade:
                if self.cfg.DEBUG:
                    print(f"{date} - Skipped: {reason}")
                prev_day_close = day_data.close.iloc[-1]
                continue

            or_high = or_data.high.max()
            or_low = or_data.low.min()

            # Trading window
            trading = day_data[
                day_data.timestamp >= or_data.timestamp.iloc[-1]
            ].reset_index(drop=True)

            breakout = None
            breakout_candle_idx = None
            retest_confirmed = False
            trade_taken = False

            for i in range(len(trading)):
                # Risk controls
                if trades_today >= self.cfg.MAX_TRADES_PER_DAY:
                    break
                if balance < day_start_balance * (1 - self.cfg.DAILY_LOSS_LIMIT):
                    if self.cfg.DEBUG:
                        print(f"{date} - Daily loss limit hit")
                    break
                if consecutive_losses >= self.cfg.MAX_CONSECUTIVE_LOSSES:
                    if self.cfg.DEBUG:
                        print(f"{date} - Max consecutive losses")
                    break
                if trade_taken:
                    break

                c = trading.iloc[i]
                if np.isnan(c.ATR) or c.ATR == 0:
                    continue

                # Detect initial breakout
                if breakout is None:
                    if c.close > or_high:
                        breakout = "long"
                        breakout_candle_idx = i
                        if self.cfg.DEBUG:
                            print(f"{date} {c.timestamp.time()} - Breakout LONG")
                        continue
                    elif c.close < or_low:
                        breakout = "short"
                        breakout_candle_idx = i
                        if self.cfg.DEBUG:
                            print(f"{date} {c.timestamp.time()} - Breakout SHORT")
                        continue

                # Check for false breakout
                if breakout and not retest_confirmed:
                    if self._check_false_breakout(c, breakout, or_high, or_low):
                        if self.cfg.DEBUG:
                            print(f"{date} - False breakout detected")
                        breakout = None
                        continue

                # Wait for retest confirmation
                if breakout and not retest_confirmed:
                    retest_confirmed = self._check_retest(c, breakout, or_high, or_low)
                    if not retest_confirmed:
                        continue

                # Entry conditions with all filters
                side = None
                if breakout == "long":
                    if (
                        self._is_strong_bullish_candle(c)
                        and self._has_volume_confirmation(c)
                        and self._check_trend_alignment(c, "long")
                    ):
                        side = "long"

                elif breakout == "short":
                    if (
                        self._is_strong_bearish_candle(c)
                        and self._has_volume_confirmation(c)
                        and self._check_trend_alignment(c, "short")
                    ):
                        side = "short"

                if side:
                    # Calculate entry with slippage
                    entry = c.close + (
                        self.cfg.SPREAD + self.cfg.SLIPPAGE
                        if side == "long"
                        else -self.cfg.SPREAD - self.cfg.SLIPPAGE
                    )

                    # Adaptive stop loss
                    stop = self._adaptive_stop_loss(entry, side, c, or_high, or_low, i)
                    risk = abs(entry - stop)

                    # Dynamic position sizing
                    size = self._calculate_position_size(balance, risk)

                    # Target
                    target = (
                        entry + self.cfg.RR * risk
                        if side == "long"
                        else entry - self.cfg.RR * risk
                    )

                    if self.cfg.DEBUG:
                        print(f"{date} {c.timestamp.time()} - ENTRY {side.upper()}")
                        print(
                            f"  Entry: {entry:.2f}, Stop: {stop:.2f}, Target: {target:.2f}"
                        )
                        print(f"  Risk: {risk:.2f}, Size: {size:.2f}")

                    # Simulate trade
                    trade = self._sim_trade(
                        trading.iloc[i + 1 :], entry, stop, target, side, size, i
                    )

                    if trade:
                        pnl = trade["pnl"] - self.cfg.COMMISSION
                        balance += pnl
                        peak = max(peak, balance)
                        trades_today += 1

                        trade["date"] = date
                        trade["balance"] = balance
                        self.trades.append(trade)
                        self._update_performance_stats(trade)

                        trade_taken = True
                        consecutive_losses = (
                            consecutive_losses + 1 if trade["result"] == "loss" else 0
                        )

                        if self.cfg.DEBUG:
                            print(
                                f"  Result: {trade['result'].upper()} - PNL: ${pnl:.2f}"
                            )
                            print(f"  Balance: ${balance:.2f}")

            prev_day_close = day_data.close.iloc[-1]
            self.equity_curve.append(balance)
            self.daily_results.append(
                {"date": date, "balance": balance, "trades": trades_today}
            )

        return self.metrics(balance, peak)

    # ----------------------
    def _sim_trade(
        self,
        data,
        entry: float,
        stop: float,
        target: float,
        side: str,
        size: float,
        entry_idx: int,
    ) -> Optional[Dict]:
        """Simulate trade with trailing stop and time exit"""
        max_bars = int((self.cfg.MAX_TRADE_DURATION_HOURS * 60) / self.candle_minutes)

        trailing_stop = stop
        best_price = entry
        partial_profit_taken = False

        for idx, c in enumerate(data.itertuples()):
            # Time-based exit
            if idx >= max_bars:
                exit_price = c.close
                pnl = (
                    (exit_price - entry) * size
                    if side == "long"
                    else (entry - exit_price) * size
                )
                return {
                    "result": "timeout",
                    "entry": entry,
                    "exit": exit_price,
                    "pnl": pnl,
                    "side": side,
                    "bars_held": idx,
                }

            # Update best price and trailing stop
            if side == "long":
                best_price = max(best_price, c.high)
                if best_price > entry + (target - entry) * 0.5:  # 50% to target
                    trailing_stop = max(trailing_stop, entry)  # Move to breakeven
                if best_price > entry + (target - entry) * 0.75:  # 75% to target
                    trailing_stop = max(
                        trailing_stop, best_price - c.ATR * self.cfg.ATR_TRAIL
                    )
            else:
                best_price = min(best_price, c.low)
                if best_price < entry - (entry - target) * 0.5:
                    trailing_stop = min(trailing_stop, entry)
                if best_price < entry - (entry - target) * 0.75:
                    trailing_stop = min(
                        trailing_stop, best_price + c.ATR * self.cfg.ATR_TRAIL
                    )

            # Check stop loss
            if side == "long" and c.low <= trailing_stop:
                pnl = (trailing_stop - entry) * size
                return {
                    "result": "loss" if pnl < 0 else "win",
                    "entry": entry,
                    "exit": trailing_stop,
                    "pnl": pnl,
                    "side": side,
                    "bars_held": idx,
                }

            if side == "short" and c.high >= trailing_stop:
                pnl = (entry - trailing_stop) * size
                return {
                    "result": "loss" if pnl < 0 else "win",
                    "entry": entry,
                    "exit": trailing_stop,
                    "pnl": pnl,
                    "side": side,
                    "bars_held": idx,
                }

            # Check target
            if side == "long" and c.high >= target:
                pnl = (target - entry) * size
                return {
                    "result": "win",
                    "entry": entry,
                    "exit": target,
                    "pnl": pnl,
                    "side": side,
                    "bars_held": idx,
                }

            if side == "short" and c.low <= target:
                pnl = (entry - target) * size
                return {
                    "result": "win",
                    "entry": entry,
                    "exit": target,
                    "pnl": pnl,
                    "side": side,
                    "bars_held": idx,
                }

        return None

    # ----------------------
    def metrics(self, final_balance: float, peak: float) -> Dict:
        """Calculate comprehensive performance metrics"""
        if not self.trades:
            return {"error": "No trades executed"}

        df = pd.DataFrame(self.trades)
        wins = df[df.result == "win"]
        losses = df[df.result == "loss"]
        timeouts = df[df.result == "timeout"]

        total_trades = len(df)
        win_count = len(wins)
        loss_count = len(losses)

        # Basic metrics
        win_rate = win_count / total_trades if total_trades > 0 else 0
        avg_win = wins.pnl.mean() if len(wins) > 0 else 0
        avg_loss = losses.pnl.mean() if len(losses) > 0 else 0

        # Expectancy
        expectancy = (
            win_rate * avg_win + (1 - win_rate) * avg_loss if total_trades > 0 else 0
        )

        # Profit factor
        gross_profit = wins.pnl.sum() if len(wins) > 0 else 0
        gross_loss = abs(losses.pnl.sum()) if len(losses) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

        # Drawdown
        equity = pd.Series(self.equity_curve)
        if len(equity) > 0:
            dd = (equity.cummax() - equity) / equity.cummax()
            max_dd = dd.max() * 100
        else:
            max_dd = 0

        # Sharpe ratio
        if len(self.trades) > 1:
            returns = pd.Series([t["pnl"] for t in self.trades])
            sharpe = (
                (returns.mean() / returns.std()) * np.sqrt(252)
                if returns.std() > 0
                else 0
            )
        else:
            sharpe = 0

        # Return metrics
        total_return = (
            (final_balance - self.cfg.START_BALANCE) / self.cfg.START_BALANCE * 100
        )

        # Average bars held
        avg_bars = df["bars_held"].mean() if "bars_held" in df.columns else 0

        return {
            "total_trades": total_trades,
            "wins": win_count,
            "losses": loss_count,
            "timeouts": len(timeouts),
            "winrate_%": round(win_rate * 100, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "largest_win": round(wins.pnl.max(), 2) if len(wins) > 0 else 0,
            "largest_loss": round(losses.pnl.min(), 2) if len(losses) > 0 else 0,
            "expectancy": round(expectancy, 2),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown_%": round(max_dd, 2),
            "sharpe_ratio": round(sharpe, 2),
            "avg_bars_held": round(avg_bars, 1),
            "start_balance": self.cfg.START_BALANCE,
            "final_balance": round(final_balance, 2),
            "return_%": round(total_return, 2),
            "avg_trades_per_day": round(total_trades / len(self.df.date.unique()), 2),
        }

    # ----------------------
    def plot_equity_curve(self):
        """Plot equity curve and drawdown"""
        import matplotlib.pyplot as plt

        if not self.equity_curve:
            print("No equity data to plot")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Equity curve
        equity = pd.Series(self.equity_curve)
        ax1.plot(equity, label="Equity", linewidth=2)
        ax1.plot(equity.cummax(), "--", label="Peak", alpha=0.5)
        ax1.set_title("Equity Curve")
        ax1.set_ylabel("Balance ($)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Drawdown
        dd = (equity.cummax() - equity) / equity.cummax() * 100
        ax2.fill_between(range(len(dd)), dd, alpha=0.3, color="red")
        ax2.set_title("Drawdown")
        ax2.set_ylabel("Drawdown (%)")
        ax2.set_xlabel("Trading Days")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ==============================
# EXAMPLE USAGE
# ==============================
if __name__ == "__main__":
    # Create sample data (replace with your actual data)
    # Data should have columns: timestamp, open, high, low, close, volume

    # Example: Generate random OHLCV data
    # np.random.seed(42)
    # dates = pd.date_range("2024-01-01", "2024-12-31", freq="5min", tz="UTC")

    # data = []
    # price = 100
    # for dt in dates:
    #     change = np.random.randn() * 0.5
    #     price = price + change
    #     high = price + abs(np.random.randn() * 0.3)
    #     low = price - abs(np.random.randn() * 0.3)
    #     close = price + np.random.randn() * 0.2
    #     volume = np.random.randint(1000, 10000)

    #     data.append(
    #         {
    #             "timestamp": dt,
    #             "open": price,
    #             "high": high,
    #             "low": low,
    #             "close": close,
    #             "volume": volume,
    #         }
    #     )

    df = pd.DataFrame(pd.read_csv("output.csv"))

    # Run backtest with enhanced strategy
    cfg = StrategyConfig()
    cfg.DEBUG = False  # Set to True for detailed output

    backtester = ORBBacktesterEnhanced(df, cfg)
    results = backtester.run()

    print("\n" + "=" * 60)
    print("ENHANCED ORB STRATEGY RESULTS")
    print("=" * 60)
    for key, value in results.items():
        print(f"{key:.<30} {value}")
    print("=" * 60)

    # Uncomment to plot equity curve
    # backtester.plot_equity_curve()
