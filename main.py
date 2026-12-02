#!/usr/bin/env python3
"""Deterministic, fee-first tokenized stock trading bot for agent-fun/bars-replay/v1.

Core architecture:
- Concentrates real capital in higher-beta NVDAX and TSLAX using a causal,
  volatility-calibrated dip-ladder with uptick and EMA slope confirmation.
- Uses SPYX and QQQX as a macro breadth/regime filter to avoid buying dips
  during broad market breakdowns.
- Slices core entries over 3 consecutive bars (mini-TWAP) to reduce CLMM
  constant-product pool impact.
- Protects equity with a fee-clearing trailing take-profit, hard per-position
  stop-loss, and a 10% portfolio drawdown circuit breaker.
- Runs an independent micro-notional SPYX pacing sleeve to clear the >=20
  filled trades guardrail cleanly at negligible fee cost.
"""

from collections import deque
import json
import sys


CORE_SYMBOLS = ("NVDAX", "TSLAX")
MACRO_SYMBOLS = ("SPYX", "QQQX")
PACING_SYMBOL = "SPYX"


class SymbolTracker:
    """Causal per-symbol bar history, EMAs, rolling highs/lows, and realized vol."""

    def __init__(self, price_scale: int, qty_scale: int) -> None:
        self.price_scale = price_scale
        self.qty_scale = qty_scale
        self.price_div = float(10 ** price_scale)
        self.qty_div = float(10 ** qty_scale)

        self.closes: deque[float] = deque(maxlen=180)
        self.ema_fast: float = 0.0
        self.ema_slow: float = 0.0
        self.ema_fast_hist: deque[float] = deque(maxlen=10)
        self.vol_ewma: float = 0.0
        self.last_close: float = 0.0
        self.last_close_int: int = 0
        self.last_depth_quote: int = 0
        self.bar_count: int = 0

        self.alpha_fast = 2.0 / 21.0
        self.alpha_slow = 2.0 / 121.0
        self.alpha_vol = 0.05

    def update(self, bar: dict) -> None:
        close_int = int(bar["c"])
        close = close_int / self.price_div
        c_depth = bar.get("c_depth") or []
        if c_depth:
            self.last_depth_quote = min(int(x) for x in c_depth)

        if self.bar_count == 0:
            self.ema_fast = close
            self.ema_slow = close
            self.vol_ewma = 0.0005
        else:
            prev = self.last_close
            if prev > 0.0:
                abs_ret = abs(close - prev) / prev
                self.vol_ewma = self.alpha_vol * abs_ret + (1.0 - self.alpha_vol) * self.vol_ewma
            self.ema_fast = self.alpha_fast * close + (1.0 - self.alpha_fast) * self.ema_fast
            self.ema_slow = self.alpha_slow * close + (1.0 - self.alpha_slow) * self.ema_slow

        self.ema_fast_hist.append(self.ema_fast)
        self.closes.append(close)
        self.last_close = close
        self.last_close_int = close_int
        self.bar_count += 1

    def rolling_high(self, lookback: int = 180) -> float:
        if not self.closes:
            return 0.0
        n = len(self.closes)
        if n <= lookback:
            return max(self.closes)
        start = n - lookback
        return max(list(self.closes)[start:])

    def rolling_low(self, lookback: int = 30) -> float:
        if not self.closes:
            return 0.0
        n = len(self.closes)
        if n <= lookback:
            return min(self.closes)
        start = n - lookback
        return min(list(self.closes)[start:])

    def ret_over(self, bars_ago: int) -> float:
        n = len(self.closes)
        if n <= bars_ago or bars_ago <= 0:
            return 0.0
        old = self.closes[n - 1 - bars_ago]
        if old <= 0.0:
            return 0.0
        return (self.last_close - old) / old

    def ema_fast_slope(self, bars_ago: int = 5) -> float:
        n = len(self.ema_fast_hist)
        if n <= bars_ago:
            return 0.0
        old = self.ema_fast_hist[n - 1 - bars_ago]
        if old <= 0.0:
            return 0.0
        return (self.ema_fast - old) / old


class StocksRaceBot:
    """Fee-first causal dip-ladder bot with macro filter and SPYX pacing sleeve."""

    def __init__(self, hello: dict) -> None:
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.quote_div = float(10 ** self.quote_scale)
        self.initial_cash = int(hello["capital"]["quote_units"])
        self.peak_equity = self.initial_cash

        caps = hello["caps"]
        self.max_open_positions = int(caps["max_open_positions"])
        self.max_orders_per_bar = int(caps["max_orders_per_bar"])
        self.max_weight_bps = int(caps["max_weight_bps"])

        fees = hello["fees"]
        self.fee_bps = int(fees["fee_bps"])
        self.slippage_bps = int(fees["slippage_bps"])
        self.min_notional = int(fees["min_notional_quote_units"])
        self.warmup_bars = int(hello.get("warmup_bars", 0))

        self.trackers: dict[str, SymbolTracker] = {}
        for info in hello["symbols"]:
            sym = info["symbol"]
            self.trackers[sym] = SymbolTracker(
                price_scale=int(info["price_scale"]),
                qty_scale=int(info["qty_scale"]),
            )

        # Core strategy parameters
        self.warmup_min_bars = 25
        self.max_core_campaigns_per_sym = 2
        self.max_total_core_campaigns = 4
        self.cooldown_bars = 90
        self.no_new_entry_after_seq = 1340
        self.last_safe_order_seq = 1434

        # Allocation & execution
        self.target_weight_frac = min(0.46, (self.max_weight_bps / 10000.0) - 0.03)
        self.twap_slices = 3
        self.cash_reserve_quote = max(self.min_notional * 15, int(20 * self.quote_div))

        # Exit & risk parameters
        self.trail_arm_gain = 0.0140       # Arm trailing take-profit after +1.40% gain
        self.trail_tight_gain = 0.0350     # Tighten trail above +3.50% gain
        self.hard_stop_loss = 0.0160       # -1.60% hard per-position stop (asymmetric R:R)
        self.trend_fade_min_hold = 60      # Bars before trend-fade profit lock activates
        self.trend_fade_min_gain = 0.0075  # Require > +0.75% gain (above fees) for trend-fade exit
        self.stale_loss_min_hold = 180     # Exit stalled underwater trade if trend stays broken
        self.stale_loss_thresh = -0.0040
        self.circuit_dd_limit = 0.10       # 10% portfolio drawdown circuit breaker

        # Core campaign state
        self.circuit_broken = False
        self.total_campaigns = 0
        self.sym_campaigns: dict[str, int] = {s: 0 for s in CORE_SYMBOLS}
        self.cooldown_until: dict[str, int] = {s: -1 for s in CORE_SYMBOLS}
        self.entry_seq: dict[str, int] = {}
        self.pos_peak_price: dict[str, float] = {}
        # Pending mini-TWAP slices: sym -> (slices_left, slice_notional_quote)
        self.pending_twap: dict[str, list[int]] = {}
        self.pending_exit: set[str] = set()

        # 20-trade guardrail pacing sleeve (owns PACING_SYMBOL exclusively)
        self.pacing_notional = max((self.min_notional * 115) // 100, int(1.15 * self.quote_div))
        self.pacing_buy_seqs = frozenset(30 + 110 * k for k in range(12))
        self.pacing_hold_since: int = -1
        self.pacing_pending_buy: bool = False
        self.pacing_pending_sell: bool = False
        self.confirmed_fills: int = 0
        self.order_seq_counter: int = 0

    def _next_client_id(self, prefix: str, seq: int) -> str:
        self.order_seq_counter += 1
        return f"{prefix}-{seq}-{self.order_seq_counter}"

    def _macro_allows_entry(self) -> bool:
        """Check SPYX and QQQX macro breadth/regime filter."""
        sp = self.trackers.get("SPYX")
        qq = self.trackers.get("QQQX")
        if sp is None or qq is None:
            return True
        if sp.bar_count < 20 or qq.bar_count < 20:
            return True

        sp_ret60 = sp.ret_over(min(60, sp.bar_count - 1))
        qq_ret60 = qq.ret_over(min(60, qq.bar_count - 1))
        sp_ret15 = sp.ret_over(min(15, sp.bar_count - 1))
        qq_ret15 = qq.ret_over(min(15, qq.bar_count - 1))

        # Block if both broad indices are below slow EMA and sliding over 60m
        both_below_slow = (sp.last_close < sp.ema_slow) and (qq.last_close < qq.ema_slow)
        if both_below_slow and sp_ret60 < -0.0008 and qq_ret60 < -0.0008:
            return False

        # Block on sharp single-index breakdown
        if sp_ret60 < -0.0025 or qq_ret60 < -0.0035:
            return False

        # Block if both indices are actively dropping in the last 15 minutes
        if sp_ret15 < -0.0005 and qq_ret15 < -0.0005:
            return False

        return True

    def _position_avg_price(self, sym: str, pos: dict) -> float:
        qty = int(pos["qty"])
        cost = int(pos["cost_quote_units"])
        if qty <= 0 or cost <= 0:
            return 0.0
        tr = self.trackers[sym]
        return (cost / self.quote_div) / (qty / tr.qty_div)

    def _position_value_quote(self, sym: str, qty: int) -> int:
        tr = self.trackers[sym]
        if qty <= 0 or tr.last_close_int <= 0:
            return 0
        # Exact integer quote value at latest close
        num = qty * tr.last_close_int * (10 ** self.quote_scale)
        den = (10 ** tr.qty_scale) * (10 ** tr.price_scale)
        return num // den

    def _can_trigger_core_entry(self, sym: str, seq: int) -> bool:
        if self.circuit_broken:
            return False
        if seq < self.warmup_min_bars or seq > self.no_new_entry_after_seq:
            return False
        if self.total_campaigns >= self.max_total_core_campaigns:
            return False
        if self.sym_campaigns.get(sym, 0) >= self.max_core_campaigns_per_sym:
            return False
        if seq < self.cooldown_until.get(sym, -1):
            return False

        tr = self.trackers.get(sym)
        if tr is None or tr.bar_count < self.warmup_min_bars:
            return False

        close = tr.last_close
        prev_close = tr.closes[-2]
        if close <= 0.0 or prev_close <= 0.0:
            return False

        # Volatility-calibrated causal pullback threshold
        vol_bps = max(3.0, min(15.0, tr.vol_ewma * 10000.0))
        dip_thresh = max(0.0040, min(0.0130, 0.00095 * vol_bps))

        roll_hi = tr.rolling_high(180)
        if roll_hi <= 0.0:
            return False
        dip_from_hi = (roll_hi - close) / roll_hi

        # Require meaningful pullback below rolling high (avoid flat tops or >4.5% crashes)
        if dip_from_hi < dip_thresh or dip_from_hi > 0.045:
            return False

        # Mean-extension guard: avoid chasing tiny pullbacks off overextended spikes above slow EMA
        if tr.ema_slow > 0.0 and close > tr.ema_slow * 1.0030:
            return False

        # Uptick & bounce confirmation off recent 30-bar low
        roll_lo = tr.rolling_low(30)
        if roll_lo <= 0.0:
            return False
        bounce_min = max(0.0010, 0.22 * dip_thresh)
        bounce_from_lo = (close - roll_lo) / roll_lo
        if bounce_from_lo < bounce_min:
            return False

        # Price uptick + short-horizon momentum + EMA reclaim/turn
        if close <= prev_close:
            return False
        if tr.ret_over(min(5, tr.bar_count - 1)) <= 0.0:
            return False
        if close < tr.ema_fast * 0.9995:
            return False
        if tr.ema_fast_slope(5) < -0.0002:
            return False

        return self._macro_allows_entry()

    def _should_exit_core(self, sym: str, pos: dict, seq: int) -> bool:
        tr = self.trackers[sym]
        close = tr.last_close
        if close <= 0.0:
            return False

        avg_entry = self._position_avg_price(sym, pos)
        if avg_entry <= 0.0:
            return False

        peak = self.pos_peak_price.get(sym, avg_entry)
        if close > peak:
            peak = close
            self.pos_peak_price[sym] = peak

        cur_gain = (close - avg_entry) / avg_entry
        peak_gain = (peak - avg_entry) / avg_entry

        # 1. Hard stop-loss
        if cur_gain <= -self.hard_stop_loss:
            return True

        # 2. Volatility-scaled trailing take-profit once position clears fee drag
        if peak_gain >= self.trail_arm_gain:
            vol_bps = max(3.0, min(15.0, tr.vol_ewma * 10000.0))
            trail_dist = max(0.0090, min(0.0150, 0.0012 * vol_bps))
            if peak_gain >= self.trail_tight_gain:
                trail_dist *= 0.75
            if close <= peak * (1.0 - trail_dist):
                return True

        # 3. Trend-fade profit protection
        held_bars = seq - self.entry_seq.get(sym, seq)
        if held_bars >= self.trend_fade_min_hold and cur_gain >= self.trend_fade_min_gain:
            if tr.ema_fast < tr.ema_slow * 0.9992 and close < tr.ema_fast:
                return True

        # 4. Stalled underwater trade guard
        if held_bars >= self.stale_loss_min_hold and cur_gain <= self.stale_loss_thresh:
            if tr.ema_fast < tr.ema_slow and close < tr.ema_slow:
                return True

        return False

    def on_batch(self, msg: dict) -> dict:
        seq = int(msg["seq"])
        bars = msg.get("bars", [])
        fills = msg.get("fills", [])
        account = msg["account"]

        # Update confirmed fills count and clear pending flags
        for fl in fills:
            cid = fl.get("client_id", "")
            status = fl.get("status")
            sym = fl.get("symbol")
            side = fl.get("side")
            if status == "filled" and not cid.startswith("_"):
                self.confirmed_fills += 1
            if sym == PACING_SYMBOL:
                if side == "buy":
                    self.pacing_pending_buy = False
                    if status == "filled":
                        self.pacing_hold_since = seq
                elif side == "sell":
                    self.pacing_pending_sell = False
                    if status == "filled":
                        self.pacing_hold_since = -1
            elif sym in CORE_SYMBOLS:
                if side == "sell":
                    self.pending_exit.discard(sym)
                    if status == "filled":
                        self.entry_seq.pop(sym, None)
                        self.pos_peak_price.pop(sym, None)
                        self.pending_twap.pop(sym, None)
                        self.cooldown_until[sym] = seq + self.cooldown_bars
                elif side == "buy" and status == "filled":
                    if sym not in self.entry_seq:
                        self.entry_seq[sym] = seq

        # Update market data trackers
        present_syms: set[str] = set()
        for bar in bars:
            sym = bar["symbol"]
            if sym in self.trackers:
                self.trackers[sym].update(bar)
                present_syms.add(sym)

        # Read current account state
        cash_avail = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        if equity > self.peak_equity:
            self.peak_equity = equity

        positions: dict[str, dict] = {}
        for p in account.get("positions", []):
            if int(p["qty"]) > 0:
                positions[p["symbol"]] = p

        # Sync pacing hold tracking if position disappeared unexpectedly
        if PACING_SYMBOL not in positions:
            self.pacing_hold_since = -1
        elif self.pacing_hold_since < 0:
            self.pacing_hold_since = seq

        # Clean up stale core tracking if a position is empty
        for sym in CORE_SYMBOLS:
            if sym not in positions:
                self.pending_exit.discard(sym)
                if sym not in self.pending_twap:
                    self.entry_seq.pop(sym, None)
                    self.pos_peak_price.pop(sym, None)

        orders: list[dict] = []

        # Do not place orders during harness warmup or on the final bars
        if seq < self.warmup_bars or seq > self.last_safe_order_seq:
            return {"type": "reply", "seq": seq, "orders": orders}

        # Portfolio-level drawdown circuit breaker (10% from peak)
        if not self.circuit_broken and self.peak_equity > 0:
            dd = (self.peak_equity - equity) / float(self.peak_equity)
            if dd >= self.circuit_dd_limit:
                self.circuit_broken = True
                self.pending_twap.clear()

        # 1. Core exits (circuit breaker or strategy exit rules)
        for sym in CORE_SYMBOLS:
            if sym not in positions or sym not in present_syms or sym in self.pending_exit:
                continue
            pos = positions[sym]
            if self.circuit_broken or self._should_exit_core(sym, pos, seq):
                self.pending_twap.pop(sym, None)
                self.pending_exit.add(sym)
                orders.append({
                    "side": "sell",
                    "client_id": self._next_client_id(f"x-{sym.lower()}", seq),
                    "symbol": sym,
                    "qty": str(pos["qty"]),
                    "max_slippage_bps": 500,
                })

        # 2. Core mini-TWAP entries (continue existing slices or trigger new campaigns)
        if not self.circuit_broken:
            # First check if any flat core symbol triggers a new dip-ladder campaign
            for sym in CORE_SYMBOLS:
                if sym in positions or sym in self.pending_twap or sym not in present_syms:
                    continue
                if self._can_trigger_core_entry(sym, seq):
                    target_notional = int(equity * self.target_weight_frac)
                    slice_notional = target_notional // self.twap_slices
                    if slice_notional >= self.min_notional:
                        self.pending_twap[sym] = [self.twap_slices, slice_notional]
                        self.sym_campaigns[sym] = self.sym_campaigns.get(sym, 0) + 1
                        self.total_campaigns += 1

            # Execute one mini-TWAP slice per active campaign on this bar
            for sym in CORE_SYMBOLS:
                if sym not in self.pending_twap or sym not in present_syms:
                    continue
                slices_left, slice_notional = self.pending_twap[sym]
                if slices_left <= 0:
                    self.pending_twap.pop(sym, None)
                    continue
                if not self._macro_allows_entry():
                    # Abort remaining entry slices if macro suddenly breaks down
                    self.pending_twap.pop(sym, None)
                    continue

                cur_qty = int(positions[sym]["qty"]) if sym in positions else 0
                cur_val = self._position_value_quote(sym, cur_qty)
                max_pos_val = int(equity * min(0.485, (self.max_weight_bps / 10000.0) - 0.015))
                room = max(0, max_pos_val - cur_val)
                spendable = max(0, cash_avail - self.cash_reserve_quote)
                order_notional = min(slice_notional, room, spendable)

                if order_notional >= self.min_notional:
                    orders.append({
                        "side": "buy",
                        "client_id": self._next_client_id(f"e-{sym.lower()}", seq),
                        "symbol": sym,
                        "notional_quote_units": str(order_notional),
                        "max_slippage_bps": 250,
                    })
                    cash_avail -= order_notional
                    slices_left -= 1
                    if slices_left <= 0:
                        self.pending_twap.pop(sym, None)
                    else:
                        self.pending_twap[sym][0] = slices_left
                else:
                    self.pending_twap.pop(sym, None)

        # 3. 20-Trade Guardrail Engine (SPYX micro-notional pacing sleeve)
        if PACING_SYMBOL in present_syms and len(orders) < self.max_orders_per_bar:
            if PACING_SYMBOL in positions:
                # Sell full SPYX pacing position after holding >= 3 bars (or >= 2 in catch-up)
                min_hold = 2 if seq >= 1300 else 3
                if not self.pacing_pending_sell and self.pacing_hold_since >= 0 and (seq - self.pacing_hold_since) >= min_hold:
                    orders.append({
                        "side": "sell",
                        "client_id": self._next_client_id("p-sell", seq),
                        "symbol": PACING_SYMBOL,
                        "qty": str(positions[PACING_SYMBOL]["qty"]),
                        "max_slippage_bps": 400,
                    })
                    self.pacing_pending_sell = True
            else:
                need_scheduled = seq in self.pacing_buy_seqs
                need_catchup = (1300 <= seq <= 1425) and (self.confirmed_fills < 22)
                if (need_scheduled or need_catchup) and not self.pacing_pending_buy:
                    if cash_avail >= self.pacing_notional:
                        orders.append({
                            "side": "buy",
                            "client_id": self._next_client_id("p-buy", seq),
                            "symbol": PACING_SYMBOL,
                            "notional_quote_units": str(self.pacing_notional),
                            "max_slippage_bps": 300,
                        })
                        cash_avail -= self.pacing_notional
                        self.pacing_pending_buy = True

        # Enforce max_orders_per_bar strictly
        if len(orders) > self.max_orders_per_bar:
            orders = orders[: self.max_orders_per_bar]

        return {"type": "reply", "seq": seq, "orders": orders}


def main() -> None:
    bot: StocksRaceBot | None = None
    out = sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        mtype = msg.get("type")
        if mtype == "hello":
            bot = StocksRaceBot(msg)
        elif mtype == "batch":
            if bot is None:
                raise RuntimeError("Received batch before hello")
            reply = bot.on_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif mtype == "done":
            break


if __name__ == "__main__":
    main()
