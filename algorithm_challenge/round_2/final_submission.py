import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    """Hybrid Round 1/2 trader.

    ASH_COATED_OSMIUM (ACO)
    -----------------------
    Mean-reverting around a hard fair value of 10 000.

    Signal stack (two complementary signals, both EMA-smoothed):

    1. *Alpha* — difference between 3-level VWAP mid and the displayed
       best-bid/ask mid.  A positive alpha means the weighted book sits
       above the displayed mid → bullish short-term pressure.

    2. *Order-book imbalance (OBI)* — (best_bid_vol − best_ask_vol) /
       (best_bid_vol + best_ask_vol).  A positive OBI means more resting
       buy volume at the touch → price likely to tick up.

    The composite signal drives two independent adjustments:
    • *Alpha unwind*: when we hold a large position AND the alpha signal
      opposes our position, we lean the passive quote 1–3 ticks to unwind.
    • *OBI lean*: an additional ±1-tick skew on the passive quote that
      reacts to instantaneous order-book shape.

    INTARIAN_PEPPER_ROOT (IPR)
    --------------------------
    Trend-following with tranche-based rotation.
    We still anchor fair value with a linear growth model, but now:
    - buy more aggressively on dips versus mild premiums,
    - scale passive bids based on current inventory,
    - sell into spikes only above modeled cost buckets,
    - track a smoothed high watermark to detect mean reversion.
    """

    # ── Position limits ────────────────────────────────────────────────────
    LIMITS: Dict[str, int] = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    ACO = "ASH_COATED_OSMIUM"
    IPR = "INTARIAN_PEPPER_ROOT"

    # ── ACO: core parameters (tuned) ──────────────────────────────────────
    ACO_FAIR = 10_001
    ACO_BOOK_LEVELS = 3

    # Alpha (VWAP–mid) signal
    ACO_ALPHA_EMA_ALPHA = 0.35          # EMA smoothing for alpha
    ACO_ALPHA_THRESHOLD = 1.75          # min |alpha| to activate unwind
    ACO_ALPHA_POSITION_DEADBAND = 60    # min |pos| to activate unwind
    ACO_ALPHA_TICK_SIZE = 1.0           # alpha units per unwind step
    ACO_ALPHA_MAX_UNWIND_TICKS = 2      # cap on unwind adjustment

    # OBI (order-book imbalance) signal — tunable knobs
    ACO_OBI_EMA_ALPHA = 0.40            # faster EMA (OBI is noisier than alpha)
    ACO_OBI_THRESHOLD = 0.40            # |OBI| must exceed this to trigger lean
    ACO_OBI_MAX_LEAN_TICKS = 2          # max extra ticks from OBI lean

    # ── IPR: core parameters (tuned) ──────────────────────────────────────
    IPR_GROWTH_PER_TIMESTAMP = 0.001002
    IPR_DRIFT_CORRECTION = 0.001
    IPR_DIP_EDGE = 3
    IPR_MID_EDGE = 3
    IPR_TAKE_EDGE = 8
    IPR_BASE_TARGET = 45
    IPR_MID_TARGET = 70
    IPR_HOLD_FLOOR = 20
    IPR_PASSIVE_CLIP = 40
    IPR_SPIKE_CLIP = 25
    IPR_HIGH_DECAY = 0.998
    IPR_HIGH_REFRESH = 0.002
    IPR_MR_TRIGGER = 4.5
    IPR_MR_EXIT_EDGE = 2
    IPR_MID_EXIT_EDGE = 7
    IPR_BASE_EXIT_EDGE = 9
    IPR_DIP_EXIT_EDGE = 3

    # ─────────────────────────────────────────────────────────────────────

    def run(self, state: TradingState):
        trader_state = self._load_state(state.traderData)
        orders_by_product: Dict[str, List[Order]] = {}

        for product in state.order_depths:
            if product == self.ACO:
                orders_by_product[product] = self._trade_aco(state, trader_state)
            elif product == self.IPR:
                orders_by_product[product] = self._trade_ipr(state, trader_state)
            else:
                orders_by_product[product] = []

        return orders_by_product, 0, json.dumps(trader_state)

    # ── ACO strategy ──────────────────────────────────────────────────────

    def _trade_aco(
        self, state: TradingState, trader_state: Dict[str, float]
    ) -> List[Order]:
        product = self.ACO
        order_depth = state.order_depths[product]
        position = self._position(state, product)
        buy_cap, sell_cap = self._capacities(product, position)
        orders: List[Order] = []

        best_bid, best_ask = self._best_prices(order_depth)
        if best_bid is None and best_ask is None:
            return orders

        # ── Taker fills: cross the spread when market is clearly mis-priced ──
        buy_used = self._take_sells_up_to(
            orders=orders,
            product=product,
            sell_orders=order_depth.sell_orders,
            max_price=self.ACO_FAIR - 1,
            capacity=buy_cap,
        )
        sell_used = self._hit_buys_down_to(
            orders=orders,
            product=product,
            buy_orders=order_depth.buy_orders,
            min_price=self.ACO_FAIR + 1,
            capacity=sell_cap,
        )

        # ── Compute composite signal ───────────────────────────────────────
        alpha = self._update_alpha_ema(trader_state, order_depth)
        obi = self._update_obi_ema(trader_state, order_depth)

        # ── Passive quote base ─────────────────────────────────────────────
        passive_bid = (
            self.ACO_FAIR - 1
            if best_bid is None
            else min(best_bid + 1, self.ACO_FAIR - 1)
        )
        passive_ask = (
            self.ACO_FAIR + 1
            if best_ask is None
            else max(best_ask - 1, self.ACO_FAIR + 1)
        )

        # ── Alpha-driven unwind skew ───────────────────────────────────────
        passive_bid, passive_ask = self._apply_alpha_unwind(
            position=position,
            alpha=alpha,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_price=passive_bid,
            ask_price=passive_ask,
        )

        # ── OBI lean skew ──────────────────────────────────────────────────
        passive_bid, passive_ask = self._apply_obi_lean(
            obi=obi,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_price=passive_bid,
            ask_price=passive_ask,
        )

        # Guard: never quote a crossed market
        if passive_bid >= passive_ask:
            passive_bid = self.ACO_FAIR - 1
            passive_ask = self.ACO_FAIR + 1

        remaining_buy = buy_cap - buy_used
        remaining_sell = sell_cap - sell_used

        if remaining_buy > 0:
            orders.append(Order(product, passive_bid, remaining_buy))
        if remaining_sell > 0:
            orders.append(Order(product, passive_ask, -remaining_sell))

        return orders

    def _update_alpha_ema(
        self,
        trader_state: Dict[str, float],
        order_depth: OrderDepth,
    ) -> float:
        """EMA-smooth the VWAP-vs-mid alpha signal and persist to state."""
        displayed_mid = self._mid_price(order_depth)
        vwap_mid = self._book_vwap_mid(order_depth, self.ACO_BOOK_LEVELS)
        if displayed_mid is None or vwap_mid is None:
            return float(trader_state.get("aco_alpha_ema", 0.0))

        raw = vwap_mid - displayed_mid
        prev = float(trader_state.get("aco_alpha_ema", 0.0))
        smoothed = (1.0 - self.ACO_ALPHA_EMA_ALPHA) * prev + self.ACO_ALPHA_EMA_ALPHA * raw
        trader_state["aco_alpha_ema"] = smoothed
        return smoothed

    def _update_obi_ema(
        self,
        trader_state: Dict[str, float],
        order_depth: OrderDepth,
    ) -> float:
        """EMA-smooth the order-book imbalance (OBI) and persist to state.

        OBI = (best_bid_vol − best_ask_vol) / (best_bid_vol + best_ask_vol)
        ranges in [−1, +1].  Positive ⟹ more resting buy pressure.
        """
        best_bid, best_ask = self._best_prices(order_depth)
        if best_bid is None or best_ask is None:
            return float(trader_state.get("aco_obi_ema", 0.0))

        bid_vol = float(order_depth.buy_orders.get(best_bid, 0))
        ask_vol = float(abs(order_depth.sell_orders.get(best_ask, 0)))
        total = bid_vol + ask_vol
        raw_obi = (bid_vol - ask_vol) / total if total > 0 else 0.0

        prev = float(trader_state.get("aco_obi_ema", 0.0))
        smoothed = (
            (1.0 - self.ACO_OBI_EMA_ALPHA) * prev
            + self.ACO_OBI_EMA_ALPHA * raw_obi
        )
        trader_state["aco_obi_ema"] = smoothed
        return smoothed

    def _apply_alpha_unwind(
        self,
        position: int,
        alpha: float,
        best_bid: Optional[int],
        best_ask: Optional[int],
        bid_price: int,
        ask_price: int,
    ) -> Tuple[int, int]:
        """Skew passive quotes to reduce an opposing large position."""
        if best_bid is None or best_ask is None:
            return bid_price, ask_price
        if abs(position) < self.ACO_ALPHA_POSITION_DEADBAND:
            return bid_price, ask_price
        if abs(alpha) < self.ACO_ALPHA_THRESHOLD:
            return bid_price, ask_price

        steps = 1 + int(
            (abs(alpha) - self.ACO_ALPHA_THRESHOLD) / self.ACO_ALPHA_TICK_SIZE
        )
        steps = min(self.ACO_ALPHA_MAX_UNWIND_TICKS, max(1, steps))

        # Long + bearish alpha → lower ask to sell faster
        if position > 0 and alpha < 0:
            ask_price = max(best_bid + 1, ask_price - steps)
        # Short + bullish alpha → raise bid to buy back faster
        elif position < 0 and alpha > 0:
            bid_price = min(best_ask - 1, bid_price + steps)

        return bid_price, ask_price

    def _apply_obi_lean(
        self,
        obi: float,
        best_bid: Optional[int],
        best_ask: Optional[int],
        bid_price: int,
        ask_price: int,
    ) -> Tuple[int, int]:
        """Add a small OBI-driven lean to the passive quote.

        When more resting bids than asks (positive OBI):
          • Raise the bid by up to OBI_MAX_LEAN_TICKS — we want to get
            filled on the buy side before the price ticks up.
          • Leave the ask unchanged (no reason to sell into rising pressure).

        When more resting asks than bids (negative OBI):
          • Lower the ask by up to OBI_MAX_LEAN_TICKS — sell before the
            price ticks down.
          • Leave the bid unchanged.
        """
        if abs(obi) < self.ACO_OBI_THRESHOLD:
            return bid_price, ask_price
        if best_bid is None or best_ask is None:
            return bid_price, ask_price

        lean = self.ACO_OBI_MAX_LEAN_TICKS

        if obi > 0:
            # Bullish pressure — lean bid up
            bid_price = min(best_ask - 1, bid_price + lean)
        else:
            # Bearish pressure — lean ask down
            ask_price = max(best_bid + 1, ask_price - lean)

        return bid_price, ask_price

    # ── IPR strategy ──────────────────────────────────────────────────────

    def _trade_ipr(
        self, state: TradingState, trader_state: Dict[str, float]
    ) -> List[Order]:
        """Trend-following IPR strategy with tranche-based entry and exit."""
        product = self.IPR
        order_depth = state.order_depths[product]
        position = self._position(state, product)
        limit = self.LIMITS[product]
        orders: List[Order] = []

        mid_price = self._mid_price(order_depth)
        if mid_price is None:
            return orders

        fair_value = self._estimate_ipr_fair_value(
            trader_state=trader_state,
            timestamp=state.timestamp,
            observed_mid=mid_price,
        )
        rounded_fair = int(round(fair_value))
        high_water = self._update_ipr_high(trader_state, mid_price)

        buy_used = 0
        sell_used = 0

        if order_depth.sell_orders:
            for price in sorted(order_depth.sell_orders):
                remaining_buy = limit - position - buy_used
                if remaining_buy <= 0:
                    break

                if price <= rounded_fair + self.IPR_DIP_EDGE:
                    desired = remaining_buy
                elif price <= rounded_fair + self.IPR_MID_EDGE:
                    desired = min(
                        remaining_buy,
                        max(0, self.IPR_MID_TARGET - position - buy_used),
                    )
                elif price <= rounded_fair + self.IPR_TAKE_EDGE:
                    desired = min(
                        remaining_buy,
                        max(0, self.IPR_BASE_TARGET - position - buy_used),
                    )
                else:
                    break

                quantity = min(-order_depth.sell_orders[price], desired)
                if quantity > 0:
                    orders.append(Order(product, price, quantity))
                    buy_used += quantity

        effective_pos = position + buy_used - sell_used
        is_mean_reverting = high_water - mid_price >= self.IPR_MR_TRIGGER

        if order_depth.buy_orders and effective_pos > 0:
            for price in sorted(order_depth.buy_orders, reverse=True):
                if effective_pos <= 0:
                    break

                target_floor = None
                if price >= rounded_fair + self.IPR_BASE_EXIT_EDGE:
                    target_floor = self.IPR_HOLD_FLOOR
                elif price >= rounded_fair + self.IPR_MID_EXIT_EDGE:
                    target_floor = self.IPR_BASE_TARGET
                elif price >= rounded_fair + self.IPR_DIP_EXIT_EDGE:
                    target_floor = self.IPR_MID_TARGET
                elif is_mean_reverting and price >= rounded_fair + self.IPR_MR_EXIT_EDGE:
                    target_floor = self.IPR_BASE_TARGET
                else:
                    break

                desired = max(0, effective_pos - target_floor)
                quantity = min(order_depth.buy_orders[price], desired)
                if quantity > 0:
                    orders.append(Order(product, price, -quantity))
                    sell_used += quantity
                    effective_pos -= quantity

        remaining_buy = limit - position - buy_used
        effective_pos = position + buy_used - sell_used
        if remaining_buy > 0:
            if effective_pos < self.IPR_BASE_TARGET:
                passive_price = rounded_fair + 3
            elif effective_pos < self.IPR_MID_TARGET:
                passive_price = rounded_fair + 2
            else:
                passive_price = rounded_fair + 1

            passive_qty = min(remaining_buy, self.IPR_PASSIVE_CLIP)
            if passive_qty > 0:
                orders.append(Order(product, passive_price, passive_qty))

        remaining_sell = max(0, position - sell_used)
        if remaining_sell > 0:
            if effective_pos > self.IPR_MID_TARGET:
                spike_price = rounded_fair + 5
                target_floor = self.IPR_MID_TARGET
            elif effective_pos > self.IPR_BASE_TARGET:
                spike_price = rounded_fair + self.IPR_BASE_EXIT_EDGE
                target_floor = self.IPR_BASE_TARGET
            else:
                spike_price = rounded_fair + self.IPR_TAKE_EDGE + 3
                target_floor = self.IPR_HOLD_FLOOR

            spike_qty = min(
                remaining_sell,
                max(0, effective_pos - target_floor),
                self.IPR_SPIKE_CLIP,
            )
            if spike_qty > 0:
                orders.append(Order(product, spike_price, -spike_qty))

        return orders

    def _estimate_ipr_fair_value(
        self,
        trader_state: Dict[str, float],
        timestamp: int,
        observed_mid: float,
    ) -> float:
        """Project IPR fair value using a constant-growth model with drift correction.

        On the first call we anchor the base price to the observed mid.
        On subsequent calls we nudge the base price slightly toward the
        observed mid so our projection stays grounded in reality.
        """
        if "ipr_base_price" not in trader_state:
            trader_state["ipr_base_price"] = observed_mid
            trader_state["ipr_start_timestamp"] = float(timestamp)

        elapsed = timestamp - int(trader_state["ipr_start_timestamp"])
        projected = (
            trader_state["ipr_base_price"]
            + elapsed * self.IPR_GROWTH_PER_TIMESTAMP
        )
        # Drift correction: pull base price slightly toward current observed mid
        trader_state["ipr_base_price"] += (
            (observed_mid - projected) * self.IPR_DRIFT_CORRECTION
        )
        if not math.isfinite(trader_state["ipr_base_price"]):
            trader_state["ipr_base_price"] = observed_mid

        elapsed = timestamp - int(trader_state["ipr_start_timestamp"])
        return trader_state["ipr_base_price"] + elapsed * self.IPR_GROWTH_PER_TIMESTAMP

    def _update_ipr_high(
        self,
        trader_state: Dict[str, float],
        observed_mid: float,
    ) -> float:
        previous_high = float(trader_state.get("ipr_high", observed_mid))
        if observed_mid >= previous_high:
            updated_high = observed_mid
        else:
            updated_high = (
                previous_high * self.IPR_HIGH_DECAY
                + observed_mid * self.IPR_HIGH_REFRESH
            )
        trader_state["ipr_high"] = updated_high
        return updated_high

    # ── Shared order-execution helpers ────────────────────────────────────

    def _take_sells_up_to(
        self,
        orders: List[Order],
        product: str,
        sell_orders: Dict[int, int],
        max_price: int,
        capacity: int,
    ) -> int:
        """Sweep ascending ask levels up to max_price; return units bought."""
        used = 0
        for price in sorted(sell_orders):
            if price > max_price or used >= capacity:
                break
            available = -sell_orders[price]
            quantity = min(available, capacity - used)
            if quantity > 0:
                orders.append(Order(product, price, quantity))
                used += quantity
        return used

    def _hit_buys_down_to(
        self,
        orders: List[Order],
        product: str,
        buy_orders: Dict[int, int],
        min_price: int,
        capacity: int,
    ) -> int:
        """Sweep descending bid levels down to min_price; return units sold."""
        used = 0
        for price in sorted(buy_orders, reverse=True):
            if price < min_price or used >= capacity:
                break
            available = buy_orders[price]
            quantity = min(available, capacity - used)
            if quantity > 0:
                orders.append(Order(product, price, -quantity))
                used += quantity
        return used

    # ── Book analytics ────────────────────────────────────────────────────

    def _book_vwap_mid(
        self, order_depth: OrderDepth, levels: int
    ) -> Optional[float]:
        bid_levels = self._top_levels(order_depth.buy_orders, levels, reverse=True)
        ask_levels = self._top_levels(order_depth.sell_orders, levels, reverse=False)
        bid_vwap = self._side_vwap(bid_levels)
        ask_vwap = self._side_vwap(ask_levels)
        if bid_vwap is None or ask_vwap is None:
            return None
        return (bid_vwap + ask_vwap) / 2.0

    def _side_vwap(self, levels: List[Tuple[int, int]]) -> Optional[float]:
        total_vol = sum(v for _, v in levels)
        if total_vol <= 0:
            return None
        return sum(p * v for p, v in levels) / total_vol

    def _top_levels(
        self,
        levels: Dict[int, int],
        limit: int,
        reverse: bool,
    ) -> List[Tuple[int, int]]:
        result: List[Tuple[int, int]] = []
        for price, volume in sorted(levels.items(), reverse=reverse)[:limit]:
            vol = volume if volume > 0 else -volume
            if vol > 0:
                result.append((price, vol))
        return result

    def _mid_price(self, order_depth: OrderDepth) -> Optional[float]:
        best_bid, best_ask = self._best_prices(order_depth)
        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2.0
        if best_bid is not None:
            return float(best_bid)
        if best_ask is not None:
            return float(best_ask)
        return None

    # ── State and position helpers ────────────────────────────────────────

    def _capacities(self, product: str, position: int) -> Tuple[int, int]:
        limit = self.LIMITS[product]
        return limit - position, limit + position

    def _position(self, state: TradingState, product: str) -> int:
        return state.position.get(product, 0)

    def _best_prices(
        self, order_depth: OrderDepth
    ) -> Tuple[Optional[int], Optional[int]]:
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        return best_bid, best_ask

    def _load_state(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}