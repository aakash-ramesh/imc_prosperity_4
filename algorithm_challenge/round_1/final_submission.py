from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict
import json
import math


class Trader:
    """
    trader2_27.py - FLOW_TILT sweep: 0.70 (very strict).

    Only fires on very lopsided flow (~85%/15%). Almost
    identical to no-tilt baseline; serves as the "does flow
    tilt help at all?" reference point — if this matches 2_20,
    the signal isn't doing much work.
    """

    LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    ACO_FAIR = 10000
    IPR_GROWTH = 0.001002

    SKEW_DIV = 15
    SKEW_CAP = 6
    PASSIVE_CLIP = 50

    VOL_WINDOW = 30
    VOL_WIDE = 2.5

    FLOW_WINDOW = 10
    FLOW_TILT = 0.70

    def bid(self):
        return 15

    def run(self, state: TradingState):
        td = self._load_state(state.traderData)
        result: Dict[str, List[Order]] = {}

        for product in state.order_depths:
            if product == "ASH_COATED_OSMIUM":
                result[product] = self._trade_aco(state, td)
            elif product == "INTARIAN_PEPPER_ROOT":
                result[product] = self._trade_ipr(state, td)
            else:
                result[product] = []

        return result, 0, json.dumps(td)

    def _load_state(self, raw: str) -> dict:
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                pass
        return {}

    def _pos(self, state: TradingState, product: str) -> int:
        return state.position.get(product, 0)

    def _best(self, od: OrderDepth):
        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        return bb, ba

    def _mid(self, od: OrderDepth):
        bb, ba = self._best(od)
        if bb is not None and ba is not None:
            return (bb + ba) / 2
        return bb if bb is not None else ba

    def _remaining_buy_cap(self, pos: int, limit: int, used: int) -> int:
        return max(0, limit - pos - used)

    def _remaining_sell_cap(self, pos: int, limit: int, used: int) -> int:
        return max(0, limit + pos - used)

    def _rolling_vol(self, mids: List[float]) -> float:
        n = len(mids)
        if n < 5:
            return 1.0
        mu = sum(mids) / n
        var = sum((x - mu) ** 2 for x in mids) / n
        return math.sqrt(var)

    def _flow_ratio(self, flow_hist: List[dict]) -> float:
        total_qty = sum(e["qty"] for e in flow_hist)
        if total_qty <= 0:
            return 0.0
        signed = sum(e["signed"] for e in flow_hist)
        return signed / total_qty

    def _choose_bid_price(self, od: OrderDepth, max_bid: int, spread: int | None) -> int:
        if not od.buy_orders:
            return max_bid

        buy_levels = sorted(od.buy_orders.items(), key=lambda x: x[0], reverse=True)

        if spread is not None and spread <= 14:
            for bp, bv in buy_levels:
                if bp <= max_bid:
                    return bp
            return max_bid

        candidate = None
        for bp, bv in buy_levels:
            if bp > max_bid:
                continue
            improved = bp + 1
            if improved <= max_bid and bv > 1:
                candidate = improved
                break
            candidate = bp
            break

        return candidate if candidate is not None else max_bid

    def _choose_ask_price(self, od: OrderDepth, min_ask: int, spread: int | None) -> int:
        if not od.sell_orders:
            return min_ask

        sell_levels = sorted(od.sell_orders.items(), key=lambda x: x[0])

        if spread is not None and spread <= 14:
            for sp, sv in sell_levels:
                if sp >= min_ask:
                    return sp
            return min_ask

        candidate = None
        for sp, sv in sell_levels:
            if sp < min_ask:
                continue
            improved = sp - 1
            if improved >= min_ask and abs(sv) > 1:
                candidate = improved
                break
            candidate = sp
            break

        return candidate if candidate is not None else min_ask

    def _trade_aco(self, state: TradingState, td: dict) -> List[Order]:
        P = "ASH_COATED_OSMIUM"
        od = state.order_depths[P]
        pos = self._pos(state, P)
        limit = self.LIMITS[P]
        fair = self.ACO_FAIR
        orders: List[Order] = []

        bb, ba = self._best(od)
        if bb is None and ba is None:
            return orders

        spread = None if (bb is None or ba is None) else (ba - bb)
        mid = self._mid(od)

        mids = td.get("aco_mids", [])
        if mid is not None:
            mids.append(mid)
            if len(mids) > self.VOL_WINDOW:
                mids = mids[-self.VOL_WINDOW:]
            td["aco_mids"] = mids

        vol = self._rolling_vol(mids)
        base_edge = 2 if vol >= self.VOL_WIDE else 1

        flow_hist = td.get("aco_flow", [])
        market_trades = state.market_trades.get(P, []) if state.market_trades else []
        if mid is not None:
            signed = 0
            qty = 0
            for t in market_trades:
                if t.price > mid:
                    signed += t.quantity
                    qty += t.quantity
                elif t.price < mid:
                    signed -= t.quantity
                    qty += t.quantity
            if qty > 0:
                flow_hist.append({"signed": signed, "qty": qty})
                if len(flow_hist) > self.FLOW_WINDOW:
                    flow_hist = flow_hist[-self.FLOW_WINDOW:]
                td["aco_flow"] = flow_hist

        flow_ratio = self._flow_ratio(flow_hist)
        if flow_ratio > self.FLOW_TILT:
            tilt = 1
        elif flow_ratio < -self.FLOW_TILT:
            tilt = -1
        else:
            tilt = 0

        buy_used = 0
        sell_used = 0

        take_buy_threshold = fair - 1
        take_sell_threshold = fair + 1

        if spread is not None and spread >= 18 and mid is not None:
            if mid < fair - 1:
                take_buy_threshold = fair
            elif mid > fair + 1:
                take_sell_threshold = fair

        if od.sell_orders:
            for price in sorted(od.sell_orders):
                if price <= take_buy_threshold:
                    cap = self._remaining_buy_cap(pos, limit, buy_used)
                    if cap <= 0:
                        break
                    v = min(-od.sell_orders[price], cap)
                    if v > 0:
                        orders.append(Order(P, price, v))
                        buy_used += v
                else:
                    break

        if od.buy_orders:
            for price in sorted(od.buy_orders, reverse=True):
                if price >= take_sell_threshold:
                    cap = self._remaining_sell_cap(pos, limit, sell_used)
                    if cap <= 0:
                        break
                    v = min(od.buy_orders[price], cap)
                    if v > 0:
                        orders.append(Order(P, price, -v))
                        sell_used += v
                else:
                    break

        remaining_buy = self._remaining_buy_cap(pos, limit, buy_used)
        remaining_sell = self._remaining_sell_cap(pos, limit, sell_used)

        if remaining_buy <= 0 and remaining_sell <= 0:
            return orders

        skew = min(self.SKEW_CAP, max(-self.SKEW_CAP, pos // self.SKEW_DIV))
        max_bid = fair - base_edge - max(0, skew) + tilt
        min_ask = fair + base_edge + max(0, -skew) + tilt

        bid_price = self._choose_bid_price(od, max_bid, spread)
        ask_price = self._choose_ask_price(od, min_ask, spread)

        if bid_price >= ask_price:
            bid_price = max_bid
            ask_price = min_ask

        buy_qty = min(remaining_buy, self.PASSIVE_CLIP)
        sell_qty = min(remaining_sell, self.PASSIVE_CLIP)

        if buy_qty > 0:
            orders.append(Order(P, bid_price, buy_qty))
        if sell_qty > 0:
            orders.append(Order(P, ask_price, -sell_qty))

        return orders

    def _trade_ipr(self, state: TradingState, td: dict) -> List[Order]:
        P = "INTARIAN_PEPPER_ROOT"
        od = state.order_depths[P]
        pos = self._pos(state, P)
        limit = self.LIMITS[P]
        orders: List[Order] = []

        mid = self._mid(od)
        if mid is None:
            return orders

        if "ipr_base" not in td:
            td["ipr_base"] = mid
            td["ipr_t0"] = state.timestamp

        elapsed = state.timestamp - td["ipr_t0"]
        fair = td["ipr_base"] + elapsed * self.IPR_GROWTH

        td["ipr_base"] += (mid - fair) * 0.002
        fair = td["ipr_base"] + elapsed * self.IPR_GROWTH
        fair_int = int(round(fair))

        buy_cap = limit - pos
        if buy_cap <= 0:
            return orders

        buy_used = 0

        if elapsed <= 400 and pos < 80:
            take_edge = 9
        elif elapsed <= 1200 and pos < 80:
            take_edge = 8
        else:
            take_edge = 7

        if od.sell_orders:
            for price in sorted(od.sell_orders):
                if price <= fair_int + take_edge:
                    cap = limit - pos - buy_used
                    if cap <= 0:
                        break
                    v = min(-od.sell_orders[price], cap)
                    if v > 0:
                        orders.append(Order(P, price, v))
                        buy_used += v
                else:
                    break

        remaining_buy = limit - pos - buy_used
        if remaining_buy <= 0:
            return orders

        if elapsed <= 400 and pos < 50:
            passive_price = fair_int + 2
            passive_qty = min(remaining_buy, 45)
        elif elapsed <= 1200 and pos < 80:
            passive_price = fair_int + 2
            passive_qty = min(remaining_buy, 35)
        else:
            passive_price = fair_int + 1
            passive_qty = remaining_buy

        if passive_qty > 0:
            orders.append(Order(P, passive_price, passive_qty))

        return orders