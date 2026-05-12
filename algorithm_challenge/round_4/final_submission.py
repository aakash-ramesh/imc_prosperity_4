"""
trader3_v2.py

Round 4 improvement over trader3.py.

Main idea:
    Keep the profitable parts of trader3:
        - HYDROGEL_PACK delta-1 market making
        - EMA-smoothed option IV smile
        - option curve residual mean reversion

    Fix the main issue:
        trader3 dynamically focused the 5 nearest strikes to spot.
        This gave aggressive size to VEV_5100 and VEV_5200, which performed badly.
        trader3_v2 uses fixed per-strike parameters instead.

Round 4 changes:
    - TTE_DAYS_AT_ROUND_START = 4
    - Reduce VELVETFRUIT_EXTRACT delta-1 aggressiveness
    - Disable bad/dead strikes:
        VEV_5100, VEV_5200, VEV_6000, VEV_6500
    - Keep/increase good strikes:
        VEV_5300, VEV_5400, VEV_5500
"""

import json
import math
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Tuple

from datamodel import Order, OrderDepth, TradingState

_N = NormalDist()

_EMA_ALPHA = 2.0 / (50 + 1)


class Trader:
    UNDERLYING = "VELVETFRUIT_EXTRACT"
    HYDROGEL = "HYDROGEL_PACK"

    ALL_STRIKES = (
        4000,
        4500,
        5000,
        5100,
        5200,
        5300,
        5400,
        5500,
        6000,
        6500,
    )

    # Round 4 final simulation starts with 4 days to expiry.
    TTE_DAYS_AT_ROUND_START = 4
    DAYS_PER_YEAR = 365.0

    LIMITS: Dict[str, int] = {
        UNDERLYING: 200,
        HYDROGEL: 200,
        **{f"VEV_{k}": 300 for k in ALL_STRIKES},
    }

    # ------------------------------------------------------------------
    # Delta-1 parameters
    # ------------------------------------------------------------------

    DELTA1_IMB_COEF = 0.6
    DELTA1_MICRO_COEF = 0.9
    DELTA1_INV_COEF = 2.5

    # Keep Hydrogel active. Reduce Velvetfruit because it was mostly flat/noisy.
    DELTA1_SIZE = {
        HYDROGEL: 25,
        UNDERLYING: 10,
    }

    DELTA1_TAKE_EDGE = {
        HYDROGEL: 0.0,
        UNDERLYING: 1.0,
    }

    # ------------------------------------------------------------------
    # Option parameters
    # ------------------------------------------------------------------

    OPTION_IMB_COEF = 1.4
    OPTION_MICRO_COEF = 1.2
    OPTION_INV_COEF = 0.8

    # Per-strike parameters based on trader3 backtest.
    #
    # size = 0 disables the strike.
    #
    # VEV_5100 and VEV_5200 were the big losers in the backtest.
    # VEV_5300, VEV_5400, VEV_5500 were the useful strikes.
    OPTION_PARAMS = {
        "VEV_4000": {
            "size": 10,
            "take_edge": 1.5,
            "curve_coef": 0.3,
        },
        "VEV_4500": {
            "size": 12,
            "take_edge": 1.5,
            "curve_coef": 0.5,
        },
        "VEV_5000": {
            "size": 12,
            "take_edge": 1.4,
            "curve_coef": 0.5,
        },
        "VEV_5100": {
            "size": 0,
            "take_edge": 999.0,
            "curve_coef": 0.0,
        },
        "VEV_5200": {
            "size": 0,
            "take_edge": 999.0,
            "curve_coef": 0.0,
        },
        "VEV_5300": {
            "size": 35,
            "take_edge": 0.8,
            "curve_coef": 0.9,
        },
        "VEV_5400": {
            "size": 35,
            "take_edge": 0.8,
            "curve_coef": 0.9,
        },
        "VEV_5500": {
            "size": 25,
            "take_edge": 0.9,
            "curve_coef": 0.8,
        },
        "VEV_6000": {
            "size": 0,
            "take_edge": 999.0,
            "curve_coef": 0.0,
        },
        "VEV_6500": {
            "size": 0,
            "take_edge": 999.0,
            "curve_coef": 0.0,
        },
    }

    MIN_EXTRINSIC_VALUE = 1.5
    MIN_POINTS_TO_FIT = 4

    @staticmethod
    def voucher(k: int) -> str:
        return f"VEV_{k}"

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, state: TradingState):
        orders: Dict[str, List[Order]] = {}
        st = self._load_state(state.traderData)

        # Delta-1 products
        for product in (self.UNDERLYING, self.HYDROGEL):
            depth = state.order_depths.get(product)
            if depth is None:
                continue

            product_orders = self._quote_delta1(
                product=product,
                depth=depth,
                position=state.position.get(product, 0),
            )

            if product_orders:
                orders[product] = product_orders

        # Options
        spot_depth = state.order_depths.get(self.UNDERLYING)
        spot = self._wall_mid(spot_depth) if spot_depth is not None else None
        tte = self._time_to_expiry_years(state.timestamp)

        if spot is not None and tte > 0:
            option_orders = self._quote_options(
                state=state,
                spot=spot,
                tte=tte,
                st=st,
            )
            orders.update(option_orders)

        return orders, 0, json.dumps(st)

    # ------------------------------------------------------------------
    # Delta-1 quoting
    # ------------------------------------------------------------------

    def _quote_delta1(
        self,
        product: str,
        depth: OrderDepth,
        position: int,
    ) -> List[Order]:

        best_bid = max(depth.buy_orders) if depth.buy_orders else None
        best_ask = min(depth.sell_orders) if depth.sell_orders else None

        if best_bid is None or best_ask is None:
            return []

        mid = (best_bid + best_ask) / 2.0

        bid_vol = abs(depth.buy_orders.get(best_bid, 0))
        ask_vol = abs(depth.sell_orders.get(best_ask, 0))

        imb = self._imbalance(bid_vol, ask_vol)
        micro_e = self._microprice(best_bid, bid_vol, best_ask, ask_vol) - mid

        limit = self.LIMITS[product]

        fair = (
            mid
            + self.DELTA1_IMB_COEF * imb
            + self.DELTA1_MICRO_COEF * micro_e
            - self.DELTA1_INV_COEF * position / max(1, limit)
        )

        base_size = self.DELTA1_SIZE.get(product, 10)
        take_edge = self.DELTA1_TAKE_EDGE.get(product, 1.0)

        return self._build_mm_orders(
            product=product,
            best_bid=best_bid,
            best_ask=best_ask,
            fair=fair,
            position=position,
            limit=limit,
            take_edge=take_edge,
            base_size=base_size,
        )

    # ------------------------------------------------------------------
    # Option quoting
    # ------------------------------------------------------------------

    def _quote_options(
        self,
        state: TradingState,
        spot: float,
        tte: float,
        st: Dict,
    ) -> Dict[str, List[Order]]:

        snapshots = self._collect_snapshots(state, spot, tte)

        if not snapshots:
            return {}

        # Update EMA IVs by strike
        for snap in snapshots:
            if snap["observed_iv"] is not None:
                key = f"ema_iv_{int(snap['strike'])}"
                prev = st.get(key)

                if prev is None:
                    st[key] = snap["observed_iv"]
                else:
                    st[key] = (
                        _EMA_ALPHA * snap["observed_iv"]
                        + (1.0 - _EMA_ALPHA) * float(prev)
                    )

        # Fit stable smile from EMA IVs
        ema_fit_points = []

        for k in self.ALL_STRIKES:
            key = f"ema_iv_{k}"
            if key in st:
                m = math.log(k / spot) / math.sqrt(tte)
                ema_fit_points.append((m, float(st[key])))

        if len(ema_fit_points) >= self.MIN_POINTS_TO_FIT:
            ema_smile = self._fit_smile(ema_fit_points)
        else:
            ema_smile = None

        orders: Dict[str, List[Order]] = {}

        for snap in snapshots:
            symbol = snap["symbol"]

            params = self.OPTION_PARAMS.get(symbol)

            if params is None:
                continue

            size = int(params["size"])

            # Hard-disable bad/dead strikes.
            if size <= 0:
                continue

            best_bid = int(snap["best_bid"])
            best_ask = int(snap["best_ask"])
            mid = float(snap["mid"])
            position = state.position.get(symbol, 0)
            limit = self.LIMITS[symbol]
            spread = max(1.0, float(snap["spread"]))

            ema_curve_resid = 0.0
            norm_curve = 0.0

            if ema_smile is not None and snap["moneyness"] is not None:
                ema_fit_iv = self._fair_iv(
                    smile=ema_smile,
                    m=float(snap["moneyness"]),
                )

                ema_theo = self._bs_call_price(
                    spot=spot,
                    strike=float(snap["strike"]),
                    tte=tte,
                    sigma=ema_fit_iv,
                )

                ema_curve_resid = mid - ema_theo
                norm_curve = ema_curve_resid / spread

            curve_coef = float(params["curve_coef"])

            fair = (
                mid
                + self.OPTION_IMB_COEF * float(snap["imbalance"])
                + self.OPTION_MICRO_COEF * float(snap["micro_edge"])
                - curve_coef * norm_curve
                - self.OPTION_INV_COEF * position / max(1, limit)
            )

            opt_orders = self._build_mm_orders(
                product=symbol,
                best_bid=best_bid,
                best_ask=best_ask,
                fair=fair,
                position=position,
                limit=limit,
                take_edge=float(params["take_edge"]),
                base_size=size,
            )

            if opt_orders:
                orders[symbol] = opt_orders

            st[f"{symbol}_curve_resid"] = ema_curve_resid

        return orders

    # ------------------------------------------------------------------
    # Order builder
    # ------------------------------------------------------------------

    def _build_mm_orders(
        self,
        product: str,
        best_bid: int,
        best_ask: int,
        fair: float,
        position: int,
        limit: int,
        take_edge: float,
        base_size: int,
    ) -> List[Order]:

        orders: List[Order] = []
        projected_position = position

        # Take cheap asks
        if best_ask <= fair - take_edge:
            qty = min(base_size, limit - projected_position)
            if qty > 0:
                orders.append(Order(product, best_ask, qty))
                projected_position += qty

        # Hit expensive bids
        if best_bid >= fair + take_edge:
            qty = min(base_size, limit + projected_position)
            if qty > 0:
                orders.append(Order(product, best_bid, -qty))
                projected_position -= qty

        # Passive market making inside the spread
        if best_ask - best_bid >= 2:
            bid_px = min(best_bid + 1, int(math.floor(fair)))
            ask_px = max(best_ask - 1, int(math.ceil(fair)))

            if bid_px < ask_px:
                buy_cap = min(base_size, limit - projected_position)
                sell_cap = min(base_size, limit + projected_position)

                if buy_cap > 0 and bid_px < best_ask:
                    orders.append(Order(product, bid_px, buy_cap))

                if sell_cap > 0 and ask_px > best_bid:
                    orders.append(Order(product, ask_px, -sell_cap))

        return orders

    # ------------------------------------------------------------------
    # Option snapshot collection
    # ------------------------------------------------------------------

    def _collect_snapshots(
        self,
        state: TradingState,
        spot: float,
        tte: float,
    ) -> List[Dict]:

        result: List[Dict] = []

        for strike in self.ALL_STRIKES:
            symbol = self.voucher(strike)
            depth = state.order_depths.get(symbol)

            if depth is None or not depth.buy_orders or not depth.sell_orders:
                continue

            best_bid = max(depth.buy_orders)
            best_ask = min(depth.sell_orders)

            bid_vol = abs(depth.buy_orders.get(best_bid, 0))
            ask_vol = abs(depth.sell_orders.get(best_ask, 0))

            mid = (best_bid + best_ask) / 2.0
            micro = self._microprice(best_bid, bid_vol, best_ask, ask_vol)

            intrinsic = max(spot - strike, 0.0)
            extrinsic = mid - intrinsic

            iv = None
            moneyness = None

            if extrinsic >= self.MIN_EXTRINSIC_VALUE:
                iv = self._implied_volatility(
                    spot=spot,
                    strike=float(strike),
                    tte=tte,
                    price=mid,
                )

                if iv is not None:
                    moneyness = math.log(strike / spot) / math.sqrt(tte)

            result.append(
                {
                    "symbol": symbol,
                    "strike": float(strike),
                    "best_bid": float(best_bid),
                    "best_ask": float(best_ask),
                    "mid": mid,
                    "spread": float(best_ask - best_bid),
                    "observed_iv": iv,
                    "moneyness": moneyness,
                    "imbalance": self._imbalance(bid_vol, ask_vol),
                    "micro_edge": micro - mid,
                }
            )

        return result

    # ------------------------------------------------------------------
    # Smile fitting
    # ------------------------------------------------------------------

    def _fit_smile(
        self,
        pts: Sequence[Tuple[float, float]],
    ) -> Optional[Tuple[float, float, float]]:

        if len(pts) < self.MIN_POINTS_TO_FIT:
            return None

        xtx = [[0.0] * 3 for _ in range(3)]
        xty = [0.0] * 3

        for x, y in pts:
            basis = [x * x, x, 1.0]

            for i in range(3):
                xty[i] += basis[i] * y
                for j in range(3):
                    xtx[i][j] += basis[i] * basis[j]

        # Small ridge term for stability
        for i in range(3):
            xtx[i][i] += 1e-6

        coef = self._gauss(xtx, xty)

        if coef is None:
            return None

        return coef[0], coef[1], coef[2]

    def _fair_iv(
        self,
        smile: Tuple[float, float, float],
        m: float,
    ) -> float:

        a, b, c = smile
        iv = a * m * m + b * m + c

        return max(0.05, min(1.5, iv))

    def _gauss(
        self,
        mat: Sequence[Sequence[float]],
        vec: Sequence[float],
    ) -> Optional[Tuple[float, ...]]:

        aug = [list(row) + [val] for row, val in zip(mat, vec)]
        n = len(aug)

        for pivot in range(n):
            best = max(range(pivot, n), key=lambda r: abs(aug[r][pivot]))

            if abs(aug[best][pivot]) < 1e-12:
                return None

            aug[pivot], aug[best] = aug[best], aug[pivot]

            scale = aug[pivot][pivot]
            for col in range(pivot, n + 1):
                aug[pivot][col] /= scale

            for row in range(n):
                if row == pivot:
                    continue

                factor = aug[row][pivot]

                for col in range(pivot, n + 1):
                    aug[row][col] -= factor * aug[pivot][col]

        return tuple(aug[row][n] for row in range(n))

    # ------------------------------------------------------------------
    # Black-Scholes helpers
    # ------------------------------------------------------------------

    def _implied_volatility(
        self,
        spot: float,
        strike: float,
        tte: float,
        price: float,
    ) -> Optional[float]:

        intrinsic = max(spot - strike, 0.0)

        if price <= intrinsic:
            return None

        lo = 1e-4
        hi = 3.0

        low_price = self._bs_call_price(spot, strike, tte, lo)
        high_price = self._bs_call_price(spot, strike, tte, hi)

        if price < low_price:
            return None

        if price > high_price:
            return None

        for _ in range(60):
            mid = 0.5 * (lo + hi)
            model_price = self._bs_call_price(spot, strike, tte, mid)

            if model_price < price:
                lo = mid
            else:
                hi = mid

        return 0.5 * (lo + hi)

    def _bs_call_price(
        self,
        spot: float,
        strike: float,
        tte: float,
        sigma: float,
    ) -> float:

        if tte <= 0 or sigma <= 0:
            return max(spot - strike, 0.0)

        sqrt_t = math.sqrt(tte)

        d1 = (
            math.log(spot / strike) + 0.5 * sigma * sigma * tte
        ) / (sigma * sqrt_t)

        d2 = d1 - sigma * sqrt_t

        return spot * _N.cdf(d1) - strike * _N.cdf(d2)

    def _time_to_expiry_years(self, timestamp: int) -> float:
        days_left = self.TTE_DAYS_AT_ROUND_START - timestamp / 1_000_000.0
        return max(0.0, days_left / self.DAYS_PER_YEAR)

    # ------------------------------------------------------------------
    # Book helpers
    # ------------------------------------------------------------------

    def _wall_mid(self, depth: Optional[OrderDepth]) -> Optional[float]:
        if depth is None or not depth.buy_orders or not depth.sell_orders:
            return None

        best_bid = max(depth.buy_orders)
        best_ask = min(depth.sell_orders)

        return 0.5 * (best_bid + best_ask)

    def _microprice(
        self,
        best_bid: int,
        bid_vol: int,
        best_ask: int,
        ask_vol: int,
    ) -> float:

        total = bid_vol + ask_vol

        if total <= 0:
            return 0.5 * (best_bid + best_ask)

        return (best_bid * ask_vol + best_ask * bid_vol) / total

    def _imbalance(
        self,
        bid_vol: int,
        ask_vol: int,
    ) -> float:

        total = bid_vol + ask_vol

        if total <= 0:
            return 0.0

        return (bid_vol - ask_vol) / total

    def _load_state(self, raw: str) -> Dict:
        if not raw:
            return {}

        try:
            decoded = json.loads(raw)
            return decoded if isinstance(decoded, dict) else {}
        except Exception:
            return {}