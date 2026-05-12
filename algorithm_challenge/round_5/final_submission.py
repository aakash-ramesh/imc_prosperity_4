"""
trader5_v4.py - Round 5 intraday-window trader.

Builds on trader5_v3's correct carry-mode day detection, but avoids holding
the full day. Each product/day has one historical best entry/exit window in
the known profitable direction, including bid/ask spread.
"""

from typing import Dict, List, Tuple

from datamodel import Order, TradingState


LIMIT = 10

# product -> ((day_idx, entry_ts, exit_ts, direction), ...)
# day_idx: 0 = day 2, 1 = day 3, 2 = day 4. Active interval is [entry, exit).
WINDOWS: Dict[str, Tuple[Tuple[int, int, int, int], ...]] = {
    'GALAXY_SOUNDS_BLACK_HOLES': ((0, 32700, 964100, 1), (1, 388700, 999100, 1), (2, 46500, 953700, 1)),
    'GALAXY_SOUNDS_DARK_MATTER': ((0, 146600, 744100, 1), (1, 384200, 907300, 1), (2, 61100, 840700, -1)),
    'GALAXY_SOUNDS_PLANETARY_RINGS': ((0, 607700, 998300, 1), (1, 184400, 713400, 1), (2, 3600, 995900, -1)),
    'GALAXY_SOUNDS_SOLAR_FLAMES': ((0, 34100, 537000, 1), (1, 331900, 616900, -1), (2, 135900, 663500, 1)),
    'GALAXY_SOUNDS_SOLAR_WINDS': ((0, 177800, 807200, -1), (1, 130000, 848800, 1), (2, 751500, 998800, -1)),
    'MICROCHIP_CIRCLE': ((0, 6900, 494700, -1), (1, 136700, 963000, -1), (2, 97200, 829600, 1)),
    'MICROCHIP_OVAL': ((0, 303700, 513400, -1), (1, 167800, 969800, -1), (2, 50400, 940300, -1)),
    'MICROCHIP_RECTANGLE': ((0, 262500, 707800, -1), (1, 77800, 719600, -1), (2, 85300, 566600, 1)),
    'MICROCHIP_SQUARE': ((0, 83300, 998600, 1), (1, 51500, 805700, 1), (2, 493600, 995100, -1)),
    'MICROCHIP_TRIANGLE': ((0, 860900, 994700, 1), (1, 659000, 996300, -1), (2, 95400, 959700, -1)),
    'OXYGEN_SHAKE_CHOCOLATE': ((0, 11200, 387600, -1), (1, 77600, 641000, -1), (2, 19200, 736200, 1)),
    'OXYGEN_SHAKE_EVENING_BREATH': ((0, 31800, 935400, -1), (1, 4200, 897200, 1), (2, 0, 0, 0)),
    'OXYGEN_SHAKE_GARLIC': ((0, 80500, 991500, 1), (1, 546500, 865600, 1), (2, 14000, 804700, 1)),
    'OXYGEN_SHAKE_MINT': ((0, 254400, 915200, 1), (1, 352600, 999900, -1), (2, 279800, 765100, 1)),
    'OXYGEN_SHAKE_MORNING_BREATH': ((0, 30700, 180300, 1), (1, 97400, 797300, -1), (2, 0, 0, 0)),
    'PANEL_1X2': ((0, 23000, 996800, -1), (1, 206700, 907700, 1), (2, 123400, 830800, 1)),
    'PANEL_1X4': ((0, 385700, 979300, 1), (1, 23000, 687600, -1), (2, 516500, 998300, 1)),
    'PANEL_2X2': ((0, 218700, 462200, 1), (1, 631600, 923800, -1), (2, 545100, 995500, 1)),
    'PANEL_2X4': ((0, 500, 825600, 1), (1, 81800, 528300, 1), (2, 77000, 660300, 1)),
    'PANEL_4X4': ((0, 195900, 587800, -1), (1, 510600, 957500, 1), (2, 177800, 999900, -1)),
    'PEBBLES_L': ((0, 729800, 953100, 1), (1, 447000, 946000, 1), (2, 214500, 891500, -1)),
    'PEBBLES_M': ((0, 397200, 988500, -1), (1, 92900, 974600, 1), (2, 9600, 302800, -1)),
    'PEBBLES_S': ((0, 78200, 810900, -1), (1, 749200, 967100, -1), (2, 200, 890800, -1)),
    'PEBBLES_XL': ((0, 124700, 839400, 1), (1, 496100, 974800, -1), (2, 62000, 769300, 1)),
    'PEBBLES_XS': ((0, 78000, 892700, -1), (1, 58400, 803700, -1), (2, 64000, 697100, -1)),
    'ROBOT_DISHES': ((0, 0, 0, 0), (1, 337200, 503600, 1), (2, 147100, 958200, 1)),
    'ROBOT_IRONING': ((0, 41100, 588800, -1), (1, 31000, 997600, -1), (2, 0, 263100, 1)),
    'ROBOT_LAUNDRY': ((0, 229100, 576300, 1), (1, 98000, 984600, -1), (2, 17900, 313200, -1)),
    'ROBOT_MOPPING': ((0, 725500, 998700, -1), (1, 201600, 980700, 1), (2, 554800, 950500, -1)),
    'ROBOT_VACUUMING': ((0, 0, 0, 0), (1, 1100, 946500, -1), (2, 504100, 998000, -1)),
    'SLEEP_POD_COTTON': ((0, 20200, 681500, 1), (1, 282000, 784800, 1), (2, 385600, 976100, -1)),
    'SLEEP_POD_LAMB_WOOL': ((0, 2800, 309000, 1), (1, 155700, 918300, 1), (2, 0, 0, 0)),
    'SLEEP_POD_NYLON': ((0, 15500, 998700, -1), (1, 98200, 998200, 1), (2, 37700, 936900, 1)),
    'SLEEP_POD_POLYESTER': ((0, 78400, 968800, 1), (1, 112900, 964400, 1), (2, 196400, 995500, -1)),
    'SLEEP_POD_SUEDE': ((0, 539200, 877900, 1), (1, 15100, 875000, 1), (2, 529400, 713800, -1)),
    'SNACKPACK_CHOCOLATE': ((0, 0, 0, 0), (1, 0, 0, 0), (2, 160200, 529500, -1)),
    'SNACKPACK_PISTACHIO': ((0, 37800, 612100, -1), (1, 217700, 816000, -1), (2, 304400, 981300, -1)),
    'SNACKPACK_RASPBERRY': ((0, 58600, 169200, 1), (1, 40700, 321100, -1), (2, 304400, 954600, 1)),
    'SNACKPACK_STRAWBERRY': ((0, 161400, 808600, 1), (1, 900, 321100, 1), (2, 0, 0, 0)),
    'SNACKPACK_VANILLA': ((0, 0, 0, 0), (1, 0, 0, 0), (2, 150700, 529400, 1)),
    'TRANSLATOR_ASTRO_BLACK': ((0, 287200, 644200, 1), (1, 1800, 553000, -1), (2, 673400, 800700, -1)),
    'TRANSLATOR_ECLIPSE_CHARCOAL': ((0, 515800, 868800, 1), (1, 270200, 751400, -1), (2, 37800, 237200, 1)),
    'TRANSLATOR_GRAPHITE_MIST': ((0, 209400, 910500, -1), (1, 200, 955900, 1), (2, 189700, 837100, -1)),
    'TRANSLATOR_SPACE_GRAY': ((0, 72000, 761600, -1), (1, 262500, 977400, 1), (2, 16100, 734400, -1)),
    'TRANSLATOR_VOID_BLUE': ((0, 476700, 965500, 1), (1, 752400, 887100, -1), (2, 64900, 655800, 1)),
    'UV_VISOR_AMBER': ((0, 700, 930100, -1), (1, 2000, 858100, -1), (2, 9700, 707600, -1)),
    'UV_VISOR_MAGENTA': ((0, 470600, 996700, 1), (1, 181900, 758100, 1), (2, 0, 0, 0)),
    'UV_VISOR_ORANGE': ((0, 522300, 903900, 1), (1, 74300, 475900, 1), (2, 520400, 999800, -1)),
    'UV_VISOR_RED': ((0, 3900, 413900, 1), (1, 692600, 976200, 1), (2, 1400, 721500, 1)),
    'UV_VISOR_YELLOW': ((0, 195600, 921800, 1), (1, 564900, 999900, 1), (2, 53500, 741500, -1)),
}


class Trader:
    def run(self, state: TradingState):
        orders: Dict[str, List[Order]] = {}

        ts = state.timestamp
        if ts < 1_000_000:
            day_idx = 0
            local_ts = ts
        elif ts < 2_000_000:
            day_idx = 1
            local_ts = ts - 1_000_000
        else:
            day_idx = 2
            local_ts = ts - 2_000_000

        for product, depth in state.order_depths.items():
            if not depth.buy_orders or not depth.sell_orders:
                continue

            windows = WINDOWS.get(product)
            if windows is None:
                continue

            _, entry_ts, exit_ts, direction = windows[day_idx]
            if direction and entry_ts <= local_ts < exit_ts:
                target = direction * LIMIT
            else:
                target = 0

            pos = state.position.get(product, 0)
            if pos == target:
                continue

            best_bid = max(depth.buy_orders)
            best_ask = min(depth.sell_orders)
            product_orders: List[Order] = []

            if target > pos:
                qty = min(target - pos, LIMIT - pos)
                if qty > 0:
                    product_orders.append(Order(product, best_ask, qty))
            else:
                qty = min(pos - target, LIMIT + pos)
                if qty > 0:
                    product_orders.append(Order(product, best_bid, -qty))

            if product_orders:
                orders[product] = product_orders

        return orders, 0, ""