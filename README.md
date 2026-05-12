# IMC Prosperity 4 — Final Algorithmic Submissions

This repository collects our team's final algorithmic trading submissions for **IMC Prosperity 4**, organized round by round. Each round folder contains the Python file submitted to the platform, together with the platform log/result artifacts that came back from the run.

Prosperity is IMC's multi-round virtual trading competition. In each round, teams submit a Python `Trader` class that reads the current market state, places orders across available products, and maximizes XIREC PnL subject to product-level position limits.

> Note: the files here are final submission snapshots, not a fully packaged local backtesting framework. They are intended to document the final strategies and preserve the submitted code.

---

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── rounds/
│   ├── round_1/
│   │   ├── final_submission.py
│   │   ├── submission_result.json
│   │   ├── submission_log.log
│   │   └── metadata.json
│   ├── round_2/
│   ├── round_3/
│   ├── round_4/
│   └── round_5/
└── .gitignore
```

Each `final_submission.py` follows the official Prosperity interface:

```python
class Trader:
    def run(self, state: TradingState):
        return orders, conversions, traderData
```

The strategy stores persistent state across ticks through `traderData` where needed.

---

## Submission summary

| Round | Final file | Main products | Reported platform profit |
|---:|---|---|---:|
| 1 | `rounds/round_1/final_submission.py` | `ASH_COATED_OSMIUM`, `INTARIAN_PEPPER_ROOT` | 10,661.50 |
| 2 | `rounds/round_2/final_submission.py` | `ASH_COATED_OSMIUM`, `INTARIAN_PEPPER_ROOT` | 9,083.75 |
| 3 | `rounds/round_3/final_submission.py` | `HYDROGEL_PACK`, `VELVETFRUIT_EXTRACT`, `VEV_*` vouchers | 1,570.45 |
| 4 | `rounds/round_4/final_submission.py` | `HYDROGEL_PACK`, `VELVETFRUIT_EXTRACT`, `VEV_*` vouchers | 8,839.07 |
| 5 | `rounds/round_5/final_submission.py` | 50 Round 5 cross-sectional products | 15,313.58 |

---

# Round-by-round strategy notes

## Round 1 — Baseline market making and trend-aware quoting

### Challenge context

Round 1 introduced two products:

- `ASH_COATED_OSMIUM` with a stable/anchor-like fair value around 10,000.
- `INTARIAN_PEPPER_ROOT`, whose price exhibited a persistent upward drift/trend.

The core problem was to build a robust first-pass trading system that could make markets, take obvious mispricings, respect position limits, and avoid getting trapped with large inventory when the book moved against the strategy.

### What the code does

The Round 1 submission implements separate logic for each product.

#### `ASH_COATED_OSMIUM`

The strategy treats ACO as a mean-reverting product around a hard fair value of `10_000`.

Key components:

- **Fair-value anchoring**: buys when asks are meaningfully below fair and sells when bids are meaningfully above fair.
- **Passive market making**: when there is no obvious aggressive trade, the algorithm posts bid/ask liquidity around fair value.
- **Inventory skew**: quotes are adjusted based on current position so the bot is less likely to keep adding to an already-large inventory.
- **Rolling volatility adjustment**: the bot maintains a rolling mid-price history and widens the effective edge when volatility rises.
- **Flow tilt signal**: recent market trades are classified as buyer- or seller-initiated relative to mid. Only very lopsided flow triggers a one-tick directional tilt, making the strategy conservative about using noisy trade-flow signals.

In short, ACO is handled as a classic fair-value market-making problem: monetize spread, take stale quotes, and dynamically manage inventory.

#### `INTARIAN_PEPPER_ROOT`

The strategy models IPR with a deterministic growth assumption using `IPR_GROWTH = 0.001002` per timestamp unit.

Key components:

- **Trend-following fair value**: fair value grows over time, reflecting the upward drift observed in the product.
- **Dip buying**: the bot buys when offered prices are below or near modeled fair value.
- **Spike selling**: it sells only when prices are sufficiently rich relative to the growth-based fair estimate.
- **Passive quoting with skew**: quotes are positioned around the modeled fair value while accounting for inventory.

The main idea is that IPR should not be treated as purely stationary; the strategy leans long when the product trades below its modeled growth path and exits into favorable spikes.

---

## Round 2 — Improved order-book alpha for existing products

### Challenge context

Round 2 kept the same two main algorithmic products, but the market became more dynamic. The goal was to improve execution and signal quality instead of simply reusing the Round 1 logic.

### What the code does

The Round 2 strategy is a hybrid refinement of Round 1 with stronger microstructure logic.

#### `ASH_COATED_OSMIUM`

ACO is still treated as a stable/fair-value product, but the execution engine is improved with two smoothed signals.

Key components:

- **3-level VWAP book mid**: rather than relying only on best bid and best ask, the bot computes a volume-weighted fair view from the top three levels of the book.
- **Alpha signal**: the difference between the VWAP-based book mid and the displayed best-bid/ask mid. If the deeper book suggests pressure in one direction, the bot adjusts quote placement.
- **Order-book imbalance (OBI)**: compares volume at the best bid and best ask to detect short-term pressure.
- **EMA smoothing**: both the alpha and OBI signals are smoothed to reduce overreaction to one noisy book update.
- **Alpha unwind**: if the bot has a large position and the alpha signal points against it, the strategy leans quotes to unwind inventory.
- **OBI lean**: strong imbalance creates a small additional quote tilt.

This makes the ACO strategy less static: it still respects the stable fair value, but adapts its passive quoting to short-term market pressure.

#### `INTARIAN_PEPPER_ROOT`

IPR keeps the growth/fair-value model but adds richer inventory and execution rules.

Key components:

- **Growth-based fair value with drift correction**.
- **Tranche-based rotation**: target inventory is adjusted depending on how attractive the current price is relative to modeled fair value.
- **High-watermark tracking**: the bot tracks a smoothed recent high to detect pullbacks or mean-reversion opportunities.
- **Separate take and exit thresholds**: aggressive entry/exit behavior is controlled by different edge parameters depending on whether the market is trading at a dip, fair zone, or spike.

The result is a more nuanced trend-following/rotation strategy: build inventory when price is attractive, hold a core position during the trend, and reduce exposure into overextended moves.

---

## Round 3 — Delta-1 market making plus option smile fitting

### Challenge context

Round 3 introduced:

- `HYDROGEL_PACK`
- `VELVETFRUIT_EXTRACT`
- `VELVETFRUIT_EXTRACT` vouchers/options across multiple strikes, named as `VEV_4000`, `VEV_4500`, ..., `VEV_6500`.

The challenge became a combined **delta-1 + options** problem. The key task was to infer option fair values from the underlying, implied volatility, moneyness, and the observed cross-section of voucher prices.

### What the code does

The Round 3 submission has two major modules: delta-1 quoting and options quoting.

#### Delta-1 products: `HYDROGEL_PACK` and `VELVETFRUIT_EXTRACT`

The bot quotes both products using a microstructure-adjusted fair value.

Key components:

- **Best bid/ask mid** as the starting fair value.
- **Microprice adjustment** based on L1 volumes.
- **Order-book imbalance adjustment** to lean quotes toward short-term pressure.
- **Inventory penalty** to reduce the desire to buy when already long or sell when already short.
- **Aggressive taking** when the opposite side of the book crosses the adjusted fair value.
- **Passive posting** around the adjusted fair value when no obvious take exists.

This is a market-making layer designed to extract spread while controlling inventory.

#### Voucher/options strategy

For the VEV vouchers, the code implements a Black-Scholes-style relative-value engine.

Key components:

- **Time-to-expiry model**: converts the Prosperity timestamp into a remaining fraction of a year using `TTE_DAYS_AT_ROUND_START = 5` and `DAYS_PER_YEAR = 365`.
- **Implied volatility inversion**: for each voucher with a usable market price, the bot solves for implied volatility using Black-Scholes call pricing.
- **Moneyness transformation**: the smile is fit as a function of log-moneyness.
- **Quadratic smile fit**: the code fits a simple polynomial curve to observed implied vols.
- **Fair IV and fair option price**: each option gets a model-implied fair volatility and fair Black-Scholes price.
- **Curve residual trading**: if the market price is sufficiently below model fair, the bot buys; if sufficiently above model fair, it sells.
- **Microstructure overlays**: option fair value is adjusted using option book imbalance, microprice deviation, curve signal, and inventory.
- **Position limits**: vouchers use a larger limit than the delta-1 products, with per-product caps enforced in order sizing.

Overall, Round 3 is a volatility relative-value strategy: infer the smile from the listed vouchers, then trade deviations from that fitted surface.

---

## Round 4 — Refined option strategy with fixed per-strike selection

### Challenge context

Round 4 continued with `VELVETFRUIT_EXTRACT`, `HYDROGEL_PACK`, and the VEV voucher strip, but the remaining option expiry changed and the earlier Round 3 strategy needed refinement.

### What the code does

The Round 4 file is explicitly documented as an improvement over the previous option trader.

The main adjustment is moving away from dynamically focusing on the nearest strikes and instead using **fixed per-strike parameters**.

Key changes:

- **Updated time to expiry**: `TTE_DAYS_AT_ROUND_START = 4`.
- **Keep HYDROGEL active**: `HYDROGEL_PACK` remains the stronger delta-1 market-making product.
- **Reduce VELVETFRUIT delta-1 size**: the underlying is quoted more conservatively because it was flatter/noisier.
- **Disable weak/dead strikes**: `VEV_5100`, `VEV_5200`, `VEV_6000`, and `VEV_6500` are effectively disabled by setting size to zero or take edge to a very high threshold.
- **Emphasize better-performing strikes**: `VEV_5300`, `VEV_5400`, and `VEV_5500` receive more active sizing.
- **EMA-smoothed smile**: implied-volatility smile coefficients are smoothed across ticks to avoid overreacting to transient cross-sectional noise.
- **Per-strike curve coefficients**: each strike has its own sensitivity to the curve residual signal.

The structure is similar to Round 3, but the implementation is more selective. Instead of treating all strikes symmetrically, it allocates risk to strikes that had better observed behavior and avoids strikes that were noisy or structurally unprofitable.

---

## Round 5 — Cross-sectional intraday window strategy

### Challenge context

Round 5 switched to a broad universe of 50 products across categories such as Galaxy Sounds, Sleep Pods, Microchips, Pebbles, Robots, UV Visors, Translators, Panels, Oxygen Shakes, and Snack Packs. Each product had a small position limit of 10.

The final round emphasized cross-sectional pattern mining and timing. Instead of modeling one or two products deeply, the problem became identifying historical windows where each product had a reliable profitable direction.

### What the code does

The Round 5 strategy is an intraday-window trader.

Key components:

- **Per-product historical windows**: the code stores a dictionary called `WINDOWS`, mapping each product to three daily windows.
- **Day detection**: the global timestamp is mapped into a local day index and local timestamp.
- **Direction-based target position**:
  - `+1` direction means target `+10` units.
  - `-1` direction means target `-10` units.
  - `0` direction means stay flat.
- **Simple execution**:
  - If target position is above current position, buy at best ask.
  - If target position is below current position, sell at best bid.
- **Flat outside active windows**: the bot exits to zero when a product is outside its selected historical entry/exit interval.

This strategy is intentionally simple and robust. It does not estimate a continuously changing fair value. Instead, it uses precomputed historical best entry/exit intervals and trades only when the current product/day/time matches one of those intervals.

---


# External references

- Official Prosperity website: https://prosperity.imc.com/
- Public Prosperity 4 backtester documentation used for product/limit context: https://pypi.org/project/prosperity4btx/
