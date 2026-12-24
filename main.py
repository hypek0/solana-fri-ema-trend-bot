# EMA trend-following Solana paper trader with short-cycle rebalancing and a drawdown guard.
"""Deterministic paper-trading strategy for the bars-replay protocol."""

import json
import sys


FAST_SPAN = 16
SLOW_SPAN = 48
TOP_K = 3
TARGET_BPS = 2400
REBALANCE_EVERY = 6
TREND_MIN = 0.0
MIN_BARS = 24
DRAWDOWN_STOP = 0.82
TRIM_RATIO = 1.20
TOP_UP_RATIO = 0.05


def integer(value, default=0):
    """Parse an integer-like protocol value without raising."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def decimal(value, default=0.0):
    """Parse a numeric value used in account and price calculations."""
    try:
        result = float(value)
        return result if result == result else default
    except (TypeError, ValueError, OverflowError):
        return default


def scaled_integer(value, scale, default=0):
    """Convert a protocol decimal string to an integer at its stated scale."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def update_ema(previous, close, span):
    """Return an EMA initialized from its first observed closing price."""
    if previous is None:
        return close
    alpha = 2.0 / (span + 1.0)
    return alpha * close + (1.0 - alpha) * previous


def symbol_state():
    """Create the mutable indicators kept for each known symbol."""
    return {"fast": None, "slow": None, "bars_seen": 0, "last_close": 0}


def make_client_id(seq, index, side):
    """Build a compact deterministic ID that conforms to the protocol."""
    return "ema-{}-{}-{}".format(max(0, seq), side, index)


def account_positions(account):
    """Return valid positive holdings indexed by symbol."""
    result = {}
    rows = account.get("positions", [])
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("symbol")
        if not isinstance(name, str) or not name:
            continue
        quantity = integer(row.get("qty"), 0)
        if quantity > 0:
            result[name] = {
                "qty": quantity,
                "cost": integer(row.get("cost_quote_units"), 0),
            }
    return result


def position_value(quantity, close, qty_scale, price_scale, quote_scale):
    """Compute marked value in quote units using integer arithmetic."""
    if quantity <= 0 or close <= 0:
        return 0
    numerator = quantity * close * (10 ** max(0, quote_scale))
    denominator = 10 ** max(0, qty_scale + price_scale)
    return numerator // max(1, denominator)


def desired_symbols(states, symbols):
    """Select the best eligible uptrending symbols with stable tie breaks."""
    ranked = []
    for name in symbols:
        state = states.get(name)
        if not state or state["bars_seen"] < MIN_BARS:
            continue
        slow = state["slow"]
        fast = state["fast"]
        if slow is None or fast is None or slow <= 0:
            continue
        score = fast / slow - 1.0
        if score > TREND_MIN:
            ranked.append((score, name))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in ranked[:TOP_K]]


def sell_order(name, quantity, seq, index):
    """Format a sell order while preserving the exact quantity string."""
    return {
        "side": "sell",
        "client_id": make_client_id(seq, index, "sell"),
        "symbol": name,
        "qty": str(max(0, quantity)),
        "max_slippage_bps": 1000,
    }


def buy_order(name, notional, seq, index):
    """Format a quote-denominated buy order."""
    return {
        "side": "buy",
        "client_id": make_client_id(seq, index, "buy"),
        "symbol": name,
        "notional_quote_units": str(max(0, notional)),
        "max_slippage_bps": 1000,
    }


def load_hello(message):
    """Normalize hello metadata and initialize indicator state."""
    raw_symbols = message.get("symbols", [])
    scales = {}
    names = []
    if isinstance(raw_symbols, list):
        for row in raw_symbols:
            if not isinstance(row, dict):
                continue
            name = row.get("symbol")
            if not isinstance(name, str) or not name or name in scales:
                continue
            scales[name] = (
                max(0, integer(row.get("price_scale"), 6)),
                max(0, integer(row.get("qty_scale"), 6)),
            )
            names.append(name)
    caps = message.get("caps", {})
    if not isinstance(caps, dict):
        caps = {}
    capital = message.get("capital", {})
    if not isinstance(capital, dict):
        capital = {}
    return {
        "names": names,
        "scales": scales,
        "quote_scale": max(0, integer(capital.get("quote_scale"), 6)),
        "max_orders": max(0, integer(caps.get("max_orders_per_bar"), 16)),
        "warmup": max(0, integer(message.get("warmup_bars"), 0)),
        "states": {name: symbol_state() for name in names},
    }


def update_indicators(batch, config):
    """Apply all valid closes in a batch to known symbols only."""
    bars = batch.get("bars", [])
    if not isinstance(bars, list):
        return
    for bar in bars:
        if not isinstance(bar, dict):
            continue
        name = bar.get("symbol")
        if name not in config["states"]:
            continue
        price_scale, _ = config["scales"].get(name, (6, 6))
        close_int = scaled_integer(bar.get("c"), price_scale, 0)
        if close_int <= 0:
            continue
        close = close_int / (10 ** price_scale)
        state = config["states"][name]
        state["fast"] = update_ema(state["fast"], close, FAST_SPAN)
        state["slow"] = update_ema(state["slow"], close, SLOW_SPAN)
        state["bars_seen"] += 1
        state["last_close"] = close_int


def marked_positions(account, config):
    """Return holdings and their current marked quote values."""
    holdings = account_positions(account)
    values = {}
    for name, holding in holdings.items():
        price_scale, qty_scale = config["scales"].get(name, (6, 6))
        close_int = config["states"].get(name, {}).get("last_close", 0)
        values[name] = position_value(
            holding["qty"], close_int, qty_scale, price_scale,
            config["quote_scale"],
        )
    return holdings, values


def build_sells(holdings, values, desired, target, seq, order_limit):
    """Sell excluded holdings and trim oversized desired holdings."""
    orders = []
    desired_set = set(desired)
    for name in sorted(holdings):
        if len(orders) >= order_limit:
            break
        holding = holdings[name]
        value = values.get(name, 0)
        if name not in desired_set:
            orders.append(sell_order(name, holding["qty"], seq, len(orders)))
            continue
        threshold = target * TRIM_RATIO
        if value > threshold and value > 0:
            excess = value - target
            qty_to_sell = holding["qty"] * int(excess * 1000000 / value) // 1000000
            if qty_to_sell > 0:
                orders.append(sell_order(name, qty_to_sell, seq, len(orders)))
    return orders


def build_buys(desired, values, target, cash, min_notional, seq, order_limit):
    """Buy target deficits in stable order while respecting available cash."""
    orders = []
    remaining_cash = max(0, cash)
    buffer = max(1, remaining_cash // 10000) if remaining_cash else 0
    remaining_cash = max(0, remaining_cash - buffer)
    for name in desired:
        if len(orders) >= order_limit:
            break
        current = values.get(name, 0)
        deficit = max(0, target - current)
        if deficit <= target * TOP_UP_RATIO:
            continue
        notional = min(deficit, remaining_cash)
        if notional < min_notional:
            continue
        orders.append(buy_order(name, notional, seq, len(orders)))
        remaining_cash -= notional
    return orders


def process_batch(batch, config, runtime):
    """Update state and construct the sole response for one batch."""
    seq = max(0, integer(batch.get("seq"), 0))
    update_indicators(batch, config)
    account = batch.get("account", {})
    if not isinstance(account, dict):
        account = {}
    equity = max(0, integer(account.get("equity_quote_units"), 0))
    runtime["peak"] = max(runtime.get("peak", 0), equity)
    holdings, values = marked_positions(account, config)
    orders = []

    if runtime.get("stopped", False):
        return {"type": "reply", "seq": seq, "orders": orders}

    if runtime["peak"] > 0 and equity < DRAWDOWN_STOP * runtime["peak"]:
        for name in sorted(holdings):
            if len(orders) >= config["max_orders"]:
                break
            orders.append(sell_order(name, holdings[name]["qty"], seq, len(orders)))
        runtime["stopped"] = True
        runtime["pending"] = None
        return {"type": "reply", "seq": seq, "orders": orders}

    pending = runtime.get("pending")
    if pending is not None:
        target = equity * TARGET_BPS // 10000
        cash = max(0, integer(account.get("cash_quote_units"), 0))
        orders = build_buys(
            pending, values, target, cash,
            max(0, integer(config.get("min_notional", 0), 0)),
            seq, config["max_orders"],
        )
        runtime["pending"] = None
        return {"type": "reply", "seq": seq, "orders": orders}

    warmup = config["warmup"]
    if seq < warmup or (seq - warmup) % REBALANCE_EVERY != 0:
        return {"type": "reply", "seq": seq, "orders": orders}

    desired = desired_symbols(config["states"], config["names"])
    target = equity * TARGET_BPS // 10000
    sells = build_sells(
        holdings, values, desired, target, seq, config["max_orders"]
    )
    if sells:
        runtime["pending"] = desired
        orders = sells
    else:
        cash = max(0, integer(account.get("cash_quote_units"), 0))
        orders = build_buys(
            desired, values, target, cash,
            max(0, integer(config.get("min_notional", 0), 0)),
            seq, config["max_orders"],
        )
    return {"type": "reply", "seq": seq, "orders": orders}


def emit(message):
    """Write one compact JSON protocol line and flush immediately."""
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main():
    """Read protocol messages until done or end of input."""
    config = None
    runtime = {"peak": 0, "stopped": False, "pending": None}
    for raw_line in sys.stdin:
        try:
            message = json.loads(raw_line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(message, dict):
            continue
        kind = message.get("type")
        if kind == "hello":
            config = load_hello(message)
            fees = message.get("fees", {})
            if isinstance(fees, dict):
                config["min_notional"] = max(
                    0, integer(fees.get("min_notional_quote_units"), 0)
                )
            continue
        if kind == "done":
            break
        if kind != "batch":
            continue
        if config is None:
            config = load_hello({})
        try:
            reply = process_batch(message, config, runtime)
        except (ArithmeticError, KeyError, TypeError, ValueError):
            reply = {
                "type": "reply",
                "seq": max(0, integer(message.get("seq"), 0)),
                "orders": [],
            }
        emit(reply)


if __name__ == "__main__":
    main()
