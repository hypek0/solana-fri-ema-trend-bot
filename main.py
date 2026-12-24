# Causal long-only Solana dip rotation, ranking 24-hour washouts on scheduled rebalances.
"""A stdlib-only bars-replay/v1 paper-trading strategy."""

import json
import math
import sys


LOOKBACK = 24
TOP_K = 4
TOTAL_WEIGHT = 0.88
MIN_DIP = 0.02
REBALANCE_EVERY = 6
TRADE_THRESHOLD = 0.01
MAX_ASSET_WEIGHT = 0.24


class WashoutBot:
    """Keep causal close history and emit deterministic rebalance orders."""

    def __init__(self, hello):
        self.symbols = [item["symbol"] for item in hello["symbols"]]
        self.symbol_info = {item["symbol"]: item for item in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.max_orders = max(0, int(hello["caps"]["max_orders_per_bar"]))
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup_bars = int(hello.get("warmup_bars", 0))
        self.closes = {symbol: [] for symbol in self.symbols}
        self.client_counter = 0

    def record_bars(self, bars):
        """Append current close values before any decisions for this batch."""
        for bar in bars:
            symbol = bar["symbol"]
            if symbol not in self.closes:
                continue
            raw = int(bar["c"])
            scale = int(self.symbol_info[symbol]["price_scale"])
            self.closes[symbol].append((raw, raw / (10 ** scale)))

    def target_weights(self):
        """Compute dip-ranked weights from close values known at this batch."""
        ranked = []
        for order, symbol in enumerate(self.symbols):
            history = self.closes[symbol]
            if len(history) < LOOKBACK + 1:
                return None
            latest = history[-1][1]
            earlier = history[-(LOOKBACK + 1)][1]
            if latest <= 0 or earlier <= 0:
                score = float("-inf")
            else:
                score = -math.log(latest / earlier)
            ranked.append((score, order, symbol))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        kept = [item for item in ranked[:TOP_K] if item[0] > MIN_DIP]
        weights = {symbol: 0.0 for symbol in self.symbols}
        if not kept:
            return weights

        each = min(TOTAL_WEIGHT / len(kept), MAX_ASSET_WEIGHT)
        for _, _, symbol in kept:
            weights[symbol] = each
        total = sum(weights.values())
        if total > 0.95:
            factor = 0.95 / total
            weights = {symbol: weight * factor for symbol, weight in weights.items()}
        return weights

    def position_values(self, account):
        positions = {item["symbol"]: int(item["qty"]) for item in account.get("positions", [])}
        values = {}
        for symbol in self.symbols:
            qty = positions.get(symbol, 0)
            history = self.closes[symbol]
            if qty <= 0 or not history:
                values[symbol] = 0
                continue
            price_raw = history[-1][0]
            price_scale = int(self.symbol_info[symbol]["price_scale"])
            qty_scale = int(self.symbol_info[symbol]["qty_scale"])
            denominator = 10 ** (qty_scale + price_scale)
            values[symbol] = qty * price_raw * (10 ** self.quote_scale) // denominator
        return positions, values

    def next_client_id(self):
        self.client_counter += 1
        return "washout-{}".format(self.client_counter)

    def make_orders(self, seq, account):
        if seq < self.warmup_bars or seq % REBALANCE_EVERY != 0:
            return []
        weights = self.target_weights()
        if weights is None:
            return []

        equity = int(account["equity_quote_units"])
        cash = int(account["cash_quote_units"])
        positions, values = self.position_values(account)
        if equity <= 0:
            return []

        diffs = {
            symbol: int(weights[symbol] * equity) - values[symbol]
            for symbol in self.symbols
        }
        orders = []

        # Reduce positions first so cash proceeds never affect this batch's buy budget.
        for symbol in self.symbols:
            if len(orders) >= self.max_orders:
                break
            diff = diffs[symbol]
            held = positions.get(symbol, 0)
            if diff >= -TRADE_THRESHOLD * equity or held <= 0:
                continue
            if weights[symbol] == 0:
                qty = held
            else:
                price_raw = self.closes[symbol][-1][0]
                price_scale = int(self.symbol_info[symbol]["price_scale"])
                qty_scale = int(self.symbol_info[symbol]["qty_scale"])
                denominator = price_raw * (10 ** self.quote_scale)
                if denominator <= 0:
                    continue
                qty = min(held, (-diff) * (10 ** (qty_scale + price_scale)) // denominator)
            if qty <= 0:
                continue
            price_raw = self.closes[symbol][-1][0]
            price_scale = int(self.symbol_info[symbol]["price_scale"])
            qty_scale = int(self.symbol_info[symbol]["qty_scale"])
            notional = qty * price_raw * (10 ** self.quote_scale) // (10 ** (qty_scale + price_scale))
            if notional < self.min_notional:
                continue
            orders.append({
                "side": "sell",
                "client_id": self.next_client_id(),
                "symbol": symbol,
                "qty": str(qty),
                "max_slippage_bps": 10000,
            })

        remaining_cash = cash
        for symbol in self.symbols:
            if len(orders) >= self.max_orders:
                break
            diff = diffs[symbol]
            if diff <= TRADE_THRESHOLD * equity:
                continue
            notional = diff
            cap_value = int(0.245 * equity)
            notional = min(notional, cap_value - values[symbol])
            if notional < self.min_notional or notional > remaining_cash:
                continue
            orders.append({
                "side": "buy",
                "client_id": self.next_client_id(),
                "symbol": symbol,
                "notional_quote_units": str(notional),
                "max_slippage_bps": 10000,
            })
            remaining_cash -= notional
        return orders

    def handle_batch(self, message):
        seq = message["seq"]
        try:
            self.record_bars(message.get("bars", []))
            orders = self.make_orders(seq, message.get("account", {}))
        except Exception:
            orders = []
        return {"type": "reply", "seq": seq, "orders": orders}


def run_lines(source, destination):
    bot = None
    for line in source:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            kind = message.get("type")
            if kind == "hello":
                bot = WashoutBot(message)
            elif kind == "batch":
                if bot is None:
                    reply = {"type": "reply", "seq": message.get("seq"), "orders": []}
                else:
                    reply = bot.handle_batch(message)
                destination.write(json.dumps(reply, separators=(",", ":")) + "\n")
                destination.flush()
            elif kind == "done":
                return
        except Exception:
            # Malformed non-batch input cannot provide a reliable sequence to echo.
            continue


def main():
    run_lines(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
