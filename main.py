# Paper-trades momentum entries with staged buys and stop, trailing, and time-based exits.
"""Deterministic paper-trading strategy for the pumpfun replay harness."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

WINDOW = 60
MIN_AGE = 320
MIN_NET_SOL = 2.6
MIN_BUYS = 11
MIN_BUYERS = 10
MIN_UP = 0.10
MAX_UP = 0.65
MIN_RQ_SOL = 8.0
MAX_RQ_SOL = 48.0
STAKE_SOL = 0.12
INITIAL_SOL = 0.08
ADD_SOL = 0.02
STOP = 0.04
TRAIL = 0.25
TRAIL_ARM = 0.11
TP = 0.42
MAX_HOLD = 480
COOLDOWN = 900
MAX_ENTRIES_PER_COIN = 1
BUY_SLIPPAGE_BPS = 1500
SELL_SLIPPAGE_BPS = 10000
LAMPORTS = 1_000_000_000

# The harness preserves module globals across batches; these containers also
# give all tie breaks a stable, explicit order.
_tapes = {}
_creates = {}
_held = {}
_entries = {}
_last_exit = {}
_selling = set()
_entered = set()
_probes = set()
_first_slot = None


def _window(mint, slot):
    cutoff = slot - WINDOW
    tape = _tapes.get(mint, [])
    return [trade for trade in tape if trade[0] >= cutoff]


def _metrics(tape):
    buys = [t for t in tape if t[1]]
    buy_users = {t[3] for t in buys}
    net = sum(t[2] if t[1] else -t[2] for t in tape)
    up = 0.0
    if tape and tape[0][4] > 0:
        up = tape[-1][4] / tape[0][4] - 1.0
    return len(buys), len(buy_users), net, up


def _curve_price(curve):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def _liquidation_value(curve, token_amount):
    denominator = curve.virtual_token_reserves + token_amount
    if denominator <= 0:
        return 0
    return int(curve.virtual_quote_reserves * token_amount / denominator * 0.9875)


def on_batch(state, batch):
    global _first_slot
    if _first_slot is None:
        _first_slot = state.slot

    orders = []
    for fill in batch.get("fills", []):
        if fill.get("side") == "sell" and fill.get("status") in ("filled", "rejected"):
            _selling.discard(fill.get("mint"))

    touched = []
    touched_set = set()
    for event in batch.get("events", []):
        kind = event.get("event")
        mint = event.get("mint")
        if kind == "CreateEvent":
            _creates[mint] = event.get("slot", state.slot)
        elif kind == "TradeEvent":
            if mint not in touched_set:
                touched_set.add(mint)
                touched.append(mint)
            quote = int(event.get("sol_amount", 0)) / LAMPORTS
            is_buy = bool(event.get("is_buy", False))
            vt = int(event.get("virtual_token_reserves", 0))
            vq = int(event.get("virtual_quote_reserves", 0))
            price = vq / vt if vt > 0 else 0.0
            tape = _tapes.setdefault(mint, [])
            tape.append((event.get("slot", state.slot), is_buy, quote,
                         event.get("user", ""), price))
            if len(tape) > 600:
                del tape[:len(tape) - 400]

    max_orders = int(state.hello["caps"]["max_orders_per_batch"])
    max_positions = int(state.hello["caps"]["max_open_positions"])
    free_cash = state.free_cash_lamports()

    for mint in list(state.positions.keys()):
        holding = state.positions[mint]
        if any(p.order.get("mint") == mint for p in state.pending.values()) or mint in _selling:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete or holding.cost_lamports <= 0:
            continue
        ratio = _liquidation_value(curve, holding.token_amount) / holding.cost_lamports
        record = _held.setdefault(mint, {"entry": state.slot, "peak": 1.0})
        record["peak"] = max(record["peak"], ratio)
        age = state.slot - record["entry"]
        should_sell = (ratio <= 1.0 - STOP or ratio >= 1.0 + TP or
                       (record["peak"] >= 1.0 + TRAIL_ARM and
                        ratio <= record["peak"] * (1.0 - TRAIL)) or
                       age >= MAX_HOLD or (mint in _probes and age >= 120))
        if should_sell:
            if len(orders) >= max_orders:
                continue
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            _selling.add(mint)
            _last_exit[mint] = state.slot
            _held.pop(mint, None)
            continue
        cost_sol = holding.cost_lamports / LAMPORTS
        amount = min(int(ADD_SOL * LAMPORTS), state.max_buy_lamports(mint),
                     max(0, int((STAKE_SOL - cost_sol) * LAMPORTS)))
        tape = _window(mint, state.slot)
        _, _, net, _ = _metrics(tape)
        if (cost_sol < STAKE_SOL and age >= 4 and amount >= int(0.01 * LAMPORTS)
                and net >= 0.25 and ratio >= 0.98
                and free_cash >= amount + state.tx_fee_lamports()
                and state.committed_position_count() <= max_positions
                and len(orders) < max_orders):
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            free_cash -= amount + state.tx_fee_lamports()

    for mint in list(_held.keys()):
        if mint not in state.positions and not any(
                p.order.get("mint") == mint for p in state.pending.values()):
            _held.pop(mint, None)

    def available(mint):
        return (mint not in state.positions and mint not in _held and
                not any(p.order.get("mint") == mint for p in state.pending.values()) and
                mint not in _selling and _entries.get(mint, 0) < MAX_ENTRIES_PER_COIN and
                state.slot - _last_exit.get(mint, -10**12) >= COOLDOWN)

    committed = state.committed_position_count()
    new_buys = 0
    candidates = []
    for mint in touched:
        if not available(mint):
            continue
        curve = state.curves.get(mint)
        created = _creates.get(mint)
        if (curve is None or curve.complete or created is None or
                state.slot - created < MIN_AGE):
            continue
        rq = curve.real_quote_reserves / LAMPORTS
        if not MIN_RQ_SOL <= rq <= MAX_RQ_SOL:
            continue
        tape = _window(mint, state.slot)
        buys, buyers, net, up = _metrics(tape)
        if (buys >= MIN_BUYS and buyers >= MIN_BUYERS and net >= MIN_NET_SOL and
                MIN_UP <= up <= MAX_UP and tape and tape[-1][1]):
            score = net * (1.0 + min(up, 0.4)) + 0.05 * buyers
            candidates.append((score, mint, net))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    for _, mint, _ in candidates:
        if committed + new_buys >= max_positions or len(orders) >= max_orders:
            break
        amount = min(int(INITIAL_SOL * LAMPORTS), state.max_buy_lamports(mint))
        if amount < int(0.02 * LAMPORTS) or free_cash < amount + state.tx_fee_lamports():
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free_cash -= amount + state.tx_fee_lamports()
        new_buys += 1
        _held[mint] = {"entry": state.slot, "peak": 1.0}
        _entries[mint] = _entries.get(mint, 0) + 1
        _entered.add(mint)

    elapsed = state.slot - _first_slot
    want = 0 if elapsed <= 2400 else min(24, int(24 * elapsed / 42000) + 1)
    if (len(_entered) < want and committed + new_buys < max_positions and
            len(orders) < max_orders):
        probes = []
        for mint in touched:
            if not available(mint):
                continue
            curve = state.curves.get(mint)
            created = _creates.get(mint)
            if (curve is None or curve.complete or created is None or
                    state.slot - created < MIN_AGE):
                continue
            rq = curve.real_quote_reserves / LAMPORTS
            if not 4.0 <= rq <= 70.0:
                continue
            tape = _window(mint, state.slot)
            buys, _, net, _ = _metrics(tape)
            if buys >= 4 and net >= -0.25:
                probes.append((net, mint))
        probes.sort(key=lambda item: (-item[0], item[1]))
        if probes:
            _, mint = probes[0]
            amount = min(int(0.04 * LAMPORTS), state.max_buy_lamports(mint))
            if amount >= int(0.025 * LAMPORTS) and free_cash >= amount + state.tx_fee_lamports():
                orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                               "max_slippage_bps": BUY_SLIPPAGE_BPS})
                _probes.add(mint)
                _held[mint] = {"entry": state.slot, "peak": 1.0}
                _entries[mint] = _entries.get(mint, 0) + 1
                _entered.add(mint)

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
