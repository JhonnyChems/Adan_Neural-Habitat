"""
BENCHMARKS — SOL/USDT Estrategias Baseline
Evalúa tres estrategias clásicas sobre el mismo período eval que usa Adán.
No importa nada del cerebro ni de backtest.py — completamente independiente.

USO:
  python tools/benchmarks.py
  python tools/benchmarks.py --adan_pnl 13.36 --adan_trades 10 --adan_dd 0.56
"""
import json
import os
import sys
import argparse
import numpy as np

# ============================================================
#  CONFIGURACIÓN — Debe coincidir con backtest.py
# ============================================================
INITIAL_EQUITY    = 10_000.0
COMMISSION_RATE   = 0.001        # 0.1%
POSITION_SIZE_PCT = 0.08         # 8% del equity, igual que Adán
DATA_FILE         = os.path.join(os.path.dirname(__file__), "sol_usdt_180d.json")
SPLIT_RATIO       = 0.67         # Mismo split que backtest.py usa

# ============================================================
#  HELPERS
# ============================================================
def calculate_rsi(prices, period=14):
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices[-(period + 1):])
    gains  = deltas[deltas > 0].sum()
    losses = -deltas[deltas < 0].sum()
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def track_equity(equity, peak, min_eq, max_dd):
    """Actualiza pico, mínimo y drawdown máximo."""
    if equity > peak:
        peak = equity
    if equity < min_eq:
        min_eq = equity
    dd = (peak - equity) / peak * 100 if peak > 0 else 0.0
    if dd > max_dd:
        max_dd = dd
    return peak, min_eq, max_dd


# ============================================================
#  ESTRATEGIA 1 — BUY & HOLD
# ============================================================
def run_buy_and_hold(candles):
    """Compra 8% del equity en la primera vela y mantiene hasta el final."""
    equity   = INITIAL_EQUITY
    balance  = INITIAL_EQUITY
    position = 0.0
    entry_px = 0.0
    trades   = 0
    peak_eq  = INITIAL_EQUITY
    min_eq   = INITIAL_EQUITY
    max_dd   = 0.0

    for i, candle in enumerate(candles):
        c = candle[4]  # close

        # Compra en la primera vela
        if i == 0:
            trade_usd  = balance * POSITION_SIZE_PCT
            commission = trade_usd * COMMISSION_RATE
            qty        = trade_usd / c
            balance   -= (trade_usd + commission)
            position   = qty
            entry_px   = c
            trades     = 1

        # Equity mark-to-market
        equity = balance + position * c
        peak_eq, min_eq, max_dd = track_equity(equity, peak_eq, min_eq, max_dd)

    # Cerrar al final
    if position > 0:
        commission = position * candles[-1][4] * COMMISSION_RATE
        balance   += position * candles[-1][4] - commission
        position   = 0.0

    final_eq = balance
    return {
        "name":    "Buy & Hold",
        "equity":  final_eq,
        "pnl":     final_eq - INITIAL_EQUITY,
        "trades":  trades,
        "max_dd":  max_dd,
    }


# ============================================================
#  ESTRATEGIA 2 — RSI SIMPLE
# ============================================================
def run_rsi_simple(candles, rsi_period=14, oversold=30, overbought=70):
    """
    RSI < 30 → abrir LONG (si flat) o cerrar SHORT
    RSI > 70 → cerrar LONG (si long) o abrir SHORT (si flat)
    """
    balance  = INITIAL_EQUITY
    position = 0.0   # >0 long, <0 short
    entry_px = 0.0
    trades   = 0
    wins = losses = 0
    peak_eq = INITIAL_EQUITY
    min_eq  = INITIAL_EQUITY
    max_dd  = 0.0
    price_hist = []

    for candle in candles:
        c = candle[4]
        price_hist.append(c)

        # Equity MTM
        if position > 0:
            equity = balance + position * c
        elif position < 0:
            equity = balance - abs(position) * c + abs(position) * entry_px * 2  # simplificado
            equity = balance + (entry_px - c) * abs(position)
        else:
            equity = balance
        peak_eq, min_eq, max_dd = track_equity(equity, peak_eq, min_eq, max_dd)

        if len(price_hist) < rsi_period + 1:
            continue

        rsi = calculate_rsi(price_hist, rsi_period)

        # Señales
        if rsi < oversold:
            if position < 0:
                # Cerrar SHORT
                pnl        = (entry_px - c) * abs(position)
                commission = abs(position) * c * COMMISSION_RATE
                balance   += pnl - commission
                position   = 0.0
                trades    += 1
                if pnl > 0: wins += 1
                else:        losses += 1

            if position == 0:
                # Abrir LONG
                trade_usd  = balance * POSITION_SIZE_PCT
                commission = trade_usd * COMMISSION_RATE
                qty        = trade_usd / c
                balance   -= (trade_usd + commission)
                position   = qty
                entry_px   = c

        elif rsi > overbought:
            if position > 0:
                # Cerrar LONG
                pnl        = (c - entry_px) * position
                commission = position * c * COMMISSION_RATE
                balance   += position * c - commission
                position   = 0.0
                trades    += 1
                if pnl > 0: wins += 1
                else:        losses += 1

            if position == 0:
                # Abrir SHORT — solo pagamos comisión, no movemos balance
                commission = balance * POSITION_SIZE_PCT * COMMISSION_RATE
                balance   -= commission
                position   = -(balance * POSITION_SIZE_PCT) / c
                entry_px   = c

    # Cerrar posición abierta al final
    last_c = candles[-1][4]
    if position > 0:
        commission = position * last_c * COMMISSION_RATE
        balance   += position * last_c - commission
        position   = 0.0
        trades    += 1
    elif position < 0:
        commission = abs(position) * last_c * COMMISSION_RATE
        pnl        = (entry_px - last_c) * abs(position)
        balance   += pnl - commission
        position   = 0.0
        trades    += 1

    return {
        "name":    "RSI Simple",
        "equity":  balance,
        "pnl":     balance - INITIAL_EQUITY,
        "trades":  trades,
        "max_dd":  max_dd,
    }


# ============================================================
#  ESTRATEGIA 3 — MA CROSSOVER
# ============================================================
def run_ma_crossover(candles, fast=20, slow=50):
    """
    MA20 cruza arriba MA50  → abrir LONG (o cerrar SHORT y abrir LONG)
    MA20 cruza abajo MA50   → abrir SHORT (o cerrar LONG y abrir SHORT)
    """
    balance    = INITIAL_EQUITY
    position   = 0.0   # >0 long, <0 short
    entry_px   = 0.0
    trades     = 0
    wins = losses = 0
    peak_eq    = INITIAL_EQUITY
    min_eq     = INITIAL_EQUITY
    max_dd     = 0.0
    price_hist = []
    prev_fast  = None
    prev_slow  = None

    for candle in candles:
        c = candle[4]
        price_hist.append(c)

        # Equity MTM
        if position > 0:
            equity = balance + position * c
        elif position < 0:
            equity = balance + (entry_px - c) * abs(position)
        else:
            equity = balance
        peak_eq, min_eq, max_dd = track_equity(equity, peak_eq, min_eq, max_dd)

        if len(price_hist) < slow:
            continue

        ma_fast = float(np.mean(price_hist[-fast:]))
        ma_slow = float(np.mean(price_hist[-slow:]))

        # Detectar cruce
        cross_up   = (prev_fast is not None) and (prev_fast <= prev_slow) and (ma_fast > ma_slow)
        cross_down = (prev_fast is not None) and (prev_fast >= prev_slow) and (ma_fast < ma_slow)

        if cross_up:
            # Cerrar SHORT si hay
            if position < 0:
                pnl        = (entry_px - c) * abs(position)
                commission = abs(position) * c * COMMISSION_RATE
                balance   += pnl - commission
                position   = 0.0
                trades    += 1
                if pnl > 0: wins += 1
                else:        losses += 1

            # Abrir LONG
            if position == 0:
                trade_usd  = balance * POSITION_SIZE_PCT
                commission = trade_usd * COMMISSION_RATE
                qty        = trade_usd / c
                balance   -= (trade_usd + commission)
                position   = qty
                entry_px   = c

        elif cross_down:
            # Cerrar LONG si hay
            if position > 0:
                pnl        = (c - entry_px) * position
                commission = position * c * COMMISSION_RATE
                balance   += position * c - commission
                position   = 0.0
                trades    += 1
                if pnl > 0: wins += 1
                else:        losses += 1

            # Abrir SHORT — solo pagamos comisión, no movemos balance
            if position == 0:
                commission = balance * POSITION_SIZE_PCT * COMMISSION_RATE
                balance   -= commission
                position   = -(balance * POSITION_SIZE_PCT) / c
                entry_px   = c

        prev_fast = ma_fast
        prev_slow = ma_slow

    # Cerrar posición abierta al final
    last_c = candles[-1][4]
    if position > 0:
        commission = position * last_c * COMMISSION_RATE
        balance   += position * last_c - commission
        trades    += 1
    elif position < 0:
        commission = abs(position) * last_c * COMMISSION_RATE
        pnl        = (entry_px - last_c) * abs(position)
        balance   += pnl - commission
        trades    += 1

    return {
        "name":    "MA Crossover",
        "equity":  balance,
        "pnl":     balance - INITIAL_EQUITY,
        "trades":  trades,
        "max_dd":  max_dd,
    }


# ============================================================
#  MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Benchmarks SOL/USDT — Estrategias Baseline")
    parser.add_argument("--adan_pnl",    type=float, default=13.36,  help="PnL neto de Adán en eval")
    parser.add_argument("--adan_trades", type=int,   default=10,     help="Trades de Adán en eval")
    parser.add_argument("--adan_dd",     type=float, default=0.56,   help="DD máximo de Adán en eval (%)")
    args = parser.parse_args()

    # --- Cargar datos ---
    if not os.path.exists(DATA_FILE):
        print(f"[ERROR] No se encontró {DATA_FILE}")
        print("        Ejecuta primero backtest.py para descargar los datos.")
        sys.exit(1)

    with open(DATA_FILE, "r") as f:
        all_candles = json.load(f)

    total = len(all_candles)
    split_idx = int(total * SPLIT_RATIO)
    eval_candles = all_candles[split_idx:]
    n_eval = len(eval_candles)

    start_px = eval_candles[0][4]
    end_px   = eval_candles[-1][4]
    mkt_chg  = (end_px - start_px) / start_px * 100

    print(f"\n  Cargando dataset: {total:,} velas totales")
    print(f"  Split: {split_idx:,} train | {n_eval:,} eval  (índice {split_idx})")
    print(f"  Corriendo benchmarks...\n")

    # --- Correr estrategias ---
    bh  = run_buy_and_hold(eval_candles)
    rsi = run_rsi_simple(eval_candles)
    ma  = run_ma_crossover(eval_candles)

    adan = {
        "name":   "🧠 ADÁN (referencia)",
        "pnl":    args.adan_pnl,
        "trades": args.adan_trades,
        "max_dd": args.adan_dd,
    }

    # --- Comparaciones ---
    def vs(adan_pnl, other_pnl):
        diff = adan_pnl - other_pnl
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:+.2f}"

    # --- Output ---
    W = 80
    print("=" * W)
    print(f"   📊 BENCHMARKS — SOL/USDT PERÍODO EVAL (días 61-90)")
    print(f"   Período: {n_eval:,} velas | Capital inicial: ${INITIAL_EQUITY:,.0f}")
    print("=" * W)
    print()
    print(f"   Precio inicio eval: ${start_px:.2f} → Precio final eval: ${end_px:.2f}")
    print(f"   Cambio mercado:     {mkt_chg:+.1f}%")
    print()
    print(f"   {'─' * 61}")
    print(f"   {'Estrategia':<25} {'PnL Neto':>12} {'Trades':>8} {'DD máx':>8}")
    print(f"   {'─' * 61}")

    for r in [bh, rsi, ma]:
        sign = "+" if r["pnl"] >= 0 else ""
        print(
            f"   {r['name']:<25} "
            f"${sign}{r['pnl']:>10.2f} "
            f"{r['trades']:>8} "
            f"{r['max_dd']:>7.1f}%"
        )

    print(f"   {'─' * 61}")
    sign_a = "+" if adan["pnl"] >= 0 else ""
    print(
        f"   {adan['name']:<25} "
        f"${sign_a}{adan['pnl']:>10.2f} "
        f"{adan['trades']:>8} "
        f"{adan['max_dd']:>7.2f}%"
    )
    print(f"   {'─' * 61}")
    print()

    # Comparaciones
    def fmt_vs(adan_pnl, other_pnl):
        diff = adan_pnl - other_pnl
        if diff >= 0:
            return f"\033[92m+${diff:.2f} mejor\033[0m"
        else:
            return f"\033[91m-${abs(diff):.2f} peor\033[0m"

    print(f"   Adán vs Buy & Hold:    {fmt_vs(adan['pnl'], bh['pnl'])}")
    print(f"   Adán vs RSI Simple:    {fmt_vs(adan['pnl'], rsi['pnl'])}")
    print(f"   Adán vs MA Crossover:  {fmt_vs(adan['pnl'], ma['pnl'])}")
    print()
    print("=" * W)


if __name__ == "__main__":
    main()
