"""
REPRODUCIBILITY TEST — 5 runs idénticos de Adán
Automatiza: copia base → backtest → parse → benchmarks → tabla final

USO:
  python tools/reproducibility_test.py
  python tools/reproducibility_test.py --runs 3

REQUISITO:
  cerebro_vivo.sqlite debe existir en la raíz del proyecto.
  El script crea cerebro_base_experimento.sqlite como snapshot inicial.
"""
import subprocess
import shutil
import re
import sys
import os
import time
import argparse

# ============================================================
#  PATHS
# ============================================================
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CEREBRO     = os.path.join(ROOT, "cerebro_vivo.sqlite")
BASE_COPY   = os.path.join(ROOT, "cerebro_base_experimento.sqlite")
BACKTEST    = os.path.join(ROOT, "tools", "backtest.py")
BENCHMARKS  = os.path.join(ROOT, "tools", "benchmarks.py")

# ============================================================
#  PARSERS
# ============================================================
def parse_backtest_output(text):
    """
    Extrae Net PnL, Trades, DD y WR de la línea de Época EVAL en el reporte final.
    Busca: 🟢 Época N (EVAL ): Eq=$... Net=$+XX.XX | T:XX WR:XX% | DD:X.X% ...
    """
    # Línea del reporte final para la época EVAL
    match = re.search(
        r"poca\s+\d+\s+\(EVAL\s*\).*?Net=\$([+-]?\d+\.\d+).*?T:(\d+)\s+WR:(\d+)%.*?DD:([\d.]+)%",
        text
    )
    if match:
        return {
            "pnl":    float(match.group(1)),
            "trades": int(match.group(2)),
            "wr":     int(match.group(3)),
            "dd":     float(match.group(4)),
        }

    # Fallback: busca en el bloque RESULTADO ÉPOCA X (EVAL)
    match2 = re.search(
        r"RESULTADO.*?EVAL.*?Net:\s*\$([+-]?\d+\.\d+).*?Trades:\s*(\d+).*?WR:([\d.]+)%.*?DD:\s*([\d.]+)%",
        text, re.DOTALL
    )
    if match2:
        return {
            "pnl":    float(match2.group(1)),
            "trades": int(match2.group(2)),
            "wr":     float(match2.group(3)),
            "dd":     float(match2.group(4)),
        }

    return None


def parse_benchmark_output(text):
    """
    Extrae PnL de Buy&Hold, RSI Simple y MA Crossover.
    Busca líneas del formato:  Buy & Hold          $+XXX.XX      1      X.X%
    """
    results = {}
    patterns = {
        "bh":  r"Buy\s*[&y]\s*Hold\s+\$\s*([+-]?\s*\d+\.\d+)",
        "rsi": r"RSI\s+Simple\s+\$\s*([+-]?\s*\d+\.\d+)",
        "ma":  r"MA\s+Crossover\s+\$\s*([+-]?\s*\d+\.\d+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        results[key] = float(m.group(1).replace(" ", "")) if m else None
    return results


def fmt_vs(adan_pnl, other_pnl):
    """Formatea la comparación Adán vs baseline."""
    if other_pnl is None:
        return "N/A"
    diff = adan_pnl - other_pnl
    sign = "+" if diff >= 0 else ""
    return f"{sign}${diff:.2f}"


# ============================================================
#  MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Reproducibility Test — 5 runs idénticos de Adán")
    parser.add_argument("--runs", type=int, default=5, help="Número de runs (default: 5)")
    parser.add_argument("--epochs", type=int, default=10, help="Épocas por backtest run (default: 10)")
    args = parser.parse_args()

    N_RUNS = args.runs

    # --- Verificaciones iniciales ---
    if not os.path.exists(CEREBRO):
        print(f"[ERROR] No se encontró: {CEREBRO}")
        sys.exit(1)
    if not os.path.exists(BACKTEST):
        print(f"[ERROR] No se encontró: {BACKTEST}")
        sys.exit(1)
    if not os.path.exists(BENCHMARKS):
        print(f"[ERROR] No se encontró: {BENCHMARKS}")
        sys.exit(1)

    print("=" * 72)
    print("  🧪 REPRODUCIBILITY TEST — ADÁN × SOL/USDT")
    print(f"  {N_RUNS} runs idénticos | {args.epochs} épocas cada uno")
    print("=" * 72)

    # --- Crear snapshot base ---
    print(f"\n[→] Creando snapshot base: cerebro_base_experimento.sqlite")
    shutil.copy2(CEREBRO, BASE_COPY)
    print(f"[✓] Base creada ({os.path.getsize(BASE_COPY) / 1024 / 1024:.1f} MB)")

    records = []

    for run_i in range(1, N_RUNS + 1):
        print(f"\n{'─' * 72}")
        print(f"  RUN {run_i}/{N_RUNS}")
        print(f"{'─' * 72}")

        # 1. Restaurar cerebro base
        print(f"  [→] Restaurando cerebro base...")
        shutil.copy2(BASE_COPY, CEREBRO)
        print(f"  [✓] cerebro_vivo.sqlite restaurado")

        # 2. Ejecutar backtest
        bt_log = os.path.join(ROOT, "tools", f"bt_run_{run_i}.log")
        print(f"  [→] Ejecutando backtest.py --epochs {args.epochs} ...")
        print(f"      (log en tiempo real: tools/bt_run_{run_i}.log)")
        t0 = time.time()
        bt_env = os.environ.copy()
        bt_env["PYTHONIOENCODING"] = "utf-8"
        bt_env["PYTHONUNBUFFERED"] = "1"
        try:
            with open(bt_log, "w", encoding="utf-8") as log_f:
                bt_result = subprocess.run(
                    [sys.executable, BACKTEST, "--epochs", str(args.epochs)],
                    stdout=log_f,
                    stderr=log_f,
                    env=bt_env,
                    cwd=ROOT,
                    timeout=3600  # 1 hora max por run (~55 min esperado)
                )
        except subprocess.TimeoutExpired:
            print(f"  [✗] backtest.py TIMEOUT — superó 10 minutos. Abortando run.")
            records.append(None)
            continue
        bt_elapsed = time.time() - t0
        with open(bt_log, "r", encoding="utf-8", errors="replace") as f:
            bt_text = f.read()

        if bt_result.returncode != 0:
            print(f"  [✗] backtest.py terminó con error (código {bt_result.returncode})")
            print("      Últimas líneas:")
            for line in bt_text.strip().split("\n")[-10:]:
                print(f"      {line}")
            records.append(None)
            continue

        print(f"  [✓] Backtest completado en {bt_elapsed:.0f}s")

        # 3. Parsear resultado eval
        eval_data = parse_backtest_output(bt_text)
        if eval_data is None:
            print("  [✗] No se pudo parsear el resultado EVAL del backtest.")
            print("      Output recibido (últimas 20 líneas):")
            for line in bt_text.strip().split("\n")[-20:]:
                print(f"      {line}")
            records.append(None)
            continue

        print(f"  [📊] Eval → PnL: ${eval_data['pnl']:+.2f} | T:{eval_data['trades']} | DD:{eval_data['dd']:.2f}%")

        # 4. Ejecutar benchmarks
        bm_log = os.path.join(ROOT, "tools", f"bm_run_{run_i}.log")
        print(f"  [→] Ejecutando benchmarks.py ...")
        with open(bm_log, "w", encoding="utf-8") as log_f:
            bm_result = subprocess.run(
                [
                    sys.executable, BENCHMARKS,
                    "--adan_pnl",    str(eval_data["pnl"]),
                    "--adan_trades", str(eval_data["trades"]),
                    "--adan_dd",     str(eval_data["dd"]),
                ],
                stdout=log_f,
                stderr=log_f,
                env=bt_env,
                cwd=ROOT,
                timeout=60
            )
        with open(bm_log, "r", encoding="utf-8", errors="replace") as f:
            bm_text = f.read()

        if bm_result.returncode != 0:
            print(f"  [✗] benchmarks.py terminó con error")
            for line in bm_text.strip().split("\n")[-5:]:
                print(f"      {line}")
            bm_data = {"bh": None, "rsi": None, "ma": None}
        else:
            bm_data = parse_benchmark_output(bm_text)
            if None in (bm_data.get('bh'), bm_data.get('rsi'), bm_data.get('ma')):
                print(f"  [!] Benchmarks parseados parcialmente: {bm_data}")
            else:
                print(f"  [✓] Benchmarks: B&H ${bm_data['bh']:+.2f} | RSI ${bm_data['rsi']:+.2f} | MA ${bm_data['ma']:+.2f}")

        records.append({
            "run":    run_i,
            "pnl":    eval_data["pnl"],
            "trades": eval_data["trades"],
            "wr":     eval_data["wr"],
            "dd":     eval_data["dd"],
            "bh":     bm_data["bh"],
            "rsi":    bm_data["rsi"],
            "ma":     bm_data["ma"],
            "bt_raw": bt_text,
        })

    # ============================================================
    #  REPORTE FINAL
    # ============================================================
    print(f"\n{'=' * 72}")
    print(f"  📊 RESULTADOS — {N_RUNS} RUNS IDÉNTICOS")
    print(f"{'=' * 72}\n")

    header = f"  {'Run':<6} {'PnL Neto':>10} {'Trades':>7} {'WR':>5} {'DD':>7} {'vs B&H':>10} {'vs RSI':>10} {'vs MA':>10}"
    print(header)
    print(f"  {'─' * 68}")

    valid = [r for r in records if r is not None]
    for r in records:
        if r is None:
            print(f"  Run {records.index(r)+1:<3}  [ERROR — ver log arriba]")
            continue
        print(
            f"  Run {r['run']:<3}"
            f"  ${r['pnl']:>+8.2f}"
            f"  {r['trades']:>6}"
            f"  {r['wr']:>4}%"
            f"  {r['dd']:>5.2f}%"
            f"  {fmt_vs(r['pnl'], r['bh']):>10}"
            f"  {fmt_vs(r['pnl'], r['rsi']):>10}"
            f"  {fmt_vs(r['pnl'], r['ma']):>10}"
        )

    if len(valid) >= 2:
        print(f"  {'─' * 68}")
        pnls   = [r["pnl"]    for r in valid]
        trades = [r["trades"] for r in valid]
        dds    = [r["dd"]     for r in valid]
        import statistics
        print(f"  {'Media':<6}  ${statistics.mean(pnls):>+8.2f}  {statistics.mean(trades):>6.1f}       {statistics.mean(dds):>5.2f}%")
        print(f"  {'StdDev':<6}  ${statistics.stdev(pnls):>8.2f}  {statistics.stdev(trades):>6.1f}       {statistics.stdev(dds):>5.2f}%")

        # Veredicto de reproducibilidad
        pnl_range = max(pnls) - min(pnls)
        print(f"\n  Rango PnL ({N_RUNS} runs): ${min(pnls):+.2f} → ${max(pnls):+.2f}  (spread: ${pnl_range:.2f})")

        if pnl_range < 50:
            print(f"  ✅ ALTA REPRODUCIBILIDAD — spread < $50")
        elif pnl_range < 150:
            print(f"  ⚠️  REPRODUCIBILIDAD MEDIA — spread ${pnl_range:.2f}")
        else:
            print(f"  🔴 BAJA REPRODUCIBILIDAD — spread ${pnl_range:.2f} indica varianza alta")

        wins_count = sum(1 for r in valid if r["pnl"] > 0)
        print(f"  Runs rentables: {wins_count}/{len(valid)}")

    print(f"\n{'=' * 72}")

    # --- Guardar reporte en archivo ---
    report_path = os.path.join(ROOT, "tools", "reproducibility_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"REPRODUCIBILITY TEST — {N_RUNS} RUNS\n")
        f.write("=" * 72 + "\n")
        for r in valid:
            f.write(
                f"Run {r['run']}: PnL=${r['pnl']:+.2f} | T:{r['trades']} | WR:{r['wr']}% | DD:{r['dd']:.2f}% "
                f"| vs B&H:{fmt_vs(r['pnl'], r['bh'])} | vs RSI:{fmt_vs(r['pnl'], r['rsi'])} | vs MA:{fmt_vs(r['pnl'], r['ma'])}\n"
            )
    print(f"  [✓] Reporte guardado en: {report_path}\n")


if __name__ == "__main__":
    main()
