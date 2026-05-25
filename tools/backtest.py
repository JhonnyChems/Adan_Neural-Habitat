"""
SOMA-V BACKTESTING ENGINE v3.0 — CEREBRO INTEGRADO
El cerebro corre DENTRO del backtest: sin UDP, sin sleeps.
3 épocas completas en ~10 min en vez de ~2 horas.

USO:
  python tools/backtest.py                     (3 épocas)
  python tools/backtest.py --epochs 5          (5 épocas)
  python tools/backtest.py --steps 8           (8 pasos de SNN por vela)
"""
import time
import os
import sys
import json
import argparse
import numpy as np
import urllib.request

try:
    from dotenv import load_dotenv
    # Cargar .env desde el directorio padre (raíz del proyecto)
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
    load_dotenv(env_path)
except ImportError:
    pass

def detect_market_regime(price_history, current_price, rsi, epoch_num):
    """Llama a Claude API para detectar régimen de mercado."""
    if len(price_history) < 50:
        return {"regime": "neutral", "confidence": 0.5}
    
    # Calcular contexto
    ma20 = np.mean(price_history[-20:])
    ma50 = np.mean(price_history[-50:])
    price_change_5d = ((current_price - price_history[-100]) / price_history[-100]) * 100 if len(price_history) >= 100 else 0
    price_change_1d = ((current_price - price_history[-20]) / price_history[-20]) * 100
    
    prompt = f"""Analiza este contexto de mercado SOL/USDT y determina el régimen actual.

Datos:
- Precio actual: ${current_price:.2f}
- MA20: ${ma20:.2f} | Precio {'SOBRE' if current_price > ma20 else 'BAJO'} MA20
- MA50: ${ma50:.2f} | Precio {'SOBRE' if current_price > ma50 else 'BAJO'} MA50
- Cambio últimas 20 velas: {price_change_1d:+.2f}%
- Cambio últimas 100 velas: {price_change_5d:+.2f}%
- RSI: {rsi:.1f}

Responde ÚNICAMENTE con JSON válido, sin texto adicional:
{{"regime": "bullish|bearish|neutral", "confidence": 0.0-1.0, "reasoning": "una frase corta"}}"""

    try:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip(' \t\n\r"\'')
        data = json.dumps({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 150,
            "messages": [{"role": "user", "content": prompt}]
        }).encode('utf-8')
        
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01"
            }
        )
        
        with urllib.request.urlopen(req, timeout=10) as response:
            result = json.loads(response.read().decode('utf-8'))
            text = result["content"][0]["text"].strip()
            # Limpiar posibles backticks
            text = text.replace("```json", "").replace("```", "").strip()
            regime_data = json.loads(text)
            return regime_data
            
    except Exception as e:
        error_detail = ""
        if hasattr(e, 'read'):
            error_detail = e.read().decode('utf-8')
        print(f"  [LLM] Error: {e} | Key length: {len(api_key)} | Detail: {error_detail}")
        return {"regime": "neutral", "confidence": 0.5, "reasoning": "fallback"}

# Ensure neuromorph_hpc.py is importable from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import ccxt
except ImportError:
    print("[!] Instalando ccxt..."); os.system("pip install ccxt"); import ccxt

from neuromorph_hpc import TensorBrain

# ============================================================
#  CONFIGURACIÓN
# ============================================================
SYMBOL = "SOL/USDT"
TIMEFRAME = "5m"
DAYS = 180
COMMISSION_RATE = 0.001      # 0.1%
TRADE_PENALTY = 0.3          # Dolor fijo por operar
FEES_MULTIPLIER = 1.2        # Sobrecastigo de comisiones
DRAWDOWN_PENALTY_RATE = 0.05 # Penalización por drawdown
SIGNAL_GATE = 0.08           # 8% diferencia mínima para operar
SNN_STEPS_PER_CANDLE = 5     # Pasos de simulación neural por vela
DATA_FILE = os.path.join(os.path.dirname(__file__), "sol_usdt_180d.json")

# Clusters de neuronas motoras (L2-OUTPUT)
CLUSTER_BUY  = set(f"L2-OUTPUT_N{i}" for i in range(1800, 1861))  # 61 neuronas
CLUSTER_SELL = set(f"L2-OUTPUT_N{i}" for i in range(1861, 1921))  # 60 neuronas
CLUSTER_HOLD = set(f"L2-OUTPUT_N{i}" for i in range(1921, 2001))  # 80 neuronas

# ============================================================
#  FUNCIONES AUXILIARES
# ============================================================
def calculate_rsi(prices, period=14):
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices[-period - 1:])
    gains = deltas[deltas > 0].sum()
    losses = -deltas[deltas < 0].sum()
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))

def calculate_volatility(prices, window=20):
    if len(prices) < window:
        return 0.01
    recent = prices[-window:]
    returns = np.diff(recent) / recent[:-1]
    return max(np.std(returns), 0.001)

def dynamic_cooldown(volatility):
    """Alta vol → 15 velas, Media → 30, Baja → 120."""
    if volatility > 0.005:
        return 15
    elif volatility > 0.002:
        return 30
    else:
        return 120

def compute_reward(pnl, commission, equity, peak_equity):
    """Reward = pnl - (fees × 1.2) - trade_penalty - drawdown_penalty"""
    fee_pain = commission * FEES_MULTIPLIER
    trade_pain = TRADE_PENALTY
    dd_pain = 0.0
    if peak_equity > 0 and equity < peak_equity:
        dd_pct = (peak_equity - equity) / peak_equity
        dd_pain = dd_pct * DRAWDOWN_PENALTY_RATE * 100
    raw = pnl - fee_pain - trade_pain - dd_pain
    return np.clip(raw * 0.05, -2.0, 2.0)

# ============================================================
#  DESCARGA DE DATOS
# ============================================================
def download_historical_data():
    if os.path.exists(DATA_FILE):
        print(f"[*] Caché encontrado: {DATA_FILE}")
        with open(DATA_FILE, "r") as f:
            candles = json.load(f)
        print(f"[*] {len(candles)} velas cargadas.")
        return candles

    print(f"[*] Descargando {DAYS} días de {SYMBOL}...")
    exchange = ccxt.binance({'enableRateLimit': True})
    since = exchange.milliseconds() - (DAYS * 24 * 60 * 60 * 1000)
    all_candles = []
    batch = 0
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, since=since, limit=1000)
            if not ohlcv:
                break
            all_candles.extend(ohlcv)
            since = ohlcv[-1][0] + 60000
            batch += 1
            print(f"   Batch {batch}: {len(all_candles)} velas...", end="\r")
            time.sleep(0.3)
        except Exception as e:
            print(f"\n[ERROR] {e}")
            time.sleep(5)
    print(f"\n[✓] {len(all_candles)} velas descargadas.")
    with open(DATA_FILE, "w") as f:
        json.dump(all_candles, f)
    return all_candles

# ============================================================
#  INYECCIÓN DIRECTA AL CEREBRO
# ============================================================
def inject_stimuli(brain, stimuli_list):
    """Inyecta corriente directamente en las neuronas sensoriales.
    Retorna los índices de las neuronas estimuladas (para active_indices)."""
    stimulated = []
    for stim in stimuli_list:
        idx = brain.id_to_index(stim["n"])
        if idx is not None:
            brain.v[idx] += stim["i"]
            stimulated.append(idx)
    return stimulated

def apply_dopamine(brain, reward_value, t_actual, learning_enabled):
    """Aplica modulación sináptica por dopamina directamente."""
    if not learning_enabled or abs(reward_value) < 0.01:
        return

    l2o_mask = (brain.lobulo_arr == 'L2-OUTPUT')
    recent_mask = (t_actual - brain.ultimo_disparo < 5.0) & l2o_mask
    recent_indices = np.where(recent_mask)[0]

    if len(recent_indices) > 0:
        target_mask = np.isin(brain.W.indices, recent_indices)
        exc_mask = (brain.W.data > 0) & target_mask
        delta = reward_value * 0.05
        brain.W.data[exc_mask] += delta
        brain.W.data[exc_mask] = np.clip(brain.W.data[exc_mask], 0.0, 10.0)

    brain.stdp_multiplier = np.clip(brain.stdp_multiplier + (reward_value * 0.01), 0.01, 2.0)

def read_motor_votes(brain, fired_indices):
    """Lee los votos BUY/SELL/HOLD de las neuronas motoras que dispararon."""
    buy = sell = hold = 0
    if len(fired_indices) > 0:
        for idx in fired_indices:
            nid = brain.ids[idx]
            if nid in CLUSTER_BUY:
                buy += 1
            elif nid in CLUSTER_SELL:
                sell += 1
            elif nid in CLUSTER_HOLD:
                hold += 1
    return buy, sell, hold

# ============================================================
#  INICIALIZACIÓN DEL CEREBRO
# ============================================================
def init_brain():
    """Inicializa el cerebro exactamente como live_brain.py."""
    brain = TensorBrain()
    brain.umbral_multiplier = 0.85
    brain.stdp_multiplier = 0.0
    brain.fuga[:] = 0.08
    brain.v[:] = 0.0

    # Vigilancia pasiva en sensores auditivos
    for i in range(11):
        idx = brain.id_to_index(f"MUNDO_N{i}")
        if idx is not None:
            brain.umbral[idx] = 0.4
            brain.fuga[idx] = 0.01

    # GABA asimétrico
    brain.gaba_arr = np.full(brain.N, 0.8, dtype=np.float32)
    brain.gaba_arr[brain.lobulo_arr == 'L2-OUTPUT'] = 1.5
    brain.gaba_multiplier = brain.gaba_arr

    # Silenciar neuronas no relevantes
    brain.silenced_mask = (brain.lobulo_arr == 'ALFA') | (brain.lobulo_arr == 'MUNDO_GEN')
    for i in range(11):
        idx = brain.id_to_index(f"MUNDO_N{i}")
        if idx is not None:
            brain.silenced_mask[idx] = False
            brain.umbral[idx] = 0.4
            brain.fuga[idx] = 0.01

    # Sensibilizar L2-OUTPUT
    l2out_mask = brain.lobulo_arr == 'L2-OUTPUT'
    brain.umbral[l2out_mask] = 0.2
    brain.fuga[l2out_mask] = 0.01

    # Sincronizar tiempos internos con t_sim=0.0
    brain.t_last[:] = 0.0
    brain.ultimo_disparo[:] = -1000.0

    print(f"[✓] Cerebro inicializado: {brain.N} neuronas, {brain.W.nnz} sinapsis")
    return brain

# ============================================================
#  MOTOR DE BACKTESTING (UNA ÉPOCA)
# ============================================================
def run_epoch(brain, candles, epoch_num, total_epochs, steps_per_candle, learning_enabled=True, llm_cache=None):
    if llm_cache is None:
        llm_cache = {}
    portfolio = {
        "balance_usd": 10000.0, "position_size": 0.0, "entry_price": 0.0,
        "total_commissions": 0.0, "total_trades": 0,
        "winning_trades": 0, "losing_trades": 0,
        "max_equity": 10000.0, "min_equity": 10000.0, "max_drawdown": 0.0,
        "equity_curve": [],
        "blocked_gate": 0, "blocked_cd": 0,
    }

    total_candles = len(candles)
    price_hist = []
    last_price = candles[0][4]
    last_trade_candle = -120
    start_time = time.time()
    t_sim = 0.0  # Tiempo simulado (determinístico)

    # Sincronizar tiempos del cerebro con t_sim
    brain.t_last[:] = 0.0
    brain.ultimo_disparo[:] = -1000.0

    S, A, D = 0.85, 0.05, 0.5  # Moduladores endocrinos base

    epoch_type = "EVAL" if epoch_num == total_epochs - 1 else "TRAIN"
    icon = "📊" if epoch_type == "EVAL" else "🧠"

    # En evaluación, congelar plasticidad
    if not learning_enabled:
        brain.stdp_multiplier = 0.0

    print(f"\n{'='*80}")
    print(f"  {icon} ÉPOCA {epoch_num + 1}/{total_epochs} — {epoch_type}")
    print(f"  Plasticidad: {'ACTIVA' if learning_enabled else 'CONGELADA'}")
    print(f"  Steps/vela: {steps_per_candle} | Gate: {SIGNAL_GATE*100:.0f}% | Cooldown: Dinámico")
    print(f"{'='*80}")

    # Acumuladores de votos (persisten entre steps de la misma vela)
    vote_buy = vote_sell = vote_hold = 0

    # Override de cooldown por régimen LLM (None = sin override)
    regime_cooldown_override = None

    for i, candle in enumerate(candles):
        ts, o, h, l, c, vol = candle

        # --- CONSTRUIR ESTÍMULOS ---
        delta_p = c - last_price
        stimuli = []
        if delta_p > 0:
            stimuli.append({"n": "MUNDO_N0", "i": min(100.0, abs(delta_p) * 50.0)})
        elif delta_p < 0:
            stimuli.append({"n": "MUNDO_N1", "i": min(100.0, abs(delta_p) * 50.0)})

        intra_vol = h - l
        if intra_vol > 0.5:
            stimuli.append({"n": "MUNDO_N2", "i": min(100.0, intra_vol * 30.0)})

        price_hist.append(c)
        if len(price_hist) > 50:
            price_hist.pop(0)

        rsi = calculate_rsi(price_hist, period=14)
        if rsi < 50:
            stimuli.append({"n": "MUNDO_N3", "i": (50 - rsi) * 2.0})
        elif rsi > 50:
            stimuli.append({"n": "MUNDO_N4", "i": (rsi - 50) * 2.0})

        # Estímulo de tendencia (MA20)
        if len(price_hist) >= 20:
            ma20 = np.mean(price_hist[-20:])
            if c > ma20:
                trend_strength = (c - ma20) / ma20 * 100
                stimuli.append({"n": "MUNDO_N5", "i": min(80.0, trend_strength * 20)})
            else:
                trend_strength = (ma20 - c) / ma20 * 100
                stimuli.append({"n": "MUNDO_N6", "i": min(80.0, trend_strength * 20)})

        # Estímulo de momentum (cambio en 5 velas)
        if len(price_hist) >= 5:
            momentum = (c - price_hist[-5]) / price_hist[-5] * 100
            if momentum > 0:
                stimuli.append({"n": "MUNDO_N7", "i": min(60.0, momentum * 15)})
            else:
                stimuli.append({"n": "MUNDO_N8", "i": min(60.0, abs(momentum) * 15)})

        stimuli.append({"n": "MUNDO_N10", "i": 30.0})

        last_price = c

        # --- DETECCIÓN DE RÉGIMEN (cada 500 velas) ---
        if i % 500 == 0 and len(price_hist) >= 50:
            if ts in llm_cache:
                regime_data = llm_cache[ts]
            else:
                regime_data = detect_market_regime(
                    price_hist, c, rsi, epoch_num
                )
                llm_cache[ts] = regime_data

            regime = regime_data.get("regime", "neutral")
            conf = regime_data.get("confidence", 0.5)
            reasoning = regime_data.get("reasoning", "")
            
            # Ajustar umbrales del cerebro según régimen
            if regime == "bullish" and conf > 0.6:
                brain.umbral_multiplier = 0.80          # antes: 0.75
                l2_buy_mask = np.isin(brain.ids, list(CLUSTER_BUY))
                l2_sell_mask = np.isin(brain.ids, list(CLUSTER_SELL))
                brain.umbral[l2_buy_mask] = 0.17        # antes: 0.15 — facilita BUY
                brain.umbral[l2_sell_mask] = 0.25       # antes: 0.35 — no bloquea SELL
                if conf > 0.75:
                    regime_cooldown_override = 30
                    if epoch_num == 0 or epoch_num == total_epochs - 1:
                        print(f"\n  [LLM 🟢] Régimen: BULLISH ({conf:.0%}) | {reasoning} | Cooldown → 30")
                elif epoch_num == 0 or epoch_num == total_epochs - 1:
                    print(f"\n  [LLM 🟢] Régimen: BULLISH ({conf:.0%}) | {reasoning}")
                
            elif regime == "bearish" and conf > 0.6:
                brain.umbral_multiplier = 0.80          # antes: 0.75
                l2_buy_mask = np.isin(brain.ids, list(CLUSTER_BUY))
                l2_sell_mask = np.isin(brain.ids, list(CLUSTER_SELL))
                brain.umbral[l2_buy_mask] = 0.25        # antes: 0.35 — no bloquea BUY
                brain.umbral[l2_sell_mask] = 0.17       # antes: 0.15 — facilita SELL
                if conf > 0.75:
                    regime_cooldown_override = 30
                    if epoch_num == 0 or epoch_num == total_epochs - 1:
                        print(f"\n  [LLM 🔴] Régimen: BEARISH ({conf:.0%}) | {reasoning} | Cooldown → 30")
                elif epoch_num == 0 or epoch_num == total_epochs - 1:
                    print(f"\n  [LLM 🔴] Régimen: BEARISH ({conf:.0%}) | {reasoning}")
                
            else:
                brain.umbral_multiplier = 0.85
                l2_mask = brain.lobulo_arr == 'L2-OUTPUT'
                brain.umbral[l2_mask] = 0.20            # sin cambio
                regime_cooldown_override = None         # limpiar override en neutral
                if epoch_num == 0 or epoch_num == total_epochs - 1:
                    print(f"\n  [LLM ⚪] Régimen: NEUTRAL ({conf:.0%}) | {reasoning}")

        # --- CORRER SNN N PASOS (SIN SLEEP, SIN UDP) ---
        vote_buy = vote_sell = vote_hold = 0
        for step in range(steps_per_candle):
            stim_indices = inject_stimuli(brain, stimuli)
            t_sim += 0.01  # 10ms simulados por step

            # Decaimiento de dopamina
            D = max(0.01, D * 0.95)

            # Construir active_indices: neuronas estimuladas + neuronas con voltaje
            v_active = np.where(brain.v > 0.01)[0]
            active = np.unique(np.concatenate([np.array(stim_indices, dtype=int), v_active]))
            fired, claridad, _, _ = brain.step(active, t_sim, S, A, D)

            # Contar votos
            b, s, hd = read_motor_votes(brain, fired)
            vote_buy += b
            vote_sell += s
            vote_hold += hd

            # Plasticidad dinámica
            if learning_enabled and claridad > 0.02:
                brain.stdp_multiplier = min(0.5, brain.stdp_multiplier + 0.0005)

        # --- CONSENSO NORMALIZADO ---
        norm_buy  = vote_buy  / 61.0
        norm_sell = vote_sell / 60.0
        norm_hold = vote_hold / 80.0
        total_norm = norm_buy + norm_sell + norm_hold

        if total_norm > 0:
            pct_buy  = norm_buy  / total_norm
            pct_sell = norm_sell / total_norm
        else:
            pct_buy = pct_sell = 0.0

        signal_strength = abs(pct_buy - pct_sell)
        has_signal = signal_strength >= SIGNAL_GATE

        if pct_buy > pct_sell:
            raw_intention = "BUY"
        elif pct_sell > pct_buy:
            raw_intention = "SELL"
        else:
            raw_intention = "HOLD"

        intention = raw_intention if has_signal else "HOLD"

        # --- EQUITY ---
        if portfolio["position_size"] > 0:
            mark = portfolio["position_size"] * c
        elif portfolio["position_size"] < 0:
            mark = portfolio["position_size"] * c
        else:
            mark = 0.0
        equity = portfolio["balance_usd"] + mark

        if equity > portfolio["max_equity"]:
            portfolio["max_equity"] = equity
        if equity < portfolio["min_equity"]:
            portfolio["min_equity"] = equity
        dd = (portfolio["max_equity"] - equity) / portfolio["max_equity"] * 100
        if dd > portfolio["max_drawdown"]:
            portfolio["max_drawdown"] = dd

        # PnL flotante
        floating_pnl = 0.0
        if portfolio["position_size"] > 0:
            floating_pnl = (c - portfolio["entry_price"]) * portfolio["position_size"]
        elif portfolio["position_size"] < 0:
            floating_pnl = (portfolio["entry_price"] - c) * abs(portfolio["position_size"])

        # --- STOP LOSS ---
        if portfolio["position_size"] != 0 and floating_pnl < -100.0:
            commission = abs(portfolio["position_size"]) * c * COMMISSION_RATE
            portfolio["total_commissions"] += commission
            if portfolio["position_size"] > 0:
                portfolio["balance_usd"] += portfolio["position_size"] * c - commission
            else:
                portfolio["balance_usd"] -= abs(portfolio["position_size"]) * c + commission
            portfolio["position_size"] = 0
            portfolio["total_trades"] += 1
            portfolio["losing_trades"] += 1
            last_trade_candle = i
            if learning_enabled:
                reward = compute_reward(-100.0, commission, equity, portfolio["max_equity"])
                apply_dopamine(brain, reward, t_sim, True)
                D = max(0.01, reward)

        # --- CIERRE FORZADO POR TIEMPO MÁXIMO (200 velas) ---
        MAX_VELAS_EN_POSICION = 200
        if portfolio["position_size"] != 0:
            velas_en_posicion = i - last_trade_candle
            if velas_en_posicion >= MAX_VELAS_EN_POSICION:
                commission = abs(portfolio["position_size"]) * c * COMMISSION_RATE
                portfolio["total_commissions"] += commission
                
                if portfolio["position_size"] > 0:
                    pnl = (c - portfolio["entry_price"]) * portfolio["position_size"]
                    portfolio["balance_usd"] += portfolio["position_size"] * c - commission
                else:
                    pnl = (portfolio["entry_price"] - c) * abs(portfolio["position_size"])
                    portfolio["balance_usd"] -= abs(portfolio["position_size"]) * c + commission
                
                portfolio["position_size"] = 0
                portfolio["total_trades"] += 1
                last_trade_candle = i
                
                net_pnl = pnl - commission
                if net_pnl > 0:
                    portfolio["winning_trades"] += 1
                else:
                    portfolio["losing_trades"] += 1
                
                if learning_enabled:
                    reward = compute_reward(pnl, commission, equity, portfolio["max_equity"])
                    apply_dopamine(brain, reward, t_sim, True)
                    D = max(0.01, abs(reward))
                
                print(f"  [⏱️ TIMEOUT] Posición cerrada por tiempo | PnL: ${net_pnl:+.2f}")

        # --- COOLDOWN DINÁMICO ---
        vol = calculate_volatility(price_hist)
        cooldown = dynamic_cooldown(vol)
        # Aplicar cap de régimen LLM si está activo
        if regime_cooldown_override is not None:
            cooldown = min(cooldown, regime_cooldown_override)
        can_trade = (i - last_trade_candle) >= cooldown

        # --- EJECUCIÓN ---
        trade_size_usd = equity * 0.08

        if intention == "BUY" and can_trade and has_signal:
            if portfolio["position_size"] == 0 and trade_size_usd > 10:
                qty = trade_size_usd / c
                commission = trade_size_usd * COMMISSION_RATE
                portfolio["position_size"] = qty
                portfolio["balance_usd"] -= (trade_size_usd + commission)
                portfolio["entry_price"] = c
                portfolio["total_commissions"] += commission
                last_trade_candle = i

            elif portfolio["position_size"] < 0:
                pnl = (portfolio["entry_price"] - c) * abs(portfolio["position_size"])
                cost = abs(portfolio["position_size"]) * c
                commission = cost * COMMISSION_RATE
                portfolio["balance_usd"] -= (cost + commission)
                portfolio["position_size"] = 0
                portfolio["total_commissions"] += commission
                portfolio["total_trades"] += 1
                last_trade_candle = i
                net_pnl = pnl - commission
                if net_pnl > 0:
                    portfolio["winning_trades"] += 1
                else:
                    portfolio["losing_trades"] += 1
                if learning_enabled:
                    reward = compute_reward(pnl, commission, equity, portfolio["max_equity"])
                    apply_dopamine(brain, reward, t_sim, True)
                    D = max(0.01, abs(reward))

        elif intention == "SELL" and can_trade and has_signal:
            if portfolio["position_size"] == 0 and trade_size_usd > 10:
                qty = trade_size_usd / c
                commission = trade_size_usd * COMMISSION_RATE
                portfolio["position_size"] = -qty
                portfolio["balance_usd"] += (trade_size_usd - commission)
                portfolio["entry_price"] = c
                portfolio["total_commissions"] += commission
                last_trade_candle = i

            elif portfolio["position_size"] > 0:
                pnl = (c - portfolio["entry_price"]) * portfolio["position_size"]
                proceeds = portfolio["position_size"] * c
                commission = proceeds * COMMISSION_RATE
                portfolio["balance_usd"] += (proceeds - commission)
                portfolio["position_size"] = 0
                portfolio["total_commissions"] += commission
                portfolio["total_trades"] += 1
                last_trade_candle = i
                net_pnl = pnl - commission
                if net_pnl > 0:
                    portfolio["winning_trades"] += 1
                else:
                    portfolio["losing_trades"] += 1
                if learning_enabled:
                    reward = compute_reward(pnl, commission, equity, portfolio["max_equity"])
                    apply_dopamine(brain, reward, t_sim, True)
                    D = max(0.01, abs(reward))

        elif not can_trade and intention != "HOLD":
            portfolio["blocked_cd"] += 1
        elif not has_signal and raw_intention != "HOLD":
            portfolio["blocked_gate"] += 1

        # --- LOG ---
        if i % 500 == 0 or i == total_candles - 1:
            pos_str = "FLAT"
            if portfolio["position_size"] > 0: pos_str = "LONG"
            elif portfolio["position_size"] < 0: pos_str = "SHRT"
            net = equity - 10000.0
            pct = (i / total_candles) * 100
            elapsed = time.time() - start_time
            wr = (portfolio["winning_trades"] / portfolio["total_trades"] * 100) if portfolio["total_trades"] > 0 else 0
            print(
                f"  [{pct:5.1f}%] V{i:>6} | ${c:.2f} | {intention:<4} {pos_str} "
                f"| Eq:${equity:.0f} (${net:+.0f}) | Fee:${portfolio['total_commissions']:.0f} "
                f"| T:{portfolio['total_trades']} WR:{wr:.0f}% "
                f"| DD:{portfolio['max_drawdown']:.1f}% | Sig:{signal_strength:.2f} CD:{cooldown} "
                f"| {elapsed:.0f}s"
            )

        portfolio["equity_curve"].append(equity)

    elapsed = time.time() - start_time

    # --- REPORTE ---
    final_eq = portfolio["equity_curve"][-1] if portfolio["equity_curve"] else 10000.0
    net = final_eq - 10000.0
    total_t = portfolio["total_trades"]
    wr = (portfolio["winning_trades"] / total_t * 100) if total_t > 0 else 0

    print(f"\n  {'─'*70}")
    print(f"  {icon} RESULTADO ÉPOCA {epoch_num+1} ({epoch_type})")
    print(f"  {'─'*70}")
    print(f"  Equity: ${final_eq:.2f} (Net: ${net:+.2f}) | Bruto: ${net + portfolio['total_commissions']:+.2f}")
    print(f"  Trades: {total_t} (W:{portfolio['winning_trades']} L:{portfolio['losing_trades']} WR:{wr:.1f}%)")
    print(f"  Fees: ${portfolio['total_commissions']:.2f} | DD: {portfolio['max_drawdown']:.2f}%")
    print(f"  Bloqueados → Gate: {portfolio['blocked_gate']} | Cooldown: {portfolio['blocked_cd']}")
    print(f"  Tiempo: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  {'─'*70}")

    return portfolio

# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SOMA-V Backtest v3.0 — Cerebro Integrado")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps", type=int, default=8, help="Pasos SNN por vela")
    args = parser.parse_args()

    print("=" * 80)
    print("   SOMA-V BACKTESTING v3.0 — CEREBRO INTEGRADO (Sin UDP)")
    print("=" * 80)
    print(f"   Sin network overhead. Cerebro corre directo en el proceso.")
    print(f"   Épocas:        {args.epochs} (última = evaluación)")
    print(f"   Steps/vela:    {args.steps}")
    print(f"   Signal Gate:   {SIGNAL_GATE*100:.0f}%")
    print(f"   Fee Penalty:   {FEES_MULTIPLIER}x")
    print(f"   Trade Penalty: ${TRADE_PENALTY:.2f}")
    print("=" * 80)

    candles = download_historical_data()
    split_idx = int(len(candles) * 0.67)
    print(f"   Dataset: {len(candles)} velas totales")
    print(f"   Train:   {split_idx} velas (días 1-60)")
    print(f"   Eval:    {len(candles) - split_idx} velas (días 61-90, nunca vistas)")

    brain = init_brain()

    SNN_STEPS_PER_CANDLE = args.steps
    results = []

    try:
        train_candles = candles[:split_idx]  # Días 1-60 aprox
        eval_candles  = candles[split_idx:]  # Días 61-90 aprox

        print(f"   Split: {len(train_candles)} velas train | {len(eval_candles)} velas eval")

        # Caché para evitar re-consultar a Claude en la misma vela durante múltiples épocas
        llm_regime_cache = {}

        for epoch in range(args.epochs):
            is_last = (epoch == args.epochs - 1)
            learning = not is_last

            # Reset voltaje entre épocas (mantener pesos)
            brain.v[:] = 0.0

            # Épocas de train usan train_candles
            # Época de eval usa eval_candles (datos nunca vistos)
            candles_for_epoch = eval_candles if is_last else train_candles

            portfolio = run_epoch(
                brain, candles_for_epoch, epoch,
                args.epochs, SNN_STEPS_PER_CANDLE, learning, llm_regime_cache
            )
            results.append(portfolio)

            # Checkpoint después de cada época de entrenamiento
            if learning:
                brain.save_checkpoint()
                print(f"  [✓] Pesos guardados tras época {epoch+1}")

        # --- REPORTE FINAL ---
        print("\n" + "=" * 80)
        print("   📊 REPORTE FINAL MULTI-ÉPOCA — ADÁN × SOL/USDT")
        print("=" * 80)

        for i, r in enumerate(results):
            eq = r["equity_curve"][-1] if r["equity_curve"] else 10000.0
            net = eq - 10000.0
            total_t = r["total_trades"]
            wr = (r["winning_trades"] / total_t * 100) if total_t > 0 else 0
            tipo = "EVAL " if i == len(results) - 1 else "TRAIN"
            status = "🟢" if net > 0 else "🔴"
            print(f"   {status} Época {i+1} ({tipo}): Eq=${eq:.2f} Net=${net:+.2f} | T:{total_t} WR:{wr:.0f}% | DD:{r['max_drawdown']:.1f}% | Fee:${r['total_commissions']:.0f}")

        final = results[-1]
        final_eq = final["equity_curve"][-1] if final["equity_curve"] else 10000.0
        final_net = final_eq - 10000.0
        final_wr = (final["winning_trades"] / final["total_trades"] * 100) if final["total_trades"] > 0 else 0

        print(f"\n   ═══ VEREDICTO (Época de Evaluación) ═══")
        if final_net > 0 and final_wr > 50:
            print(f"   🟢🟢🟢 ADÁN ES RENTABLE Y CONSISTENTE")
        elif final_net > 0:
            print(f"   🟢 ADÁN ES RENTABLE")
        elif final_net > -100:
            print(f"   🟡 ADÁN SOBREVIVE PERO NO ES RENTABLE")
        else:
            print(f"   🔴 ADÁN NECESITA MÁS ENTRENAMIENTO")
        print("=" * 80)

        curve_file = os.path.join(os.path.dirname(__file__), "equity_curve.json")
        with open(curve_file, "w") as f:
            json.dump(final["equity_curve"], f)
        print(f"   [✓] Curva guardada en {curve_file}")

    except KeyboardInterrupt:
        print("\n[!] Interrumpido.")
        if results:
            last = results[-1]
            if last["equity_curve"]:
                eq = last["equity_curve"][-1]
                print(f"   Equity: ${eq:.2f} | Trades: {last['total_trades']} | Fees: ${last['total_commissions']:.2f}")
