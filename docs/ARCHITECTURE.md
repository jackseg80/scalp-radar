# Architecture — Scalp Radar

Guide complet du flux de données au runtime. Tout est extrait du code source.

---

## Vue d'ensemble

```
                          Bitget Exchange
                               |
                     WebSocket (ccxt.pro)
                               |
                         +-----v------+
                         | DataEngine |   (data_engine.py)
                         +-----+------+
                               |
              +----------------+----------------+
              |                |                |
         watch_ohlcv     poll_funding      poll_OI
         (par symbol)     (5 min)          (60s)
              |                |                |
              v                v                v
     +--------+--------+  _funding_rates   _open_interest
     | _buffers        |  (dict)           (dict[list])
     | {sym: {tf: []}} |
     | max 500/sym/tf  |
     +--------+--------+
              |
              | _write_buffer → flush DB (5s)
              |
              | _callbacks → on_candle(symbol, tf, candle)
              |
     +--------v---------+
     |    Simulator      |   (simulator.py)
     +--------+----------+
              |
              | _dispatch_candle()
              |
   +----------+-----------+
   |                      |
   | indicator_engine     |
   | .update()            |
   |                      |
   v                      v
+--+--+   +---------+   +-----------+
| LSR |   | GSR #1  |   | GSR #N    |  (LiveStrategyRunner / GridStrategyRunner)
+--+--+   +----+----+   +-----+-----+
   |           |               |
   |    on_candle() → compute_grid() → check entries → check exits
   |           |               |
   |    +------v------+  +----v-----+
   |    | GridPosition|  | GridPos  |
   |    | Manager     |  | Manager  |
   |    +------+------+  +----+-----+
   |           |               |
   v           v               v
+--+-----------+---------------+----+
|         TradeResult (net_pnl)     |
+--+--------------------------------+
   |              |
   |    +---------v----------+
   |    |   StateManager     |   (state_manager.py)
   |    |   save toutes      |
   |    |   les 60s           |
   |    +----+----+----------+
   |         |    |
   |  JSON file   DB (trades, snapshots)
   |
   +-----------> WebSocket /ws/live → Frontend React (3s push)

  (moteur séparé, pas un TradeEvent paper)
  DataEngine candle → Executor._on_candle() → Bitget (ordres réels)
```

---

## 1. Boot Sequence (Lifespan)

Le démarrage est orchestré par `lifespan()` dans [server.py](../backend/api/server.py). Ordre strict :

### Startup

```
1. Database           → db.init() (SQLite WAL mode)
2. JobManager         → job_manager.start() (worker loop WFO)
3. Telegram + Notifier → TelegramClient + Notifier (si token configuré)
4. DataEngine         → engine.start() (WebSocket ccxt, si ENABLE_WEBSOCKET=true)
5. Simulator          → Simulator(data_engine, config, db)
   5a. StateManager   → state_manager.load_runner_state() (crash recovery)
   5b. simulator.set_notifier(notifier)
   5c. simulator.start(saved_state) → crée runners, restore, warm-up, câble callback
   5d. state_manager.start_periodic_save(simulator) → boucle 60s
6. Arena              → StrategyArena(simulator) (classement)
7. Executor           → (si LIVE_TRADING=true)
   7a. LiveRiskManager(config)
   7b. AdaptiveSelector(arena, config)
   7c. Executor(config, risk_mgr, notifier, selector)
   7d. state_manager.load_executor_state() → restore
   7e. executor.start(), selector.start()
   (pas de callback paper → live : les entrées live sont évaluées
    indépendamment par Executor._on_candle())
8. Watchdog           → watchdog.start() (checks 30s)
9. Heartbeat          → heartbeat.start() (Telegram toutes les heures)
10. notifier.notify_startup(strategies)
```

### Shutdown (ordre inverse)

```
1. notifier.notify_shutdown()
2. heartbeat.stop()
3. watchdog.stop()
4. selector.stop()
5. state_manager.save_executor_state() → executor.stop()
6. state_manager.save_runner_state() → state_manager.stop()
7. simulator.stop()
8. engine.stop() (flush final candles → DB)
9. job_manager.stop()
10. db.close()
```

### Variables partagées (app.state)

| Variable | Type | Description |
|----------|------|-------------|
| `app.state.db` | Database | Connexion SQLite |
| `app.state.engine` | DataEngine | null | Flux de données |
| `app.state.config` | AppConfig | Configuration YAML |
| `app.state.simulator` | Simulator | null | Paper trading |
| `app.state.arena` | StrategyArena | null | Classement stratégies |
| `app.state.executor` | Executor | null | Trading live |
| `app.state.selector` | AdaptiveSelector | null | Sélection stratégies |
| `app.state.notifier` | Notifier | Alertes Telegram |
| `app.state.watchdog` | Watchdog | null | Surveillance système |
| `app.state.job_manager` | JobManager | File d'attente WFO |

---

## 2. Flux de données (DataEngine)

Fichier : [data_engine.py](../backend/core/data_engine.py)

### Connexion WebSocket

```python
# ccxt.pro en mode swap (futures perpétuels)
self._exchange = ccxtpro.bitget({
    "enableRateLimit": True,
    "options": {"defaultType": "swap"},
})
```

Au `start()`, une tâche asyncio est créée par asset :
```
asyncio.create_task(_watch_symbol(symbol, timeframes))
```

Les souscriptions sont staggerées par batch de 5 avec 2.0s de délai entre les batchs (anti rate-limit Bitget code 30006).

### Réception des candles

`_watch_symbol()` → Identifie le plus petit TF (Source) → `_subscribe_klines([Source])` → `watch_ohlcv()` (ccxt) → `_on_candle_received()`

Pour chaque candle reçue du flux source :

1. **Parsing** : timestamp ms → Candle dataclass
2. **Validation** (DataValidator) : cohérence OHLCV, doublons, gaps.
3. **Self-Healing (Auto-guérison)** : si un gap est détecté sur le flux source, `_heal_gap()` récupère les bougies manquantes via REST.
4. **Stockage Source** : `_store_and_dispatch()` enregistre la bougie dans le buffer et notifie les indicateurs du TF source.
5. **Hybrid Polling (Résilience)** : si un actif échoue 3 fois de suite en WebSocket (stale > 5 min), le bot bascule automatiquement en mode **Polling REST**. Une tâche dédiée effectue un `fetch_ohlcv` toutes les 30s. Récupération WebSocket tentée toutes les heures.
6. **Native Aggregation (Optimisation)** : boucle sur les TFs supérieurs (`target_tfs`) :
   - `_aggregate_to_target_tf()` : calcule la bougie consolidée (H1, H4, etc.) à partir des bougies source en mémoire.
   - `_store_and_dispatch()` : enregistre et notifie pour chaque TF agrégé.
7. **Flush DB** : `_write_buffer` (toutes les 30s) garantit que source ET agrégés sont persistés.

### Structure du buffer

```python
_buffers: dict[str, dict[str, list[Candle]]]
# Exemple: _buffers["BTC/USDT"]["1h"] = [Candle, Candle, ...] (max 500)
```

### Données additionnelles

| Donnée | Source | Fréquence | Stockage |
|--------|--------|-----------|----------|
| Funding rate | `fetch_funding_rate()` | 5 min | `_funding_rates[symbol]` (float, en %) |
| Open Interest | `fetch_open_interest()` | 60s | `_open_interest[symbol]` (list[OISnapshot], max 60) |

### Gestion des erreurs

- **Rate limit** (codes 30006, 429) : retry 3× avec backoff `2s × attempt`, puis backoff global exponentiel
- **Symbol invalide** ("does not have market symbol") : abandon immédiat, log WARNING
- **Toute autre erreur** : `await asyncio.sleep(1.0)` pour yield à l'event loop (évite affamement)
- **Reconnexion** : boucle infinie par symbol avec backoff exponentiel plafonné à 5 min (seul `CancelledError` ou symbol invalide interrompt la boucle). La recovery est gérée par le Watchdog : `restart_dead_tasks()` après 10 min sans données, `full_reconnect()` après 30 min

---

## 3. Flux de trading — Paper (Simulator)

Fichier : [simulator.py](../backend/backtesting/simulator.py)

### Initialisation (start)

`Simulator.start(saved_state)` :

1. `get_enabled_strategies(config)` → liste des stratégies `enabled: true` dans `strategies.yaml`
2. Crée `IncrementalIndicatorEngine(strategies)` — moteur d'indicateurs partagé
3. Crée `PositionManager` (fees, slippage, leverage)
4. Pour chaque stratégie :
   - Si grid (`is_grid_strategy()`) → `GridStrategyRunner` + `GridPositionManager`
   - Sinon → `LiveStrategyRunner` + `PositionManager` partagé
5. Cleanup orphelins (stratégies désactivées avec positions sauvegardées)
6. `runner.restore_state(state)` pour chaque runner (crash recovery)
7. Warm-up grid runners : `runner._warmup_from_db(db, symbol)` — charge max 500 candles depuis la DB
8. Restaure le kill switch global si sauvegardé
9. **Câblage** : `self._data_engine.on_candle(self._dispatch_candle)` — c'est ce qui connecte le flux

### Dispatch candle (_dispatch_candle)

Appelé par le DataEngine à chaque candle reçue :

```
_dispatch_candle(symbol, timeframe, candle)
    |
    +-- Si kill switch global → return
    |
    +-- indicator_engine.update(symbol, timeframe, candle)  # UNE seule fois
    |
    +-- Pour chaque runner :
    |       runner.on_candle(symbol, timeframe, candle)
    |       |
    |       +-- Drain journal_events → DB
    |       +-- Détection collision (même symbol, runners différents)
    |
    +-- Snapshot capital + check kill switch global
```

**Aucun TradeEvent paper n'est transmis à l'Executor** depuis le commit
`8a578b4` : le paper et le live sont deux moteurs indépendants. Le paper
alimente seulement les indicateurs/contextes lus par l'Executor et le dashboard.

### GridStrategyRunner.on_candle() — le coeur du système

Fichier : [simulator.py:695](../backend/backtesting/simulator.py) (classe GridStrategyRunner)

```
on_candle(symbol, timeframe, candle)
    |
    +-- Filtre : seul le timeframe de la stratégie (ex: "1h") est traité
    |
    +-- Détection fin warm-up : candle_age <= 2h → _end_warmup()
    |
    +-- Warmup position tracking : _warmup_position_symbols set[str]
    |     _end_warmup() → snapshot symbols avec positions → bloque OPEN/CLOSE
    |     jusqu'au premier close paper, puis libère le symbol [Hotfix Warmup Tracking]
    |
    +-- Mise à jour buffer closes + SMA interne
    |
    +-- Merge indicateurs :
    |     indicators[tf]["sma"] = SMA calculée
    |     indicators[tf]["close"] = candle.close
    |     + compute_live_indicators() → indicateurs extra (EMA, ADX, Supertrend 4h)
    |
    +-- Construire StrategyContext (symbol, timestamp, indicators, capital)
    |
    +-- Construire GridState via gpm.compute_grid_state(positions, close)
    |
    +-- 1. SI POSITIONS OUVERTES :
    |     +-- get_tp_price() / get_sl_price() → TP/SL dynamiques
    |     +-- gpm.check_global_tp_sl(positions, candle, tp, sl)  # OHLC heuristic
    |     +-- strategy.should_close_all(ctx, grid_state)         # signal (direction_flip, etc.)
    |     +-- Si exit :
    |           +-- Restituer marge (capital += margin)
    |           +-- gpm.close_all_positions() → TradeResult
    |           +-- _record_trade() → capital += net_pnl, DB, kill switch check
    |
    +-- 2. SI GRILLE PAS PLEINE :
          +-- strategy.compute_grid(ctx, grid_state) → list[GridLevel]
          +-- Pour chaque level non rempli :
                +-- Touché ? LONG: candle.low <= entry_price / SHORT: candle.high >= entry_price
                +-- Sizing : margin_per_level = capital / nb_assets / num_levels (cap 25%)
                +-- Margin guard : total_margin < capital × max_margin_ratio (70%)
                +-- Global margin guard (portfolio mode) : marge totale tous runners
                +-- gpm.open_grid_position(level, timestamp, capital, max_positions)
                +-- capital -= margin (notional / leverage)
```

### LiveStrategyRunner.on_candle() (stratégies mono-position)

Flux plus simple :

```
on_candle(symbol, timeframe, candle)
    |
    +-- Récupérer indicateurs depuis l'engine
    +-- Build StrategyContext + extra_data (funding, OI)
    +-- Détecter régime de marché
    |
    +-- SI POSITION OUVERTE :
    |     +-- Régime change RANGING→TRENDING → close (regime_change)
    |     +-- pm.check_position_exit(candle, position, strategy, ctx) → TP/SL/signal_exit
    |
    +-- SI PAS DE POSITION :
          +-- strategy.evaluate(ctx) → StrategySignal | None
          +-- pm.open_position(signal, timestamp, capital)
```

### Kill switch

Deux niveaux :
- **Par runner** : perte session > `max_session_loss_percent` → runner stoppé
- **Global** : drawdown fenêtre glissante > `global_max_loss_pct` sur `global_window_hours` → tous les runners stoppés, alerte Telegram

Grace period : pas de check global pendant 1h après la fin du warm-up.

**Un kill switch de runner n'est pas une liquidation.** Il passe le runner en
`is_active = false` : `on_candle()` ne traite plus les entrées ni les TP/SL, il
met seulement à jour les indicateurs. Les positions déjà ouvertes (surtout les
grilles multi-niveaux) restent donc ouvertes et persistées dans
`data/simulator_state.json` jusqu'à une intervention explicite. Le dashboard
les affiche comme **gelées** (voir § 3bis).

### 3bis. Paper et Live : deux moteurs indépendants

Depuis le commit `8a578b4`, **aucun `TradeEvent` paper n'est transmis à
l'Executor**. Les deux moteurs tournent en parallèle :

| | Paper (Simulator) | Live (Executor) |
|---|---|---|
| Capital | virtuel (`simulator_state.json`) | réel Bitget (`executor_state.json`) |
| Entrées | `GridStrategyRunner.on_candle()` | `Executor._on_candle()` (évaluation autonome) |
| Sorties | TP/SL simulés | ordres réels (SL serveur, TP client) |
| Kill switch | par runner / global paper | par runner / global live |

Conséquences pour l'affichage et le diagnostic :

- Un runner paper peut être arrêté alors que le live continue (et inversement) :
  la pastille « live » du dashboard se base donc sur les **executors réels**
  (`executor.per_strategy`), jamais sur `selector.allowed_strategies`.
- L'`AdaptiveSelector` reste un **gate d'exécution** : `Executor._on_candle()`
  rejette toute stratégie/symbole non autorisé. Un kill switch *paper* peut
  donc couper les **nouvelles entrées** live de la même stratégie, sans annuler
  les ordres déjà en attente sur l'exchange. À l'inverse, une stratégie peut
  être hors sélection tout en gardant des positions live ouvertes : c'est
  pourquoi l'affichage ne doit pas déduire le live du selector.
- Le bandeau « Positions actives » sépare **LIVE**, **PAPER actif** et
  **PAPER gelé** (runner `is_active = false` ou `kill_switch = true`), avec un
  filtre d'affichage `Tout / Live / Paper`. Les positions gelées ne sont pas
  comptées comme actives.

---

## 4. Flux de trading — Live (Executor)

Fichier : [executor.py](../backend/execution/executor.py)

### Flux signal → ordre Bitget

```
DataEngine candle → executor._on_candle()
    |
    +-- Gate univers : per_asset + AdaptiveSelector.is_allowed()
    +-- Indicateurs lus depuis le runner paper (get_runner_context)
    +-- compute_grid() sur l'état live → _sync_entry_limits()
    |     +-- Ordres limite d'entrée (annulés si niveau retiré)
    |     +-- Fill partiel/total → _open_grid_position()
    |           +-- Grid : SL server-side (Bitget), TP client-side (SMA dynamique)
    |           +-- Mono : TP + SL server-side
    |
    +-- Exit monitor → _check_grid_exit()
          +-- TP/SL atteint → close_position()
          +-- Annuler ordres SL/TP pendants via _cancel_all_open_orders()
```

### Sécurités et Fiabilité SL

- **Règle #1** : JAMAIS de position ouverte sans Stop Loss (SL) placé sur l'exchange.
- **Replacement Forcé** : si un SL est manquant ou purgé lors de la réconciliation (erreur 40109), le bot déclenche un replacement **immédiat et bloquant** avant de poursuivre.
- **Watchdog Proactif** : l'Executor vérifie toutes les 60s que chaque position active possède un `sl_order_id` valide ; il le replace de manière autonome si besoin.
- **Emergency Price (Anti-Stale)** : si le flux WebSocket est interrompu (> 5 min), le bot récupère un prix de secours via REST (`fetch_ticker`) pour garantir le placement du SL au lieu de bloquer l'opération.
- **Idempotence SL** : avant de créer un nouveau SL, le bot vérifie via `_find_existing_sl` si un ordre trigger identique est déjà présent pour le réutiliser au lieu d'en créer un doublon.
- **Persistence Prioritaire** : sauvegarde forcée de l'état JSON immédiatement après chaque succès de placement SL.

### AdaptiveSelector

Fichier : [adaptive_selector.py](../backend/execution/adaptive_selector.py)

- Classe l'Arena par performance (Sharpe, win rate, net P&L)
- Alloue plus de capital aux top performers
- Pause les stratégies sous-performantes
- Réévalue périodiquement

### Réconciliation au boot

Au démarrage, l'Executor :
1. Charge son état sauvegardé (`executor_state.json`)
2. Récupère les positions ouvertes sur Bitget via ccxt
3. Réconcilie : positions locales vs Bitget
4. Grid : `_reconcile_grid_symbol` pour chaque symbol

---

## 5. Flux de backtest

### Single-asset (WFO)

Fichier : [fast_multi_backtest.py](../backend/optimization/fast_multi_backtest.py)

Optimisé pour la vitesse (100-1000× plus rapide que le backtester standard) :

1. **Pré-calcul** : IndicatorCache calcule tous les indicateurs sur tout le dataset (vectorisé numpy)
2. **Boucle** : itère les candles, check les niveaux de grille, accumule les trades
3. **Pas d'async** : pur Python synchrone, exécuté dans ProcessPoolExecutor (8 workers)
4. **Numba JIT** (optionnel) : accélère 5-10× les boucles indicateurs + trades

```
IndicatorCache.build(candles, params)
    → sma_arr, atr_arr, bb_*, supertrend, ema, adx, atr_by_period, ema_by_period, adx_by_period
    |
_simulate_grid(closes, highs, lows, cache, params)          ← grid_atr, envelope_dca, ...
_simulate_grid_range(closes, highs, lows, cache, params)    ← grid_range_atr (LONG+SHORT)
_simulate_grid_trend(closes, highs, lows, cache, params)    ← grid_trend (EMA+ADX trailing)
_simulate_grid_boltrend(closes, highs, lows, cache, params) ← grid_boltrend (Bollinger DCA, TP inverse)
    → breakout Bollinger détecté → DCA event-driven
    → exit_price = close réel (pas SMA), fees = taker + slippage
    → TP inverse : close < SMA → fermeture LONG
    → accumule TradeResult[]
    |
BacktestResult (net_return_pct, sharpe, win_rate, trades, ...)
```

### Portfolio (multi-asset)

Fichier : [portfolio_engine.py](../backend/backtesting/portfolio_engine.py)

```
PortfolioBacktester.run(start, end)
    |
    1. Charger candles 1h depuis DB (tous assets)
    2. Créer N GridStrategyRunners (capital = initial / N)
       - Clé runner : "strategy:symbol" (ex: "grid_atr:BTC/USDT")
       - _portfolio_mode = True → sizing fixe sur _initial_capital
    3. Warm-up : 50 premières candles par symbol → indicator_engine.update()
    4. Merge candles (tous symbols) trié par timestamp
    5. _simulate() :
       - Pour chaque candle :
         - Identifier le symbol → trouver les runners concernés
         - indicator_engine.update(symbol, "1h", candle)
         - runner.on_candle(symbol, "1h", candle) pour chaque runner du symbol
         - Snapshot equity/margin/positions
         - Kill switch temps réel : DD fenêtre 24h → freeze, dégel après 24h
    6. Force-close positions restantes
    7. Build PortfolioResult
```

**Particularités portfolio** :
- `_portfolio_mode = True` : sizing fixe (pas de compounding)
- `_portfolio_runners` dict partagé : check marge globale < `max_margin_ratio` (70%)
- Kill switch actif : freeze/dégel tous runners avec fenêtre glissante 24h
- Multi-stratégie : plusieurs runners par symbol possible (clé `strategy:symbol`)

---

## 6. Persistence

### StateManager

Fichier : [state_manager.py](../backend/core/state_manager.py)

| Quoi | Fichier | Fréquence | Méthode |
|------|---------|-----------|---------|
| État runners (capital, stats, positions) | `data/simulator_state.json` | 60s | `save_runner_state()` |
| État executor (positions Bitget) | `data/executor_state.json` | 60s + shutdown | `save_executor_state()` via `_periodic_save_loop()` (Hotfix 35) |
| Snapshots journal | DB `portfolio_snapshots` | 5 min | `_save_journal_snapshot()` |

**Écriture atomique** : écrit dans `.tmp` puis `os.replace()` (pas de corruption si crash).

**I/O async** : toutes les opérations fichier via `asyncio.to_thread()` (ne bloque pas l'event loop).

### Structure simulator_state.json

```json
{
  "saved_at": "2026-02-17T12:00:00+00:00",
  "global_kill_switch": false,
  "runners": {
    "grid_atr": {
      "capital": 9850.50,
      "net_pnl": -149.50,
      "realized_pnl": -149.50,
      "total_trades": 12,
      "wins": 7,
      "losses": 5,
      "kill_switch": false,
      "is_active": true,
      "position": null,
      "position_symbol": null,
      "grid_positions": [
        {
          "symbol": "BTC/USDT",
          "level": 0,
          "direction": "long",
          "entry_price": 95000.0,
          "quantity": 0.001,
          "entry_time": "2026-02-17T10:00:00+00:00",
          "entry_fee": 0.057
        }
      ]
    }
  }
}
```

### Tables DB principales

| Table | Contenu | Écrit par |
|-------|---------|-----------|
| `candles` | OHLCV historiques | DataEngine (flush 5s) |
| `simulation_trades` | Trades paper fermés | GridStrategyRunner / LiveStrategyRunner |
| `optimization_results` | Résultats WFO | walk_forward.py |
| `wfo_combo_results` | Tous les combos WFO (heatmap) | walk_forward.py |
| `optimization_jobs` | Jobs explorateur | JobManager |
| `portfolio_backtests` | Résultats portfolio | portfolio_db.py |
| `portfolio_snapshots` | Snapshots journal (5 min) | StateManager |
| `position_events` | Événements positions (Sprint 25) | Simulator |

### DiagnosticEncoder

Fichier : [simulator.py](../backend/backtesting/simulator.py)

Pour éviter les erreurs 500 lors de la sérialisation JSON des payloads API (FastAPI), un encodeur personnalisé est utilisé :
- **Types Numpy** : conversion automatique de `np.float64`, `np.int64` et `np.ndarray` en types Python natifs.
- **Robustesse** : capture les objets non-sérialisables et les remplace par un marqueur `<<NON-SERIALIZABLE>>` au lieu de faire planter la requête.
- **Logging** : logue précisément le champ et le type fautif pour faciliter le debug.

---

## 7. Frontend (WebSocket)

Fichier : [websocket_routes.py](../backend/api/websocket_routes.py)

### Endpoint

`/ws/live` — push toutes les **3 secondes**

### Données envoyées

```json
{
  "type": "update",
  "strategies": [...],           // get_all_status() — capital, P&L, trades par runner
  "kill_switch": false,          // kill switch global
  "simulator_positions": [...],  // positions ouvertes
  "grid_state": {...},           // niveaux de grille actifs par symbol
  "ranking": [...],              // Arena : classement par net_pnl
  "executor": {...},             // statut executor live
  "prices": {                    // prix live par symbol
    "BTC/USDT": {"last": 95000.0, "change_pct": -0.5},
    ...
  }
}
```

### ConnectionManager

- `connect()` : accepte la connexion, ajoute à la liste
- `disconnect()` : retire de la liste
- `broadcast()` : envoie à tous les clients (retire les déconnectés)
- Utilisé aussi par le JobManager pour les mises à jour de progression WFO

### Composants React principaux

| Composant | Données consommées |
|-----------|-------------------|
| Scanner | prices, strategies, grid_state |
| GridDetail | grid_state (niveaux, TP/SL, P&L par symbol) |
| EquityCurve | equity snapshots (endpoint REST) |
| ActivePositions | grid_state (live + paper + paper gelé), simulator_positions, executor.positions |
| ArenaRanking | ranking |
| HeatmapChart | wfo_combo_results (endpoint REST) |
| PortfolioPage | portfolio_backtests (endpoint REST) |

---

## 8. Monitoring

### Watchdog

Fichier : [watchdog.py](../backend/monitoring/watchdog.py)

Checks toutes les **30 secondes** :

| Check | Anomalie | Cooldown |
|-------|----------|----------|
| WebSocket connecté | `WS_DISCONNECTED` | 30 min |
| Data freshness (< 5 min) | `DATA_STALE` | 30 min |
| Stratégies actives | `ALL_STOPPED` | 1h |
| Kill switch déclenché | `KILL_SWITCH` | 1h |
| SL manquant (position sans SL) | `MISSING_SL` | 5 min |
| **Parité Bot/Exchange** | (Détails via Telegram) | 15 min |

**Parity Watchdog** : toutes les 15 minutes, le Watchdog appelle `reconcile_on_boot()` (de `boot_reconciler.py`) pour chaque Executor actif. Cela garantit que toute divergence entre l'état local du bot et l'état réel de Bitget (ex: ordre fermé manuellement, WebSocket manqué) est détectée et corrigée à chaud.

Anti-spam : cooldown par type d'anomalie. Le log WARNING est toujours émis, seul l'envoi Telegram est throttlé.

### Heartbeat

Fichier : [heartbeat.py](../backend/alerts/heartbeat.py)

- Envoi Telegram toutes les **heures** (configurable `heartbeat_interval`)
- Contenu : nombre de stratégies actives, positions ouvertes, P&L session, uptime

### Notifier

Fichier : [notifier.py](../backend/alerts/notifier.py)

Cooldown par type d'anomalie (Sprint 20d) :
- `MISSING_SL` : 5 min
- `WS_DISCONNECTED`, `DATA_STALE` : 30 min
- `KILL_SWITCH`, `KILL_SWITCH_GLOBAL`, `ALL_STOPPED` : 1h

---

## 9. Diagramme récapitulatif — Chemin d'une candle

```
Bitget WS
    |
    v
DataEngine._subscribe_klines()
    | watch_ohlcv(symbol, tf)
    v
DataEngine._on_candle_received()
    | validate → buffer → write_buffer → callbacks
    v
Simulator._dispatch_candle(symbol, tf, candle)
    | indicator_engine.update()
    v
GridStrategyRunner.on_candle()
    |
    +-- compute_live_indicators() (EMA, ADX, Supertrend 4h ; BB + long_ma pour grid_boltrend)
    +-- strategy.compute_grid(ctx, grid_state) → niveaux
    +-- candle.low <= entry_price ? → open_grid_position()
    +-- candle touches TP/SL ? → close_all_positions() → TradeResult
    |
    +-- _record_trade()
    |     +-- capital += net_pnl
    |     +-- DB: INSERT simulation_trades (via thread)
    |     +-- check kill switch runner
    |
    +-- (aucun event vers l'Executor : paper et live sont séparés)
    |
    v
StateManager (60s) → data/simulator_state.json
WebSocket /ws/live (3s) → Frontend React

  En parallèle : Executor._on_candle() → ordres Bitget (moteur live indépendant)
```
