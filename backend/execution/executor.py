"""Executor : exécution d'ordres réels sur Bitget via ccxt Pro.

Sprint 12 : support grid DCA multi-niveaux (envelope_dca).
Sprint 5b : multi-stratégie, multi-paire, adaptive selector.
Pattern autonome : évalue les entrées à chaque candle (``_on_candle``) à
partir des indicateurs du runner paper, puis passe les ordres réels sur Bitget.
Aucun ``TradeEvent`` paper n'est reçu du Simulator.

Règle de sécurité #1 : JAMAIS de position sans SL.
"""

from __future__ import annotations

import asyncio
import copy
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any

from loguru import logger

from backend.alerts.notifier import AnomalyType
from backend.core.models import Direction
from backend.execution import boot_reconciler as _reconciler
from backend.execution import order_monitor as _monitor

if TYPE_CHECKING:
    from backend.alerts.notifier import Notifier
    from backend.core.config import AppConfig
    from backend.core.data_engine import DataEngine
    from backend.core.models import Candle
    from backend.execution.adaptive_selector import AdaptiveSelector
    from backend.execution.risk_manager import LiveRiskManager
    from backend.strategies.base_grid import BaseGridStrategy, GridState


# ─── TYPES ─────────────────────────────────────────────────────────────────


class TradeEventType(str, Enum):
    OPEN = "open"
    CLOSE = "close"


@dataclass
class TradeEvent:
    """Événement émis par le LiveStrategyRunner."""

    event_type: TradeEventType
    strategy_name: str
    symbol: str  # format spot "BTC/USDT"
    direction: str  # "LONG" | "SHORT"
    entry_price: float
    quantity: float
    tp_price: float
    sl_price: float
    score: float
    timestamp: datetime
    market_regime: str = ""
    exit_reason: str | None = None  # pour CLOSE
    exit_price: float | None = None  # pour CLOSE


@dataclass
class LivePosition:
    """Position live ouverte sur l'exchange."""

    symbol: str  # format futures "BTC/USDT:USDT"
    direction: str
    entry_price: float
    quantity: float
    entry_order_id: str
    sl_order_id: str | None = None
    tp_order_id: str | None = None
    entry_time: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    strategy_name: str = ""
    sl_price: float = 0.0
    tp_price: float = 0.0
    entry_fee: float = 0.0  # Fee réelle Bitget en USDT (Hotfix 34)


@dataclass
class GridLivePosition:
    """Position individuelle dans un cycle grid live."""

    level: int
    entry_price: float
    quantity: float
    entry_order_id: str
    entry_time: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    entry_fee: float = 0.0  # Fee réelle Bitget en USDT (Hotfix 34)


@dataclass
class PendingEntryOrder:
    """Limit order en attente de fill pour un niveau de grille.

    Placé proactivement aux prix des niveaux de grille (au lieu de market
    orders rétroactifs). Le fill est détecté via watchOrders (temps réel)
    ou polling fallback (_check_pending_entry_fills).
    """

    order_id: str
    futures_sym: str  # "BTC/USDT:USDT"
    level_index: int
    entry_price: float  # prix limit
    quantity: float
    direction: str  # "LONG" | "SHORT"
    strategy_name: str
    side: str  # "buy" | "sell"
    level_margin: float  # marge engagée pour _pending_notional
    placed_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))


@dataclass
class GridLiveState:
    """État complet d'un cycle grid live sur un symbole.

    Un cycle grid = N positions ouvertes séquentiellement sur le même symbol,
    avec un SL global server-side et un TP client-side (SMA dynamique).
    Compté comme 1 "position" pour le RiskManager (max_concurrent, corrélation).
    """

    symbol: str  # format futures "BTC/USDT:USDT"
    direction: str  # "LONG" | "SHORT"
    strategy_name: str
    leverage: int
    positions: list[GridLivePosition] = field(default_factory=list)
    processed_entry_order_ids: set[str] = field(default_factory=set)
    sl_order_id: str | None = None
    sl_price: float = 0.0
    opened_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))

    def __post_init__(self) -> None:
        """Seed the fill deduplication guard from restored/open positions."""
        self.processed_entry_order_ids.update(
            position.entry_order_id
            for position in self.positions
            if position.entry_order_id
        )

    @property
    def total_quantity(self) -> float:
        return sum(p.quantity for p in self.positions)

    @property
    def avg_entry_price(self) -> float:
        if not self.positions:
            return 0.0
        total_notional = sum(p.quantity * p.entry_price for p in self.positions)
        return total_notional / self.total_quantity

    @property
    def total_entry_fees(self) -> float:
        """Somme des fees d'entrée réelles de tous les niveaux (Hotfix 34)."""
        return sum(p.entry_fee for p in self.positions)


# ─── MAPPING SYMBOLES ─────────────────────────────────────────────────────


def to_futures_symbol(spot_symbol: str) -> str:
    """Convertit un symbole spot en symbole futures swap Bitget (ccxt).

    Convention ccxt : BASE/QUOTE:SETTLE → ex. BTC/USDT:USDT
    Tous les perpetuels USDT Bitget suivent ce pattern.
    """
    if ":" in spot_symbol:
        return spot_symbol  # Déjà en format futures
    if spot_symbol.endswith("/USDT"):
        return f"{spot_symbol}:USDT"
    raise ValueError(f"Symbole non supporté pour futures: {spot_symbol}")


# ─── CONSTANTES ────────────────────────────────────────────────────────────

_SL_MAX_RETRIES = 3  # Nombre de tentatives pour placer le SL
_SL_RETRY_DELAY = 0.2  # Délai entre retries SL
_ORDER_DELAY = 0.1  # Délai entre ordres séquentiels (rate limiting)
_POLL_INTERVAL = 5  # Polling fallback en secondes
_ENTRY_TIMEOUT = 30  # Timeout pour le fill de l'ordre d'entrée
_LIMIT_PRICE_DRIFT_PCT = 0.002  # 0.2% — seuil pour cancel/replace un limit order
_LIMIT_ORDER_MAX_AGE_S = 7200  # 2h — expiration des limit orders non remplis


# ─── EXECUTOR ──────────────────────────────────────────────────────────────

_MARGIN_ALERT_THRESHOLD = 0.90  # 90% du solde utilisé → alerte
_FUNDING_ALERT_THRESHOLD = 0.1  # |funding| > 0.1% → alerte


class Executor:
    """Exécute les ordres réels sur Bitget.

    Responsabilités :
    1. Évaluer les entrées à chaque candle (via ``_on_candle``), sans dépendre
       des TradeEvent du Simulator
    2. Vérifier les pré-conditions (RiskManager + AdaptiveSelector)
    3. Passer les ordres via ccxt (entry market + SL/TP server-side)
    4. Surveiller les positions ouvertes (watchOrders + polling fallback)
    5. Détecter les fills TP/SL et synchroniser l'état
    """

    def __init__(
        self,
        config: AppConfig,
        risk_manager: LiveRiskManager,
        notifier: Notifier,
        selector: AdaptiveSelector | None = None,
        strategy_name: str | None = None,
    ) -> None:
        self._config = config
        self._risk_manager = risk_manager
        self._notifier = notifier
        self._selector = selector
        self._strategy_name = strategy_name

        self._exchange: Any = None  # ccxt.pro.bitget (créé dans start)
        self._positions: dict[str, LivePosition] = {}
        self._grid_states: dict[str, GridLiveState] = {}  # {futures_sym: state}
        # P1-RC-3 Audit : lock protège mutations _grid_states/_positions
        self._state_lock = asyncio.Lock()
        self._running = False
        self._connected = False
        self._watch_task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._balance_task: asyncio.Task[None] | None = None
        self._markets: dict[str, Any] = {}  # Cache load_markets()
        self._effective_strategies: dict[tuple[str, str], Any] = {}
        self._exchange_balance: float | None = None  # Hotfix 28a
        self._balance_refresh_interval: int = 300  # 5 minutes
        self._order_history: deque[dict] = deque(maxlen=200)  # Sprint 32
        self._leverage_applied: dict[str, int] = {}  # futures_sym → leverage au boot
        self._leverage_divergent: dict[str, tuple[int, int]] = {}  # futures_sym → (actuel, cible)

        # Exit monitor autonome (Sprint Executor Autonome)
        self._data_engine: DataEngine | None = None
        self._simulator: Any = None  # Simulator — source unique indicateurs
        self._strategies: dict[str, BaseGridStrategy] = {}
        self._exit_check_task: asyncio.Task[None] | None = None

        # Phase 1 : entrées autonomes
        self._pending_levels: set[str] = set()  # "{futures_sym}:{level}" anti double-trigger (legacy)
        self._pending_notional: float = 0.0  # Marge engagée pas encore reconciliée
        self._pending_entry_orders: dict[str, dict[int, PendingEntryOrder]] = {}  # futures_sym → {level_idx → order}
        self._sl_missing_since: dict[str, datetime] = {}  # futures_sym → heure de détection SL absent
        self._balance_bootstrapped: bool = False  # True après 1er fetch_balance réussi

        # Phase 2 : cooldown anti-churning
        self._last_close_time: dict[str, datetime] = {}  # {futures_sym: timestamp}

        # Réconciliation au boot : flag pour adapter les messages kill switch
        self._is_reconciling: bool = False
        self._reconciliation_pnl: float = 0.0
        self._reconciliation_count: int = 0

        # Sprint 45 : persistance live trades en DB
        self._db: Any = None

        # P0-CR-1 Audit : callback pour sauvegarde immédiate après events critiques
        self._state_save_callback: Any = None  # async callable(executor, risk_manager)

    # ─── Properties ────────────────────────────────────────────────────

    @property
    def strategy_name(self) -> str | None:
        return self._strategy_name

    @property
    def _log_prefix(self) -> str:
        return f"Executor[{self._strategy_name}]" if self._strategy_name else "Executor"

    @property
    def is_enabled(self) -> bool:
        return self._config.secrets.live_trading

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def risk_manager(self) -> LiveRiskManager:
        return self._risk_manager

    @property
    def position(self) -> LivePosition | None:
        """Backward compat : première position ou None."""
        if not self._positions:
            return None
        return next(iter(self._positions.values()))

    @property
    def positions(self) -> list[LivePosition]:
        """Toutes les positions ouvertes."""
        return list(self._positions.values())

    @property
    def exchange_balance(self) -> float | None:
        """Dernier solde connu sur l'exchange (USDT total)."""
        return self._exchange_balance

    # Sandbox Bitget supprimé (cassé, ccxt #25523) — mainnet only

    def set_db(self, db: Any) -> None:
        """Injecte la DB pour persister les live trades (Sprint 45)."""
        self._db = db

    def set_state_save_callback(self, callback: Any) -> None:
        """Enregistre une callback async pour sauvegarde immédiate (P0-CR-1 Audit)."""
        self._state_save_callback = callback

    async def _save_state_now(self) -> None:
        """Déclenche une sauvegarde immédiate de l'état si callback enregistrée."""
        if self._state_save_callback:
            try:
                await self._state_save_callback(self, self._risk_manager)
            except Exception as e:
                logger.warning("{}: échec save state immédiat: {}", self._log_prefix, e)

    # ─── Order History (Sprint 32) ────────────────────────────────────

    def _record_order(
        self,
        order_type: str,
        symbol: str,
        side: str,
        quantity: float,
        order_result: dict,
        strategy_name: str = "",
        context: str = "",
        paper_price: float = 0.0,
    ) -> None:
        """Enregistre un ordre reussi dans l'historique (FIFO, max 200)."""
        self._order_history.appendleft({
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "order_type": order_type,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "filled": float(order_result.get("filled") or 0),
            "average_price": float(order_result.get("average") or 0),
            "order_id": order_result.get("id", ""),
            "status": order_result.get("status", ""),
            "strategy_name": strategy_name,
            "context": context,
            "paper_price": paper_price,
        })

    def _update_order_price(
        self,
        order_id: str,
        real_price: float,
        fee: float | None = None,
    ) -> None:
        """Patche le prix reel et la fee dans l'historique pour un order_id donne.

        Appele apres _fetch_fill_price() pour retropropa le prix de fill Bitget
        dans l'enregistrement cree par _record_order() (qui a souvent average=0).
        """
        if not order_id or real_price <= 0:
            return
        for record in self._order_history:
            if record.get("order_id") == order_id:
                record["average_price"] = real_price
                if fee is not None:
                    record["fee"] = fee
                return

    # ─── Live Trade Persistence (Sprint 45) ──────────────────────────

    async def _persist_live_trade(
        self,
        trade_type: str,
        symbol: str,
        side: str,
        direction: str,
        quantity: float,
        price: float,
        strategy_name: str = "",
        order_id: str = "",
        fee: float = 0.0,
        pnl: float | None = None,
        pnl_pct: float | None = None,
        leverage: int | None = None,
        grid_level: int | None = None,
        context: str = "",
        intent_timestamp: datetime | None = None,
        intent_price: float | None = None,
        requested_quantity: float | None = None,
        order_status: str = "filled",
    ) -> None:
        """Persiste un trade live en DB (best-effort, pas de crash si DB absente)."""
        if self._db is None:
            return
        try:
            fill_timestamp = datetime.now(tz=timezone.utc)
            requested = requested_quantity if requested_quantity is not None else quantity
            fill_ratio = quantity / requested if requested and requested > 0 else None
            latency_ms = (
                (fill_timestamp - intent_timestamp).total_seconds() * 1000
                if intent_timestamp is not None else None
            )
            slippage_pct = (
                (price - intent_price) / intent_price * 100
                if intent_price is not None and intent_price > 0 else None
            )
            await self._db.insert_live_trade({
                "timestamp": fill_timestamp.isoformat(),
                "strategy_name": strategy_name or self._strategy_name or "",
                "symbol": symbol,
                "direction": direction,
                "trade_type": trade_type,
                "side": side,
                "quantity": quantity,
                "price": price,
                "order_id": order_id,
                "fee": fee,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "leverage": leverage,
                "grid_level": grid_level,
                "context": context,
                "intent_timestamp": intent_timestamp.isoformat() if intent_timestamp else None,
                "intent_price": intent_price,
                "requested_quantity": requested,
                "filled_quantity": quantity,
                "fill_timestamp": fill_timestamp.isoformat(),
                "latency_ms": latency_ms,
                "slippage_pct": slippage_pct,
                "fill_ratio": fill_ratio,
                "order_status": order_status,
            })
        except Exception as e:
            logger.warning("Executor: échec persist live trade: {}", e)

    # ─── Lifecycle ─────────────────────────────────────────────────────

    def _create_exchange(self) -> Any:
        """Crée l'instance ccxt Pro Bitget. Isolé pour faciliter le mock en tests."""
        import ccxt.pro as ccxtpro

        if self._strategy_name:
            api_key, secret, passphrase = self._config.get_executor_keys(
                self._strategy_name,
            )
        else:
            api_key = self._config.secrets.bitget_api_key
            secret = self._config.secrets.bitget_secret
            passphrase = self._config.secrets.bitget_passphrase

        return ccxtpro.bitget({
            "apiKey": api_key,
            "secret": secret,
            "password": passphrase,
            "enableRateLimit": True,
            "options": {"defaultType": "swap"},
            "sandbox": False,  # Sandbox Bitget cassé (ccxt #25523) — mainnet only
        })

    async def start(self) -> None:
        """Initialise l'exchange ccxt Pro, réconcilie, lance la surveillance."""
        self._exchange = self._create_exchange()

        try:
            # 1. Charger les marchés (min_order_size, tick_size réels)
            self._markets = await self._exchange.load_markets()
            logger.info("{}: {} marchés chargés", self._log_prefix, len(self._markets))

            # 2. Fetch balance pour le capital initial
            balance = await self._exchange.fetch_balance({
                "type": "swap",
            })
            coin = "USDT"
            free = float(balance.get("free", {}).get(coin, 0))
            total = float(balance.get("total", {}).get(coin, 0))
            self._risk_manager.set_initial_capital(total)
            self._exchange_balance = total
            logger.info(
                "{}: balance USDT — libre={:.2f}, total={:.2f}",
                self._log_prefix, free, total,
            )

            # 3. Setup leverage pour les symboles configurés
            # Multi-executor : uniquement les assets de SA stratégie
            _per_asset_filter: set[str] | None = None
            if self._strategy_name:
                strat_cfg = getattr(
                    self._config.strategies, self._strategy_name, None,
                )
                if strat_cfg and hasattr(strat_cfg, "per_asset"):
                    _per_asset_filter = set(strat_cfg.per_asset.keys())

            active_symbols: set[str] = set()
            for asset in self._config.assets:
                if _per_asset_filter is not None and asset.symbol not in _per_asset_filter:
                    continue
                try:
                    futures_sym = to_futures_symbol(asset.symbol)
                    leverage = self._get_leverage_for_symbol(asset.symbol)
                    await self._setup_leverage_and_margin(futures_sym, leverage=leverage)
                    active_symbols.add(asset.symbol)
                except Exception as e:
                    logger.warning(
                        "{}: setup échoué pour {} — désactivé: {}",
                        self._log_prefix, asset.symbol, e,
                    )

            if self._selector:
                self._selector.set_active_symbols(active_symbols)

            # 3b. Résumé divergences leverage au boot
            n_configured = len(active_symbols)
            n_divergent = len(self._leverage_divergent)
            logger.info(
                "{}: {} assets configurés, {} leverage OK, {} positions avec leverage divergent (gardé ancien leverage)",
                self._log_prefix, n_configured, n_configured - n_divergent, n_divergent,
            )
            if self._leverage_divergent:
                details = ", ".join(
                    f"{sym.split(':')[0]} ({act}x\u2192{tgt}x)"
                    for sym, (act, tgt) in self._leverage_divergent.items()
                )
                await self._notifier.notify_leverage_divergence(
                    self._strategy_name or "Executor", details,
                )

            # 4. Réconciliation au boot
            await self._reconcile_on_boot()

            # 5. Lancer la surveillance
            self._running = True
            self._connected = True
            self._watch_task = asyncio.create_task(self._watch_orders_loop())
            self._poll_task = asyncio.create_task(self._poll_positions_loop())
            self._balance_task = asyncio.create_task(self._balance_refresh_loop())

            logger.info(
                "Executor: démarré en mode MAINNET ({} symboles actifs)",
                len(active_symbols),
            )

        except Exception as e:
            logger.error("Executor: échec démarrage: {}", e)
            self._connected = False
            raise

    async def stop(self) -> None:
        """Arrête la surveillance. NE ferme PAS les positions (TP/SL restent)."""
        self._running = False

        for task in (self._watch_task, self._poll_task, self._balance_task, self._exit_check_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        if self._exchange:
            try:
                await self._exchange.close()
            except Exception as e:
                logger.warning("{}: erreur fermeture exchange: {}", self._log_prefix, e)

        self._connected = False
        logger.info("{}: arrêté (positions TP/SL restent sur exchange)", self._log_prefix)

    # ─── Balance refresh ────────────────────────────────────────────────

    async def refresh_balance(self) -> float | None:
        """Fetch le solde exchange et met à jour _exchange_balance.

        Log un WARNING si le solde change de plus de 10%.
        Retourne le nouveau solde ou None si échec.
        """
        if not self._exchange:
            return None
        try:
            balance = await self._exchange.fetch_balance({"type": "swap"})
            new_total = float(balance.get("total", {}).get("USDT", 0))
            old_total = self._exchange_balance

            if old_total is not None and old_total > 0:
                change_pct = abs(new_total - old_total) / old_total * 100
                if change_pct > 10:
                    logger.warning(
                        "Executor: balance changé de {:.1f}% ({:.2f} → {:.2f} USDT)",
                        change_pct, old_total, new_total,
                    )

            self._exchange_balance = new_total
            # Phase 1 : reset pending tracking après reconciliation balance
            self._balance_bootstrapped = True
            if not self._pending_levels and not self._pending_entry_orders:
                self._pending_notional = 0.0
            return new_total
        except Exception as e:
            logger.warning("Executor: échec refresh balance: {}", e)
            return None

    async def _balance_refresh_loop(self) -> None:
        """Boucle périodique de refresh du solde (toutes les 5 min)."""
        snapshot_counter = 0
        # Persister en DB toutes les heures (~12 itérations de 5 min)
        snapshot_db_interval = max(1, 3600 // self._balance_refresh_interval)
        while self._running:
            await asyncio.sleep(self._balance_refresh_interval)
            if not self._running:
                break
            new_balance = await self.refresh_balance()
            # P1 Audit : snapshot pour kill switch global live (drawdown 24h)
            if new_balance is not None:
                self._risk_manager.record_balance_snapshot(new_balance)
                # Sprint 46 : persister en DB toutes les heures
                snapshot_counter += 1
                if snapshot_counter >= snapshot_db_interval:
                    snapshot_counter = 0
                    await self._persist_balance_snapshot(new_balance)
                # Sprint F : alertes margin proximity + funding extremes
                await self._check_margin_proximity(new_balance)
            await self._check_funding_rates()

    async def _persist_balance_snapshot(self, balance: float) -> None:
        """Persiste un snapshot de balance en DB (best-effort, Sprint 46)."""
        if self._db is None:
            return
        try:
            await self._db.insert_balance_snapshot({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "strategy_name": self._strategy_name or "default",
                "balance": balance,
                "unrealized_pnl": 0,
                "margin_used": 0,
                "equity": balance,
            })
        except Exception as e:
            logger.warning("{}: échec snapshot balance DB: {}", self._log_prefix, e)

    # ─── Alertes opérationnelles (Sprint F) ──────────────────────────────

    async def _check_margin_proximity(self, balance: float) -> None:
        """Alerte si la marge utilisée dépasse _MARGIN_ALERT_THRESHOLD du solde."""
        if balance <= 0:
            return
        try:
            leverage = self._config.risk.position.default_leverage
            # Marge grids : avg_entry * qty / leverage par cycle
            grid_margin = sum(
                gs.avg_entry_price * gs.total_quantity / max(gs.leverage, 1)
                for gs in self._grid_states.values()
            )
            # Marge positions mono
            mono_margin = sum(
                pos.entry_price * pos.quantity / max(leverage, 1)
                for pos in self._positions.values()
            )
            total_margin = grid_margin + mono_margin + self._pending_notional
            ratio = total_margin / balance
            if ratio > _MARGIN_ALERT_THRESHOLD:
                detail = (
                    f"marge {total_margin:.0f}/{balance:.0f} USDT "
                    f"({ratio * 100:.0f}%) [{self._strategy_name or 'executor'}]"
                )
                logger.warning(
                    "{}: margin proximity {:.0f}%", self._log_prefix, ratio * 100,
                )
                await self._notifier.notify_anomaly(AnomalyType.MARGIN_PROXIMITY, detail)
        except Exception as e:
            logger.debug("{}: erreur check_margin_proximity: {}", self._log_prefix, e)

    async def _check_funding_rates(self) -> None:
        """Alerte si un funding rate dépasse _FUNDING_ALERT_THRESHOLD en valeur absolue."""
        if self._data_engine is None:
            return
        try:
            # Filtrer les assets si l'executor est dédié à une stratégie (Sprint F)
            # Évite de taguer DYDX [grid_atr] si non configuré dans grid_atr
            watched = None
            if self._strategy_name and self._strategy_name in self._strategies:
                strat = self._strategies[self._strategy_name]
                # Les stratégies grid utilisent 'per_asset' dans leur config
                if hasattr(strat._config, "per_asset"):
                    watched = set(strat._config.per_asset.keys())
                # Fallback pour d'autres types de config (si existants)
                elif hasattr(strat._config, "watched_symbols"):
                    watched = set(strat._config.watched_symbols)

            for asset in self._config.assets:
                # Si watched est défini, ignorer les assets hors whitelist
                if watched is not None and asset.symbol not in watched:
                    continue

                rate = self._data_engine.get_funding_rate(asset.symbol)
                if rate is None:
                    continue
                if abs(rate) > _FUNDING_ALERT_THRESHOLD:
                    detail = (
                        f"{asset.symbol} funding={rate:+.3f}% "
                        f"[{self._strategy_name or 'executor'}]"
                    )
                    logger.warning(
                        "{}: funding extrême {} {:.3f}%",
                        self._log_prefix, asset.symbol, rate,
                    )
                    await self._notifier.notify_anomaly(AnomalyType.FUNDING_ALERT, detail)
        except Exception as e:
            logger.debug("{}: erreur check_funding_rates: {}", self._log_prefix, e)

    # ─── Balance bootstrap ──────────────────────────────────────────────

    async def _ensure_balance(self) -> float:
        """Retourne le solde Bitget disponible, avec fetch si pas encore initialisé."""
        if not self._balance_bootstrapped or self._exchange_balance is None:
            try:
                balance_info = await self._exchange.fetch_balance({"type": "swap"})
                self._exchange_balance = float(
                    balance_info.get("total", {}).get("USDT", 0),
                )
                self._balance_bootstrapped = True
                logger.info(
                    "Executor: balance bootstrappée: {:.2f} USDT", self._exchange_balance,
                )
            except Exception as e:
                logger.warning("Executor: échec bootstrap balance: {}", e)
                return 0.0
        return max((self._exchange_balance or 0.0) - self._pending_notional, 0.0)

    def _get_strategy_nb_assets(self, strategy_name: str) -> int:
        """Retourne le nombre d'assets configurés (per_asset) pour une stratégie.

        Utilisé pour diviser le capital disponible par asset, afin qu'un seul
        asset ne consomme pas toute la marge avant que les autres ne triggent.
        Retourne 1 si pas de per_asset (comportement conservateur).
        """
        strategy = self._strategies.get(strategy_name)
        if not strategy:
            return 1
        per_asset = getattr(strategy._config, "per_asset", None)
        if per_asset and isinstance(per_asset, dict) and len(per_asset) > 0:
            return len(per_asset)
        return 1

    @staticmethod
    def _get_per_asset_float(strategy: Any, symbol: str, param: str, default: float) -> float:
        """Résout un paramètre float pour un symbol (avec override per_asset)."""
        per_asset = getattr(strategy._config, "per_asset", {})
        if isinstance(per_asset, dict):
            overrides = per_asset.get(symbol, {})
            if isinstance(overrides, dict) and param in overrides:
                try:
                    return float(overrides[param])
                except (TypeError, ValueError):
                    pass
        return default

    # ─── Setup ─────────────────────────────────────────────────────────

    async def _setup_leverage_and_margin(
        self, futures_symbol: str, leverage: int | None = None,
    ) -> None:
        """Set leverage et margin mode, seulement s'il n'y a pas de position ouverte."""
        positions = await self._fetch_positions_safe(futures_symbol)
        open_positions = [p for p in positions if float(p.get("contracts", 0)) > 0]
        has_open = bool(open_positions)

        if leverage is None:
            leverage = self._config.risk.position.default_leverage
        margin_mode = self._config.risk.margin.mode  # "cross" ou "isolated"

        if has_open:
            # Détecter divergence entre leverage en cours et leverage config
            for p in open_positions:
                actual_lev = p.get("leverage")
                if actual_lev is not None:
                    actual_lev = int(float(actual_lev))
                    if actual_lev != leverage:
                        self._leverage_divergent[futures_symbol] = (actual_lev, leverage)
                        spot_sym = futures_symbol.split(":")[0]
                        logger.warning(
                            "{}: DIVERGENCE LEVERAGE — {} position ouverte à {}x, config = {}x",
                            self._log_prefix, spot_sym, actual_lev, leverage,
                        )
            logger.warning(
                "Executor: position ouverte détectée — leverage/margin inchangés",
            )
            return

        # Position mode : one-way (pas de hedge long/short séparé)
        # Forcer l'option ccxt pour que create_order n'envoie pas tradeSide
        self._exchange.options["hedged"] = False
        try:
            await self._exchange.set_position_mode(
                False, futures_symbol,
            )
            logger.info("Executor: position mode set à 'one-way' pour {}", futures_symbol)
        except Exception as e:
            # Bitget renvoie une erreur si le mode est déjà celui demandé
            logger.debug("Executor: set_position_mode: {}", e)

        try:
            await self._exchange.set_leverage(
                leverage, futures_symbol,
            )
            self._leverage_applied[futures_symbol] = leverage
            logger.info("Executor: leverage set à {}x pour {}", leverage, futures_symbol)
        except Exception as e:
            logger.warning("Executor: impossible de set leverage: {}", e)

        try:
            await self._exchange.set_margin_mode(
                margin_mode, futures_symbol,
            )
            logger.info("Executor: margin mode set à '{}' pour {}", margin_mode, futures_symbol)
        except Exception as e:
            # Bitget renvoie une erreur si le mode est déjà celui demandé
            logger.debug("Executor: set_margin_mode: {}", e)

    # ─── Exit monitor autonome ─────────────────────────────────────────

    _EXIT_CHECK_INTERVAL = 60  # secondes

    def set_data_engine(self, data_engine: DataEngine) -> None:
        """Enregistre le DataEngine pour les checks TP/SL autonomes."""
        self._data_engine = data_engine

    def set_strategies(
        self,
        strategies: dict[str, BaseGridStrategy],
        simulator: Any = None,
    ) -> None:
        """Enregistre les instances de stratégie et le Simulator (source indicateurs).

        P0-RC-1 Audit : deep copy des stratégies pour que l'Executor ait ses
        propres instances de config, isolées du Simulator (Paper Runner).
        Évite les race conditions sur strategy._config lors des per-asset overrides.
        """
        source = (
            {k: v for k, v in strategies.items() if k == self._strategy_name}
            if self._strategy_name
            else strategies
        )
        self._strategies = {}
        self._effective_strategies.clear()
        for name, strat in source.items():
            strat_copy = copy.copy(strat)  # shallow copy (strategy is stateless)
            if hasattr(strat._config, "model_copy"):
                strat_copy._config = strat._config.model_copy(deep=True)
            else:
                strat_copy._config = copy.deepcopy(strat._config)
            self._strategies[name] = strat_copy
        self._simulator = simulator
        logger.info(
            "{}: {} stratégies enregistrées pour exit autonome",
            self._log_prefix, len(self._strategies),
        )

    async def start_exit_monitor(self) -> None:
        """Démarre la boucle de vérification autonome des TP/SL."""
        if self._data_engine is None:
            logger.warning("{}: pas de DataEngine, exit monitor désactivé", self._log_prefix)
            return
        if not self._strategies:
            logger.warning("{}: pas de stratégies, exit monitor désactivé", self._log_prefix)
            return
        self._exit_check_task = asyncio.create_task(
            self._exit_monitor_loop(), name=f"executor_exit_monitor_{self._strategy_name or 'default'}",
        )
        logger.info("{}: exit monitor autonome démarré", self._log_prefix)

    async def _exit_monitor_loop(self) -> None:
        """Vérifie périodiquement si les positions live doivent être fermées."""
        while self._running:
            try:
                await asyncio.sleep(self._EXIT_CHECK_INTERVAL)
                if not self._running or not self._connected:
                    continue
                if self._grid_states:
                    logger.debug(
                        "Exit monitor: check {} positions ({})",
                        len(self._grid_states),
                        list(self._grid_states.keys()),
                    )
                # Mission 2026-03-06 : Surveiller les positions sans SL
                await self._check_missing_sl()
                await self._check_pending_entry_fills()
                await self._check_all_live_exits()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Executor: erreur exit monitor: {}", e)

    async def _check_all_live_exits(self) -> None:
        """Vérifie les conditions de sortie pour TOUTES les positions grid live."""
        for futures_sym in list(self._grid_states.keys()):
            try:
                await self._check_grid_exit(futures_sym)
            except Exception as e:
                logger.error("Executor: erreur check exit {}: {}", futures_sym, e)

    # ─── Entrées autonomes (Phase 1) ─────────────────────────────────────

    async def _on_candle(self, symbol: str, timeframe: str, candle: Candle) -> None:
        """Évalue les entrées grid sur chaque candle (autonome, sans dépendre du paper)."""
        if not self._running or not self._connected:
            return

        for strategy_name, strategy in self._strategies.items():
            # An entry must be explicitly authorised by the strategy universe.
            # ``_get_effective_strategy`` intentionally falls back to the base
            # configuration when no override exists, but that fallback must not
            # turn every DataEngine symbol into a live trading candidate.
            config = getattr(strategy, "_config", None)
            per_asset = getattr(config, "per_asset", {})
            if isinstance(per_asset, dict) and per_asset and symbol not in per_asset:
                logger.debug(
                    "Executor entry: {} {} outside per_asset universe, skip",
                    strategy_name, symbol,
                )
                continue

            # The AdaptiveSelector is an additional runtime gate.  Do not
            # evaluate or refresh pending entries for a symbol it rejects.
            selector = getattr(self, "_selector", None)
            if selector and not selector.is_allowed(strategy_name, symbol):
                logger.debug(
                    "Executor entry: {} {} rejected by selector, skip",
                    strategy_name, symbol,
                )
                continue

            effective_strategy = self._get_effective_strategy(
                strategy_name, symbol,
            )
            strat_tf = getattr(effective_strategy._config, "timeframe", "1h")
            if timeframe != strat_tf:
                continue

            futures_sym = to_futures_symbol(symbol)

            # Phase 2 : cooldown anti-churning
            raw_cd = getattr(effective_strategy._config, "cooldown_candles", 0)
            cooldown = raw_cd if isinstance(raw_cd, (int, float)) else 0
            if cooldown > 0 and futures_sym not in self._grid_states:
                if futures_sym in self._last_close_time:
                    from backend.strategies.base_grid import TF_SECONDS
                    tf_seconds = TF_SECONDS.get(strat_tf, 3600)
                    elapsed = (candle.timestamp - self._last_close_time[futures_sym]).total_seconds()
                    if elapsed < cooldown * tf_seconds:
                        logger.debug(
                            "Executor entry: {} en cooldown ({:.0f}s/{:.0f}s), skip",
                            futures_sym, elapsed, cooldown * tf_seconds,
                        )
                        continue

            # Skip si grille pleine
            existing_state = self._grid_states.get(futures_sym)
            filled_levels: set[int] = set()
            if existing_state:
                filled_levels = {p.level for p in existing_state.positions}
                if len(existing_state.positions) >= effective_strategy.max_positions:
                    continue

            # SOURCE UNIQUE : lire les indicateurs depuis le runner paper
            ctx = (
                self._simulator.get_runner_context(strategy_name, symbol)
                if self._simulator
                else None
            )
            if ctx is None:
                logger.debug(
                    "Executor entry: pas de contexte pour {} {} — skip",
                    strategy_name, symbol,
                )
                continue

            # Vérifier que les indicateurs essentiels sont présents
            tf_indicators = ctx.indicators.get(strat_tf, {})
            if not tf_indicators.get("sma") or not tf_indicators.get("close"):
                logger.debug(
                    "Executor entry: indicateurs incomplets pour {} {}, skip",
                    strategy_name, symbol,
                )
                continue

            # Remplacer le capital par le solde Bitget réel
            available_balance = await self._ensure_balance()
            if available_balance <= 0:
                logger.debug("Executor entry: balance <= 0, skip {}", symbol)
                continue

            # Diviser le capital par le nombre d'assets configurés.
            # Sans ça, le premier asset à trigger ses N levels peut consommer
            # toute la marge (ex: SOL prend 90% du compte sur 9 assets).
            nb_assets = self._get_strategy_nb_assets(strategy_name)
            allocated_balance = available_balance / nb_assets

            from backend.strategies.base import StrategyContext

            ctx = StrategyContext(
                symbol=ctx.symbol,
                timestamp=ctx.timestamp,
                candles=ctx.candles,
                indicators=ctx.indicators,
                current_position=ctx.current_position,
                capital=allocated_balance,
                config=ctx.config,
                extra_data=ctx.extra_data,
            )

            # Construire GridState depuis les positions LIVE
            grid_state = self._live_state_to_grid_state(futures_sym)

            # Evaluate with the complete WFO/per-asset configuration.
            _min_atr_effective = getattr(
                effective_strategy._config, "min_atr_pct", 0.0,
            )

            try:
                levels = effective_strategy.compute_grid(ctx, grid_state)
            except Exception as e:
                logger.error(
                    "Executor entry: erreur compute_grid {} {}: {}",
                    strategy_name, symbol, e,
                )
                continue

            if not levels:
                _close = tf_indicators.get("close", float("nan"))
                _sma = tf_indicators.get("sma", float("nan"))
                _atr = tf_indicators.get("atr", float("nan"))
                _atr_pct = _atr / _close * 100 if _close > 0 else float("nan")
                logger.debug(
                    "Executor entry: {} {} — pas de signal (close={:.2f}, sma={:.2f},"
                    " atr_pct={:.2f}%, min_atr={}%)",
                    strategy_name, symbol, _close, _sma, _atr_pct, _min_atr_effective,
                )
                continue

            grid_leverage = self._get_grid_leverage(strategy_name, symbol)

            # Synchroniser les limit orders avec les niveaux de grille actuels
            await self._sync_entry_limits(
                futures_sym, strategy_name, effective_strategy, levels,
                filled_levels, grid_leverage,
                allocated_balance, available_balance,
            )

    # ─── Limit order management ──────────────────────────────────────────

    async def _sync_entry_limits(
        self,
        futures_sym: str,
        strategy_name: str,
        strategy: Any,
        levels: list,
        filled_levels: set[int],
        grid_leverage: int,
        allocated_balance: float,
        available_balance: float,
    ) -> None:
        """Synchronise les limit orders d'entrée avec les niveaux de grille.

        Pour chaque niveau :
        - Si un limit order existe au bon prix : ne rien faire
        - Si le prix a dérivé > _LIMIT_PRICE_DRIFT_PCT : cancel/replace
        - Si pas de limit order : en placer un
        Annule les orders dont le niveau n'existe plus.
        """
        desired: dict[int, Any] = {}
        for level in levels:
            if level.index not in filled_levels:
                desired[level.index] = level

        existing = self._pending_entry_orders.get(futures_sym, {})

        # 1. Cancel les orders dont le niveau n'existe plus
        for level_idx in list(existing.keys()):
            if level_idx not in desired:
                await self._cancel_pending_entry(futures_sym, level_idx, "level_removed")

        # 2. Cancel/replace si le prix a dérivé
        for level_idx, level in desired.items():
            if level_idx in self._pending_entry_orders.get(futures_sym, {}):
                old = self._pending_entry_orders[futures_sym][level_idx]
                drift = abs(old.entry_price - level.entry_price) / level.entry_price
                if drift > _LIMIT_PRICE_DRIFT_PCT:
                    cancelled = await self._cancel_pending_entry(
                        futures_sym, level_idx, "price_drift",
                    )
                    if not cancelled:
                        # The exchange state is uncertain (or the old order filled).
                        # Never place a replacement that could double the exposure.
                        continue
                else:
                    continue  # Ordre toujours valide

            # 3. Placer un nouveau limit order
            quantity = (
                level.size_fraction * allocated_balance * grid_leverage
            ) / level.entry_price
            quantity = self._round_quantity(quantity, futures_sym)
            if quantity <= 0:
                continue

            # Margin guard (même logique que Sprint 56)
            level_margin = level.size_fraction * allocated_balance
            max_margin_ratio = getattr(self._config.risk, "max_margin_ratio", 0.70)
            if not isinstance(max_margin_ratio, (int, float)):
                max_margin_ratio = 0.70
            if available_balance > 0:
                existing_margin = sum(
                    gs.avg_entry_price * gs.total_quantity / max(gs.leverage, 1)
                    for gs in self._grid_states.values()
                )
                total_margin_used = existing_margin + self._pending_notional
                if (total_margin_used + level_margin) / available_balance > max_margin_ratio:
                    logger.warning(
                        "Executor: margin guard {:.0f}% ({:.0f}/{:.0f}) — skip {} level {}",
                        max_margin_ratio * 100,
                        total_margin_used + level_margin, available_balance,
                        futures_sym, level.index,
                    )
                    continue

            try:
                await self._place_grid_limit_order(
                    futures_sym, strategy_name, level,
                    quantity, grid_leverage, level_margin,
                )
            except Exception as e:
                logger.error(
                    "Executor entry: erreur limit {} {} level {}: {}",
                    level.direction, futures_sym, level.index, e,
                )

    async def _cancel_pending_entry(
        self, futures_sym: str, level_idx: int, reason: str,
    ) -> bool:
        """Annule un limit order d'entrée en attente.

        Gère la race condition : si l'ordre a été rempli entre-temps,
        traite le fill au lieu de cancel.

        Returns True only when it is safe to place a replacement order.
        """
        pending = self._pending_entry_orders.get(futures_sym, {}).get(level_idx)
        if pending is None:
            return True

        try:
            order = await self._exchange.fetch_order(pending.order_id, futures_sym)
            status = order.get("status")
            filled_qty = float(order.get("filled") or 0)
            if status in ("closed", "filled") or filled_qty > 0:
                # Rempli (totalement ou partiellement) entre-temps — traiter
                # l'exposition réelle avant toute tentative de remplacement.
                avg_price = float(order.get("average") or pending.entry_price)
                if status in ("closed", "filled") and filled_qty <= 0:
                    filled_qty = pending.quantity
                fee_info = order.get("fee") or {}
                fee = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else 0.0
                await self._process_entry_fill(futures_sym, pending, avg_price, filled_qty, fee)
                return False
            if status in ("canceled", "cancelled", "expired", "rejected"):
                self._remove_pending_tracking(futures_sym, pending)
                await self._persist_unfilled_pending(pending, status, reason)
                return True

            # Annuler l'ordre
            cancelled_order = await self._exchange.cancel_order(
                pending.order_id, futures_sym,
            )
            cancel_filled = float((cancelled_order or {}).get("filled") or 0)
            if cancel_filled > 0:
                avg_price = float(
                    (cancelled_order or {}).get("average") or pending.entry_price
                )
                fee_info = (cancelled_order or {}).get("fee") or {}
                fee = float(fee_info.get("cost") or 0)
                await self._process_entry_fill(
                    futures_sym, pending, avg_price, cancel_filled, fee,
                )
                return False
            logger.info(
                "Executor: limit entry cancelled {} lv{} ({})",
                futures_sym, level_idx, reason,
            )
        except Exception as e:
            logger.warning(
                "Executor: cancel pending entry {} lv{} incertain, tracking conservé: {}",
                futures_sym, level_idx, e,
            )
            return False

        self._remove_pending_tracking(futures_sym, pending)
        await self._persist_unfilled_pending(pending, "cancelled", reason)
        return True

    async def _persist_unfilled_pending(
        self,
        pending: PendingEntryOrder,
        status: str,
        reason: str,
    ) -> None:
        """Persist a confirmed missed limit fill for execution calibration."""
        await self._persist_live_trade(
            "entry_unfilled",
            pending.futures_sym,
            pending.side,
            pending.direction,
            0.0,
            pending.entry_price,
            strategy_name=pending.strategy_name,
            order_id=pending.order_id,
            grid_level=pending.level_index,
            context=f"grid_limit_{reason}",
            intent_timestamp=pending.placed_at,
            intent_price=pending.entry_price,
            requested_quantity=pending.quantity,
            order_status=status,
        )

    def _remove_pending_tracking(
        self,
        futures_sym: str,
        pending: PendingEntryOrder,
    ) -> bool:
        """Remove a pending order only if the tracked order id still matches.

        A cancelled order may fill after a replacement was installed at the
        same logical level. Matching by order id prevents that late fill from
        deleting the replacement and corrupting pending margin accounting.
        """
        sym_orders = self._pending_entry_orders.get(futures_sym)
        if not sym_orders:
            return False
        current = sym_orders.get(pending.level_index)
        if current is None or current.order_id != pending.order_id:
            return False

        sym_orders.pop(pending.level_index, None)
        if not sym_orders:
            self._pending_entry_orders.pop(futures_sym, None)
        self._pending_notional = max(
            0.0, self._pending_notional - pending.level_margin,
        )
        return True

    def _get_effective_strategy(
        self,
        strategy_name: str,
        symbol: str,
    ) -> Any:
        """Return an isolated strategy with all per-asset parameters applied."""
        cache_key = (strategy_name, symbol)
        cached = self._effective_strategies.get(cache_key)
        if cached is not None:
            return cached

        strategy = self._strategies.get(strategy_name)
        if strategy is None:
            return None
        config = getattr(strategy, "_config", None)
        per_asset = getattr(config, "per_asset", {})
        overrides = (
            per_asset.get(symbol, {})
            if isinstance(per_asset, dict)
            else {}
        )
        if not isinstance(overrides, dict) or not overrides:
            effective = strategy
        else:
            model_copy = getattr(config, "model_copy", None)
            if not callable(model_copy):
                effective = strategy
            else:
                effective_config = model_copy(
                    deep=True,
                    update={**overrides, "per_asset": {}},
                )
                effective = strategy.__class__(effective_config)

        self._effective_strategies[cache_key] = effective
        return effective

    async def _place_grid_limit_order(
        self,
        futures_sym: str,
        strategy_name: str,
        level: Any,
        quantity: float,
        grid_leverage: int,
        level_margin: float,
    ) -> PendingEntryOrder | None:
        """Place un limit order à un niveau de grille.

        Si l'ordre est rempli immédiatement (prix déjà au niveau),
        traite le fill directement. Sinon, stocke en pending.
        """
        is_first_level = (
            futures_sym not in self._grid_states
            and futures_sym not in self._pending_entry_orders
        )

        # ── Guards 1er niveau (identiques à _open_grid_position_unlocked) ──
        if is_first_level:
            # Exchange position guard
            try:
                positions = await self._fetch_positions_safe(futures_sym)
                has_exchange_position = any(
                    float(p.get("contracts", 0)) > 0 for p in positions
                )
                if has_exchange_position:
                    logger.warning(
                        "Executor: position {} déjà sur exchange — limit skip",
                        futures_sym,
                    )
                    return None
            except Exception as e:
                logger.warning("Executor: check position exchange {}: {}", futures_sym, e)

            # Max live grids guard
            max_live_grids_raw = getattr(self._config.risk, "max_live_grids", 4)
            max_live_grids = max_live_grids_raw if isinstance(max_live_grids_raw, int) else 4
            # Union des symboles : un symbole avec des niveaux remplis ET pending
            # ne compte qu'une seule grille (Bug 3 fix)
            active_grids = len(
                set(self._grid_states.keys()) | set(self._pending_entry_orders.keys())
            )
            if active_grids >= max_live_grids:
                logger.warning(
                    "Executor: max grids live atteint ({}/{}), limit {} skip",
                    active_grids, max_live_grids, futures_sym,
                )
                return None

            # Leverage setup
            if self._leverage_applied.get(futures_sym) != grid_leverage:
                try:
                    await self._exchange.set_leverage(grid_leverage, futures_sym)
                    self._leverage_applied[futures_sym] = grid_leverage
                    logger.info(
                        "Executor: leverage grid set a {}x pour {}",
                        grid_leverage, futures_sym,
                    )
                except Exception as e:
                    logger.warning("Executor: set leverage grid: {}", e)

            # Pre-trade check
            balance = await self._exchange.fetch_balance({"type": "swap"})
            free = float(balance.get("free", {}).get("USDT", 0))
            total = float(balance.get("total", {}).get("USDT", 0))

            ok, reason = self._risk_manager.pre_trade_check(
                futures_sym, level.direction, quantity,
                level.entry_price, free, total,
                leverage_override=grid_leverage,
            )
            if not ok:
                logger.warning("Executor: grid limit rejeté — {}", reason)
                return None
        else:
            # Niveaux 2+ : vérifier kill switch
            if self._risk_manager.is_kill_switch_triggered:
                logger.warning(
                    "Executor: kill switch actif, limit {} lv{} skip",
                    futures_sym, level.index,
                )
                return None

        # ── Placer le limit order ──
        side = "buy" if level.direction == Direction.LONG else "sell"
        try:
            entry_order = await self._exchange.create_order(
                futures_sym, "limit", side, quantity, level.entry_price,
            )
            self._record_order(
                "entry_limit", futures_sym, side, quantity, entry_order,
                strategy_name, "grid_limit", paper_price=level.entry_price,
            )
        except Exception as e:
            logger.error("Executor: échec grid limit entry: {}", e)
            raise

        order_id = entry_order.get("id", "")
        order_status = entry_order.get("status", "")
        filled_qty = float(entry_order.get("filled") or 0)

        await asyncio.sleep(_ORDER_DELAY)

        # Rempli immédiatement ?
        if order_status == "closed" or filled_qty >= quantity * 0.99:
            avg_price_raw = entry_order.get("average")
            entry_fee = 0.0
            if avg_price_raw and float(avg_price_raw) > 0:
                avg_price = float(avg_price_raw)
                fee_info = entry_order.get("fee") or {}
                entry_fee = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else 0.0
            else:
                avg_price, fetched_fee = await self._fetch_fill_price(
                    order_id, futures_sym, level.entry_price,
                )
                entry_fee = fetched_fee if fetched_fee is not None else 0.0

            # Traiter le fill directement
            temp_pending = PendingEntryOrder(
                order_id=order_id,
                futures_sym=futures_sym,
                level_index=level.index,
                entry_price=level.entry_price,
                quantity=filled_qty if filled_qty > 0 else quantity,
                direction=level.direction,
                strategy_name=strategy_name,
                side=side,
                level_margin=level_margin,
            )
            await self._process_entry_fill(
                futures_sym, temp_pending, avg_price,
                filled_qty if filled_qty > 0 else quantity, entry_fee,
            )
            return None

        # Non rempli — stocker en pending
        pending = PendingEntryOrder(
            order_id=order_id,
            futures_sym=futures_sym,
            level_index=level.index,
            entry_price=level.entry_price,
            quantity=quantity,
            direction=level.direction,
            strategy_name=strategy_name,
            side=side,
            level_margin=level_margin,
        )
        if futures_sym not in self._pending_entry_orders:
            self._pending_entry_orders[futures_sym] = {}
        self._pending_entry_orders[futures_sym][level.index] = pending
        self._pending_notional += level_margin

        logger.info(
            "Executor: grid LIMIT {} placed @ {:.4f} for {} lv{} (order={})",
            level.direction, level.entry_price, futures_sym, level.index, order_id,
        )
        return pending

    # ─── GridState factory ────────────────────────────────────────────────

    def _live_state_to_grid_state(
        self, futures_sym: str, current_price: float | None = None,
    ) -> GridState:
        """Construit un GridState depuis les positions live.

        Factorisé pour être partagé entre _check_grid_exit() et _on_candle().
        """
        from backend.strategies.base_grid import GridPosition, GridState

        state = self._grid_states.get(futures_sym)
        if not state or not state.positions:
            return GridState(
                positions=[], avg_entry_price=0, total_quantity=0,
                total_notional=0, unrealized_pnl=0,
            )

        grid_positions = [
            GridPosition(
                level=p.level,
                direction=Direction(state.direction),
                entry_price=p.entry_price,
                quantity=p.quantity,
                entry_time=p.entry_time,
                entry_fee=getattr(p, "entry_fee", 0.0),
            )
            for p in state.positions
        ]

        total_qty = state.total_quantity
        avg_entry = state.avg_entry_price
        total_notional = avg_entry * total_qty

        unrealized = 0.0
        if current_price is not None and total_qty > 0:
            direction = Direction(state.direction)
            if direction == Direction.LONG:
                unrealized = (current_price - avg_entry) * total_qty
            else:
                unrealized = (avg_entry - current_price) * total_qty

        return GridState(
            positions=grid_positions,
            avg_entry_price=avg_entry,
            total_quantity=total_qty,
            total_notional=total_notional,
            unrealized_pnl=unrealized,
        )

    def _record_grid_close(self, futures_sym: str) -> None:
        """Enregistre le close pour le cooldown anti-churning."""
        self._last_close_time[futures_sym] = datetime.now(tz=timezone.utc)
        logger.debug("Executor: cooldown enregistré pour {}", futures_sym)

    async def _check_grid_exit(self, futures_sym: str) -> None:
        """Vérifie si un cycle grid doit être fermé.

        Lit les indicateurs depuis le runner paper (source unique de vérité pour
        la SMA/TP), puis vérifie le TP/SL avec le prix temps réel du DataEngine
        (réplique check_global_tp_sl du backtest). Fallback sur should_close_all()
        pour les cas spéciaux (TP inverse, signal BolTrend, etc.).
        """
        async with self._state_lock:  # P1-RC-3 Audit
            await self._check_grid_exit_unlocked(futures_sym)

    async def _check_grid_exit_unlocked(self, futures_sym: str) -> None:
        """Implémentation interne (appelée sous _state_lock)."""
        import math

        state = self._grid_states.get(futures_sym)
        if state is None or not state.positions:
            return

        # Convertir futures_sym ("BTC/USDT:USDT") → spot_sym ("BTC/USDT")
        spot_sym = futures_sym.split(":")[0] if ":" in futures_sym else futures_sym
        strategy = self._get_effective_strategy(state.strategy_name, spot_sym)
        if strategy is None:
            return

        # ── SOURCE UNIQUE : lire les indicateurs du runner paper ──
        ctx = None
        if self._simulator is not None:
            ctx = self._simulator.get_runner_context(state.strategy_name, spot_sym)

        if ctx is None:
            logger.debug(
                "Exit monitor: pas de contexte runner pour {} {}, skip",
                state.strategy_name, spot_sym,
            )
            return

        strategy_tf = getattr(strategy._config, "timeframe", "1h")
        tf_indicators = ctx.indicators.get(strategy_tf, {})
        if "sma" not in tf_indicators or "close" not in tf_indicators:
            logger.debug(
                "Exit monitor: indicateurs incomplets pour {} (sma={}, close={}), skip",
                futures_sym, tf_indicators.get("sma"), tf_indicators.get("close"),
            )
            return

        current_close = tf_indicators["close"]

        # Construire le GridState (méthode factorisée Phase 1)
        grid_state = self._live_state_to_grid_state(futures_sym, current_close)
        avg_entry = grid_state.avg_entry_price
        total_qty = grid_state.total_quantity
        direction = Direction(state.direction)

        # ── PRIX TEMPS RÉEL : candle en cours du DataEngine ──
        # Permet de détecter un TP touché intra-candle (comme check_global_tp_sl
        # du backtest qui compare le HIGH). Le close de la candle en cours reflète
        # le dernier tick reçu via WebSocket.
        _PRICE_STALE_THRESHOLD_S = 120  # >2 min sans données WS = prix suspect
        current_price = current_close  # fallback : close bougie 1h fermée
        if self._data_engine is not None:
            buffers = getattr(self._data_engine, "_buffers", {})
            symbol_buffers = buffers.get(spot_sym, {})
            # Lire le timeframe le plus court disponible (prix le plus récent)
            for tf in ("1m", "5m", "15m", "1h"):
                tf_candles = symbol_buffers.get(tf, [])
                if tf_candles:
                    last_candle = tf_candles[-1]
                    candle_ts = last_candle.timestamp
                    now_utc = datetime.now(tz=timezone.utc)
                    if candle_ts.tzinfo is None:
                        candle_ts = candle_ts.replace(tzinfo=timezone.utc)
                    candle_age_s = (now_utc - candle_ts).total_seconds()

                    if candle_age_s <= _PRICE_STALE_THRESHOLD_S:
                        current_price = last_candle.close
                    else:
                        # Prix stale (WS silencieux) → fallback fetch_ticker REST
                        logger.warning(
                            "Exit monitor: prix {} stale ({:.0f}s > {}s) — fallback fetch_ticker",
                            futures_sym, candle_age_s, _PRICE_STALE_THRESHOLD_S,
                        )
                        if self._exchange is not None:
                            try:
                                ticker = await self._exchange.fetch_ticker(futures_sym)
                                rest_price = ticker.get("last") or ticker.get("close")
                                if rest_price and float(rest_price) > 0:
                                    current_price = float(rest_price)
                                    logger.debug(
                                        "Exit monitor: prix REST {} = {:.6f}",
                                        futures_sym, current_price,
                                    )
                                else:
                                    logger.error(
                                        "Exit monitor: fetch_ticker {} retourne prix invalide — skip exit",
                                        futures_sym,
                                    )
                                    return
                            except Exception as ticker_err:
                                logger.error(
                                    "Exit monitor: fetch_ticker {} échoué ({}) — skip exit",
                                    futures_sym, ticker_err,
                                )
                                return
                        else:
                            logger.error(
                                "Exit monitor: prix {} stale et exchange indisponible — skip exit",
                                futures_sym,
                            )
                            return
                    break

        # ── CHECK TP/SL INTRA-CANDLE ──
        tp_price = strategy.get_tp_price(grid_state, tf_indicators)
        sl_price = strategy.get_sl_price(grid_state, tf_indicators)

        exit_reason: str | None = None
        if not math.isnan(tp_price):
            if direction == Direction.LONG and current_price >= tp_price:
                exit_reason = "tp_global"
            elif direction == Direction.SHORT and current_price <= tp_price:
                exit_reason = "tp_global"

        if exit_reason is None and not math.isnan(sl_price):
            if direction == Direction.LONG and current_price <= sl_price:
                exit_reason = "sl_global"
            elif direction == Direction.SHORT and current_price >= sl_price:
                exit_reason = "sl_global"

        # ── FALLBACK : should_close_all() pour les cas spéciaux ──
        # (TP inverse BolTrend : get_tp_price()=NaN, exit géré ici via signal SMA)
        if exit_reason is None:
            exit_reason = strategy.should_close_all(ctx, grid_state)

        if exit_reason is None:
            sma_val = tf_indicators.get("sma", 0.0)
            logger.debug(
                "Exit monitor: {} — price={:.6f}, sma={:.6f}, tp={:.6f}, no exit",
                futures_sym, current_price, sma_val, tp_price,
            )
            return

        # The exchange-side SL is the source of truth.  A local price crossing
        # is only an observation; it must never be routed through
        # _close_grid_cycle("sl_global"), which assumes the trigger order is
        # already filled and would otherwise remove local state without sending
        # a close order.  watchOrders and the position polling fallback both
        # confirm the actual Bitget fill through _handle_grid_sl_executed().
        if exit_reason == "sl_global":
            logger.info(
                "Executor: seuil SL observé {} @ {:.6f} (trigger={:.6f}) — "
                "attente confirmation fill exchange",
                futures_sym, current_price, sl_price,
            )
            return

        logger.info(
            "Executor: EXIT AUTONOME {} {} — raison={}, price={:.6f}, tp={:.6f}, sl={:.6f}, avg_entry={:.6f}",
            state.direction, futures_sym, exit_reason,
            current_price, tp_price, sl_price, avg_entry,
        )

        # Réutiliser _close_grid_cycle avec un TradeEvent synthétique
        synthetic_event = TradeEvent(
            event_type=TradeEventType.CLOSE,
            strategy_name=state.strategy_name,
            symbol=spot_sym,
            direction=state.direction,
            entry_price=avg_entry,
            quantity=total_qty,
            tp_price=0.0,
            sl_price=0.0,
            score=0.0,
            timestamp=datetime.now(tz=timezone.utc),
            market_regime="unknown",
            exit_reason=exit_reason,
            exit_price=current_price,
        )
        await self._close_grid_cycle(synthetic_event)

    # ─── Ouverture de position ─────────────────────────────────────────

    async def _open_position(self, event: TradeEvent) -> None:
        """Ouvre une position réelle avec SL/TP server-side."""
        futures_sym = to_futures_symbol(event.symbol)

        # 0. Sécurité : Données Stale ? (Mission 2026-03-06)
        if self._data_engine:
            spot_sym = event.symbol
            last_update = self._data_engine.get_last_update(spot_sym)
            if last_update:
                age = (datetime.now(tz=timezone.utc) - last_update).total_seconds()
                if age > 300:  # 5 minutes
                    logger.error(
                        "Executor: prix STALE ({:.0f}s) pour {} — ouverture interdite par sécurité",
                        age, futures_sym
                    )
                    return

        # Déjà une position ouverte sur ce symbole ?
        if futures_sym in self._positions:
            logger.warning(
                "Executor: position déjà ouverte sur {}, ignore OPEN", futures_sym,
            )
            return

        # Exclusion mutuelle : pas de mono si grid active sur même symbol
        if futures_sym in self._grid_states:
            logger.warning(
                "Executor: cycle grid actif sur {}, ignore OPEN mono", futures_sym,
            )
            return

        # Pre-trade check
        balance = await self._exchange.fetch_balance({
            "type": "swap",
        })
        coin = "USDT"
        free = float(balance.get("free", {}).get(coin, 0))
        total = float(balance.get("total", {}).get(coin, 0))

        quantity = self._round_quantity(event.quantity, futures_sym)
        if quantity <= 0:
            logger.warning("Executor: quantité arrondie à 0, trade ignoré")
            return

        ok, reason = self._risk_manager.pre_trade_check(
            futures_sym, event.direction, quantity,
            event.entry_price, free, total,
        )
        if not ok:
            logger.warning("Executor: trade rejeté — {}", reason)
            return

        # 1. Ordre d'entrée (market)
        side = "buy" if event.direction == "LONG" else "sell"
        submitted_at = datetime.now(tz=timezone.utc)
        try:
            entry_order = await self._exchange.create_order(
                futures_sym, "market", side, quantity,
            )
            self._record_order("entry", futures_sym, side, quantity, entry_order, event.strategy_name, "mono", paper_price=event.entry_price)
        except Exception as e:
            logger.error("Executor: échec ordre d'entrée: {}", e)
            return

        entry_order_id = entry_order.get("id", "")
        filled_qty = float(entry_order.get("filled") or quantity)

        # Hotfix 34 : prix de fill réel Bitget (pas paper)
        avg_price_raw = entry_order.get("average")
        entry_fee = 0.0
        if avg_price_raw and float(avg_price_raw) > 0:
            avg_price = float(avg_price_raw)
            fee_info = entry_order.get("fee") or {}
            entry_fee = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else 0.0
        else:
            avg_price, fetched_fee = await self._fetch_fill_price(
                entry_order_id, futures_sym, event.entry_price,
            )
            entry_fee = fetched_fee if fetched_fee is not None else 0.0

        # Sprint Journal V2 : retropropager le prix reel dans l'historique
        self._update_order_price(entry_order_id, avg_price, entry_fee if entry_fee > 0 else None)

        if filled_qty <= 0:
            logger.error("Executor: ordre d'entrée non rempli")
            return

        if avg_price != event.entry_price and event.entry_price > 0:
            slippage = (avg_price - event.entry_price) / event.entry_price * 100
            logger.info(
                "Executor: entry slippage {} {:.4f}% (paper={:.6f}, real={:.6f})",
                futures_sym, slippage, event.entry_price, avg_price,
            )

        logger.info(
            "Executor: ENTRY {} {} {:.6f} @ {:.2f} (order={})",
            event.direction, futures_sym, filled_qty, avg_price, entry_order_id,
        )

        # Sprint 45 : persist entry live
        await self._persist_live_trade(
            "entry", futures_sym, side, event.direction,
            filled_qty, avg_price,
            strategy_name=event.strategy_name,
            order_id=entry_order_id,
            fee=entry_fee,
            intent_timestamp=submitted_at,
            intent_price=event.entry_price,
            requested_quantity=quantity,
        )

        await asyncio.sleep(_ORDER_DELAY)

        # 2. Placer SL (market trigger) — CRITIQUE, retry si échec
        close_side = "sell" if event.direction == "LONG" else "buy"
        sl_price = self._round_price(event.sl_price, futures_sym)
        tp_price = self._round_price(event.tp_price, futures_sym)

        sl_order_id = await self._place_sl_with_retry(
            futures_sym, close_side, filled_qty, sl_price,
            event.strategy_name,
        )

        if sl_order_id is None:
            # SL impossible → close market immédiat (règle #1)
            logger.critical(
                "Executor: SL IMPOSSIBLE — close market immédiat pour {}",
                futures_sym,
            )
            try:
                emg_order = await self._exchange.create_order(
                    futures_sym, "market", close_side, filled_qty,
                    params={"reduceOnly": True},
                )
                self._record_order("emergency_close", futures_sym, close_side, filled_qty, emg_order, event.strategy_name, "sl_failed")
            except Exception as e:
                logger.critical("Executor: ÉCHEC close market urgence: {}", e)

            await self._notifier.notify_live_sl_failed(
                futures_sym, event.strategy_name,
            )
            return

        await asyncio.sleep(_ORDER_DELAY)

        # 3. Placer TP (limit trigger) — moins critique
        tp_order_id = await self._place_tp(
            futures_sym, close_side, filled_qty, tp_price,
        )

        # 4. Enregistrer la position
        self._positions[futures_sym] = LivePosition(
            symbol=futures_sym,
            direction=event.direction,
            entry_price=avg_price,
            quantity=filled_qty,
            entry_order_id=entry_order_id,
            sl_order_id=sl_order_id,
            tp_order_id=tp_order_id,
            strategy_name=event.strategy_name,
            sl_price=sl_price,
            tp_price=tp_price,
            entry_fee=entry_fee,
        )

        self._risk_manager.register_position({
            "symbol": futures_sym,
            "direction": event.direction,
            "entry_price": avg_price,
            "quantity": filled_qty,
        })

        await self._notifier.notify_live_order_opened(
            futures_sym, event.direction, filled_qty, avg_price,
            sl_price, tp_price,
            event.strategy_name, entry_order_id,
        )

    async def _place_sl_with_retry(
        self,
        symbol: str,
        side: str,
        quantity: float,
        sl_price: float,
        strategy_name: str,
    ) -> str | None:
        """Place le SL avec retries. Retourne l'order_id ou None si échec total."""
        for attempt in range(1, _SL_MAX_RETRIES + 1):
            try:
                sl_order = await self._exchange.create_order(
                    symbol, "market", side, quantity,
                    params={
                        "triggerPrice": sl_price,
                        "triggerType": "mark_price",
                        "reduceOnly": True,
                    },
                )
                sl_id = sl_order.get("id", "")
                self._record_order("sl", symbol, side, quantity, sl_order, strategy_name, f"retry_{attempt}")
                logger.info(
                    "Executor: SL placé @ {:.2f} (order={}, tentative {})",
                    sl_price, sl_id, attempt,
                )
                return sl_id
            except Exception as e:
                logger.warning(
                    "Executor: échec SL tentative {}/{}: {}",
                    attempt, _SL_MAX_RETRIES, e,
                )
                if attempt < _SL_MAX_RETRIES:
                    await asyncio.sleep(_SL_RETRY_DELAY)

        return None

    async def _place_tp(
        self,
        symbol: str,
        side: str,
        quantity: float,
        tp_price: float,
    ) -> str | None:
        """Place le TP (limit trigger). Retourne l'order_id ou None."""
        try:
            tp_order = await self._exchange.create_order(
                symbol, "limit", side, quantity, tp_price,
                params={
                    "triggerPrice": tp_price,
                    "triggerType": "mark_price",
                    "reduceOnly": True,
                },
            )
            tp_id = tp_order.get("id", "")
            self._record_order("tp", symbol, side, quantity, tp_order)
            logger.info("Executor: TP placé @ {:.2f} (order={})", tp_price, tp_id)
            return tp_id
        except Exception as e:
            logger.warning("Executor: échec placement TP: {}", e)
            return None

    # ─── Grid DCA : ouverture / fermeture / SL ─────────────────────────

    async def _open_grid_position(self, event: TradeEvent) -> None:
        """Ouvre un niveau de la grille DCA.

        Différences avec _open_position :
        - Autorise PLUSIEURS positions sur le même symbol (niveaux DCA)
        - Pre-trade check uniquement au 1er niveau (un cycle = 1 slot)
        - Met à jour le SL global après chaque nouvelle entrée
        - PAS de TP trigger (TP dynamique = SMA, géré par le runner)
        """
        async with self._state_lock:  # P1-RC-3 Audit
            await self._open_grid_position_unlocked(event)

    async def _open_grid_position_unlocked(self, event: TradeEvent) -> None:
        """Implémentation interne (appelée sous _state_lock)."""
        futures_sym = to_futures_symbol(event.symbol)

        # Exclusion mutuelle mono/grid
        if futures_sym in self._positions:
            logger.warning(
                "Executor: position mono active sur {}, ignore OPEN grid", futures_sym,
            )
            return

        state = self._grid_states.get(futures_sym)
        is_first_level = state is None

        # Guard : si c'est un nouveau cycle, vérifier qu'il n'y a pas déjà
        # une position sur Bitget (évite les doublons après desync)
        if is_first_level:
            try:
                positions = await self._fetch_positions_safe(futures_sym)
                has_exchange_position = any(
                    float(p.get("contracts", 0)) > 0 for p in positions
                )
                if has_exchange_position:
                    logger.warning(
                        "Executor: position {} déjà sur exchange mais pas dans grid_states — OPEN ignoré",
                        futures_sym,
                    )
                    return
            except Exception as e:
                logger.warning("Executor: échec vérification position exchange {}: {}", futures_sym, e)

        # Hotfix 35 : limiter le nombre de NOUVEAUX cycles grid simultanés
        if is_first_level:
            max_live_grids_raw = getattr(self._config.risk, "max_live_grids", 4)
            max_live_grids = max_live_grids_raw if isinstance(max_live_grids_raw, int) else 4
            active_grids = len(self._grid_states)
            if active_grids >= max_live_grids:
                logger.warning(
                    "Executor: max grids live atteint ({}/{}), nouveau cycle {} ignoré",
                    active_grids,
                    max_live_grids,
                    event.symbol,
                )
                return

        # Pre-trade check UNIQUEMENT au 1er niveau (Bug 2 fix)
        if is_first_level:
            grid_leverage = self._get_grid_leverage(
                event.strategy_name, event.symbol,
            )

            # Setup leverage au 1er trade grid — skip si déjà correct au boot
            if self._leverage_applied.get(futures_sym) == grid_leverage:
                logger.debug(
                    "Executor: leverage {}x déjà appliqué au boot pour {}",
                    grid_leverage, futures_sym,
                )
            else:
                try:
                    await self._exchange.set_leverage(
                        grid_leverage, futures_sym,
                    )
                    self._leverage_applied[futures_sym] = grid_leverage
                    logger.info(
                        "Executor: leverage grid set a {}x pour {}",
                        grid_leverage, futures_sym,
                    )
                except Exception as e:
                    logger.warning("Executor: set leverage grid: {}", e)

            balance = await self._exchange.fetch_balance(
                {"type": "swap"},
            )
            coin = "USDT"
            free = float(balance.get("free", {}).get(coin, 0))
            total = float(balance.get("total", {}).get(coin, 0))

            quantity = self._round_quantity(event.quantity, futures_sym)
            if quantity <= 0:
                logger.warning("Executor: grid quantité arrondie à 0, trade ignoré")
                return

            ok, reason = self._risk_manager.pre_trade_check(
                futures_sym, event.direction, quantity,
                event.entry_price, free, total,
                leverage_override=grid_leverage,
            )
            if not ok:
                logger.warning("Executor: grid trade rejeté — {}", reason)
                return
        else:
            # P0 Audit : vérifier le kill switch même aux niveaux 2+
            if self._risk_manager.is_kill_switch_triggered:
                logger.warning(
                    "Executor: kill switch live actif, niveau grid {} ignoré pour {}",
                    len(state.positions) + 1, futures_sym,
                )
                return
            quantity = self._round_quantity(event.quantity, futures_sym)
            if quantity <= 0:
                logger.warning("Executor: grid quantité arrondie à 0, trade ignoré")
                return

        # Market entry
        side = "buy" if event.direction == "LONG" else "sell"
        submitted_at = datetime.now(tz=timezone.utc)
        try:
            entry_order = await self._exchange.create_order(
                futures_sym, "market", side, quantity,
            )
            self._record_order("entry", futures_sym, side, quantity, entry_order, event.strategy_name, "grid", paper_price=event.entry_price)
        except Exception as e:
            logger.error("Executor: échec grid entry: {}", e)
            raise  # P0-1 Audit 9 : propager pour rollback _pending_notional

        filled_qty = float(entry_order.get("filled") or quantity)
        order_id = entry_order.get("id", "")

        # Hotfix 34 : prix de fill réel Bitget (pas paper)
        avg_price_raw = entry_order.get("average")
        entry_fee = 0.0
        if avg_price_raw and float(avg_price_raw) > 0:
            avg_price = float(avg_price_raw)
            fee_info = entry_order.get("fee") or {}
            entry_fee = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else 0.0
        else:
            avg_price, fetched_fee = await self._fetch_fill_price(
                order_id, futures_sym, event.entry_price,
            )
            entry_fee = fetched_fee if fetched_fee is not None else 0.0

        # Sprint Journal V2 : retropropager le prix reel dans l'historique
        self._update_order_price(order_id, avg_price, entry_fee if entry_fee > 0 else None)

        if filled_qty <= 0:
            logger.error("Executor: grid entry non remplie")
            return

        if avg_price != event.entry_price and event.entry_price > 0:
            slippage = (avg_price - event.entry_price) / event.entry_price * 100
            logger.info(
                "Executor: grid entry slippage {} {:.4f}% (paper={:.6f}, real={:.6f})",
                futures_sym, slippage, event.entry_price, avg_price,
            )

        # Créer ou mettre à jour GridLiveState
        if is_first_level:
            state = GridLiveState(
                symbol=futures_sym,
                direction=event.direction,
                strategy_name=event.strategy_name,
                leverage=self._get_grid_leverage(
                    event.strategy_name, event.symbol,
                ),
            )
            self._grid_states[futures_sym] = state

            # Register dans RiskManager (1 cycle = 1 position)
            # NOTE: la quantité trackée par le RM ne sera pas mise à jour
            # aux niveaux suivants — dette technique acceptable.
            self._risk_manager.register_position({
                "symbol": futures_sym,
                "direction": event.direction,
                "entry_price": avg_price,
                "quantity": filled_qty,
            })

        level_num = len(state.positions)
        state.positions.append(GridLivePosition(
            level=level_num,
            entry_price=avg_price,
            quantity=filled_qty,
            entry_order_id=order_id,
            entry_fee=entry_fee,
        ))

        # P0-CR-1 Audit : sauvegarder l'état AVANT le SL pour éviter la perte
        # en cas de crash entre le fill et le placement SL
        await self._save_state_now()

        # Rate limiting (comme _open_position)
        await asyncio.sleep(_ORDER_DELAY)

        # Recalculer et replacer le SL global. Cette méthode est appelée depuis
        # _open_grid_position(), qui détient déjà _state_lock.
        await self._update_grid_sl_unlocked(futures_sym, state)

        # Telegram
        await self._notifier.notify_grid_level_opened(
            event.symbol, event.direction, level_num,
            filled_qty, avg_price,
            state.avg_entry_price, state.sl_price,
            event.strategy_name,
        )

        logger.info(
            "Executor: GRID {} level {} {} {:.6f} @ {:.2f} (avg={:.2f}, SL={:.2f})",
            event.direction, level_num, futures_sym,
            filled_qty, avg_price, state.avg_entry_price, state.sl_price,
        )

        # Sprint 45 : persist grid entry
        await self._persist_live_trade(
            "entry", futures_sym, side, event.direction,
            filled_qty, avg_price,
            strategy_name=event.strategy_name,
            order_id=order_id,
            fee=entry_fee,
            leverage=state.leverage,
            grid_level=level_num,
            context="grid",
            intent_timestamp=submitted_at,
            intent_price=event.entry_price,
            requested_quantity=quantity,
        )

    async def _process_entry_fill(
        self,
        futures_sym: str,
        pending: PendingEntryOrder,
        avg_price: float,
        filled_qty: float,
        entry_fee: float,
        *,
        _already_locked: bool = False,
    ) -> None:
        """Traite le fill d'un limit order d'entrée grid.

        Appelé soit immédiatement (fill instantané), soit par watchOrders/polling.
        Crée/met à jour le GridLiveState, place le SL, notifie.
        """
        # 1. Cleanup pending tracking + guard double-traitement.
        # watchOrders and polling can report the same fill. A late fill from a
        # cancelled order can also arrive after a replacement exists at the
        # same logical level, so both guards must use the exchange order id.
        existing_state = self._grid_states.get(futures_sym)
        if (
            existing_state is not None
            and pending.order_id in existing_state.processed_entry_order_ids
        ):
            logger.debug(
                "Executor: _process_entry_fill {} lv{} order {} déjà traité — skip",
                futures_sym, pending.level_index, pending.order_id,
            )
            return
        self._remove_pending_tracking(futures_sym, pending)

        # 2. Update order history
        self._update_order_price(pending.order_id, avg_price, entry_fee if entry_fee > 0 else None)

        if filled_qty <= 0:
            logger.error("Executor: grid limit entry non remplie {}", futures_sym)
            return

        # 3. Slippage log (devrait être ~0 avec limit)
        if avg_price != pending.entry_price and pending.entry_price > 0:
            slippage = (avg_price - pending.entry_price) / pending.entry_price * 100
            logger.info(
                "Executor: grid limit fill slippage {} {:.4f}% (limit={:.6f}, real={:.6f})",
                futures_sym, slippage, pending.entry_price, avg_price,
            )

        # 4. Créer ou mettre à jour GridLiveState
        is_first_level = futures_sym not in self._grid_states
        if is_first_level:
            state = GridLiveState(
                symbol=futures_sym,
                direction=pending.direction,
                strategy_name=pending.strategy_name,
                leverage=self._get_grid_leverage(
                    pending.strategy_name,
                    futures_sym.split(":")[0],
                ),
            )
            self._grid_states[futures_sym] = state

            self._risk_manager.register_position({
                "symbol": futures_sym,
                "direction": pending.direction,
                "entry_price": avg_price,
                "quantity": filled_qty,
            })
        else:
            state = self._grid_states[futures_sym]

        spot_sym = futures_sym.split(":")[0] if ":" in futures_sym else futures_sym
        max_levels = self._get_grid_num_levels(pending.strategy_name, spot_sym)
        level_num = min(max(pending.level_index, 0), max_levels - 1)
        if level_num != pending.level_index:
            logger.error(
                "Executor: fill {} niveau {} hors limite (max={}), fusion niveau {}",
                futures_sym, pending.level_index, max_levels, level_num,
            )

        # A cancelled/replaced order may still fill. Account for the real
        # exchange exposure without creating a fifth/sixth logical grid level.
        target_position = next(
            (position for position in state.positions if position.level == level_num),
            None,
        )
        if target_position is None and len(state.positions) >= max_levels:
            target_position = max(state.positions, key=lambda position: position.level)
            level_num = target_position.level
            logger.error(
                "Executor: fill tardif {} fusionné au niveau {} (limite {} atteinte)",
                pending.order_id, level_num, max_levels,
            )

        if target_position is None:
            state.positions.append(GridLivePosition(
                level=level_num,
                entry_price=avg_price,
                quantity=filled_qty,
                entry_order_id=pending.order_id,
                entry_fee=entry_fee,
            ))
        else:
            total_quantity = target_position.quantity + filled_qty
            target_position.entry_price = (
                target_position.entry_price * target_position.quantity
                + avg_price * filled_qty
            ) / total_quantity
            target_position.quantity = total_quantity
            target_position.entry_fee += entry_fee

        state.processed_entry_order_ids.add(pending.order_id)

        # 5. Sauvegarder AVANT le SL (P0-CR-1 Audit)
        await self._save_state_now()

        await asyncio.sleep(_ORDER_DELAY)

        # 6. Rule #1 : placer le SL global
        # Si appelé depuis un contexte déjà sous _state_lock (watchOrders, polling),
        # utiliser la version unlocked pour éviter le deadlock (Bug 2).
        if _already_locked:
            await self._update_grid_sl_unlocked(futures_sym, state)
        else:
            await self._update_grid_sl(futures_sym, state)

        # 7. Telegram
        await self._notifier.notify_grid_level_opened(
            spot_sym, pending.direction, level_num,
            filled_qty, avg_price,
            state.avg_entry_price, state.sl_price,
            pending.strategy_name,
        )

        logger.info(
            "Executor: GRID LIMIT FILL {} level {} {} {:.6f} @ {:.2f} (avg={:.2f}, SL={:.2f})",
            pending.direction, level_num, futures_sym,
            filled_qty, avg_price, state.avg_entry_price, state.sl_price,
        )

        # 8. Persist grid entry
        await self._persist_live_trade(
            "entry", futures_sym, pending.side, pending.direction,
            filled_qty, avg_price,
            strategy_name=pending.strategy_name,
            order_id=pending.order_id,
            fee=entry_fee,
            leverage=state.leverage,
            grid_level=level_num,
            context="grid_limit",
            intent_timestamp=pending.placed_at,
            intent_price=pending.entry_price,
            requested_quantity=pending.quantity,
        )

    async def _check_pending_entry_fills(self) -> None:
        """Polling fallback pour détecter les fills des limit orders d'entrée.

        Appelé toutes les _EXIT_CHECK_INTERVAL secondes depuis _exit_monitor_loop.
        Le watchOrders détecte les fills en temps réel dans 99% des cas,
        ceci n'est qu'un filet de sécurité.

        NOTE: Pas de lock global pour éviter le deadlock :
        _process_entry_fill → _update_grid_sl acquiert _state_lock lui-même.
        Le guard dans _process_entry_fill (vérification level_index dans pending)
        prévient le double-traitement si watchOrders et polling se croisent.
        """
        if not self._pending_entry_orders:
            return

        for futures_sym, level_orders in list(self._pending_entry_orders.items()):
            for level_idx, pending in list(level_orders.items()):
                age_seconds = (
                    datetime.now(tz=timezone.utc) - pending.placed_at
                ).total_seconds()
                if age_seconds > _LIMIT_ORDER_MAX_AGE_S:
                    logger.info(
                        "Executor: pending entry {} lv{} expiré ({}s), cancel",
                        futures_sym, level_idx, _LIMIT_ORDER_MAX_AGE_S,
                    )
                    await self._cancel_pending_entry(
                        futures_sym, level_idx, "max_age",
                    )
                    await asyncio.sleep(_ORDER_DELAY)
                    continue

                try:
                    order = await self._exchange.fetch_order(
                        pending.order_id, futures_sym,
                    )
                    status = order.get("status", "")

                    if status in ("closed", "filled"):
                        avg_price = float(order.get("average") or pending.entry_price)
                        filled_qty = float(order.get("filled") or pending.quantity)
                        fee_info = order.get("fee") or {}
                        fee = (
                            float(fee_info.get("cost") or 0)
                            if fee_info.get("cost") is not None
                            else 0.0
                        )
                        logger.info(
                            "Executor: polling — grid limit FILL {} lv{} @ {:.4f}",
                            futures_sym, level_idx, avg_price,
                        )
                        await self._process_entry_fill(
                            futures_sym, pending, avg_price, filled_qty, fee,
                        )
                    elif status in ("canceled", "cancelled", "expired", "rejected"):
                        logger.info(
                            "Executor: pending entry {} lv{} annulé par exchange ({})",
                            futures_sym, level_idx, status,
                        )
                        self._remove_pending_tracking(futures_sym, pending)
                except Exception as e:
                    logger.warning(
                        "Executor: check pending fill {} lv{}: {}",
                        futures_sym, level_idx, e,
                    )
                await asyncio.sleep(_ORDER_DELAY)

            # Cleanup dict vide
            if futures_sym in self._pending_entry_orders and not self._pending_entry_orders[futures_sym]:
                self._pending_entry_orders.pop(futures_sym, None)

    async def _check_missing_sl(self) -> None:
        """Vérifie les SL manquants ; alerte Telegram si >30s persistant."""
        async with self._state_lock:
            now = datetime.now(tz=timezone.utc)
            for futures_sym, state in list(self._grid_states.items()):
                if not state.sl_order_id and state.total_quantity > 0:
                    # Tracker depuis quand le SL est absent
                    if futures_sym not in self._sl_missing_since:
                        self._sl_missing_since[futures_sym] = now
                    elapsed = (now - self._sl_missing_since[futures_sym]).total_seconds()
                    logger.warning(
                        "Executor: grid {} SANS SL depuis {:.0f}s — replacement auto",
                        futures_sym, elapsed,
                    )
                    # Alerte Telegram si SL manquant depuis >30s
                    if elapsed > 30:
                        from backend.alerts.notifier import AnomalyType
                        await self._notifier.notify_anomaly(
                            AnomalyType.SL_PLACEMENT_FAILED,
                            f"{futures_sym} sans SL depuis {elapsed:.0f}s",
                        )
                    await self._update_grid_sl_unlocked(futures_sym, state)
                else:
                    # SL présent → reset tracking
                    self._sl_missing_since.pop(futures_sym, None)

    async def _update_grid_sl(
        self, futures_sym: str, state: GridLiveState,
    ) -> None:
        """Version lock-protected de _update_grid_sl."""
        async with self._state_lock:
            await self._update_grid_sl_unlocked(futures_sym, state)

    async def _update_grid_sl_unlocked(
        self, futures_sym: str, state: GridLiveState,
    ) -> None:
        """Annule l'ancien SL et place un nouveau basé sur le prix moyen.

        Appelée à chaque ouverture de niveau (le prix moyen change → le SL change).
        Quantité du SL = total_quantity (toutes les positions agrégées).
        """
        # 0. Note : le SL est calculé sur avg_entry_price (donnée locale fiable),
        # pas sur le prix courant. La vérification stale WS n'est pas pertinente ici
        # et causait un return silencieux en cas de problème réseau momentané (Bug 1).

        # 1. Annuler l'ancien SL s'il existe
        if state.sl_order_id:
            try:
                await self._exchange.cancel_order(
                    state.sl_order_id, futures_sym,
                )
                logger.info(
                    "Executor: ancien SL {} annulé pour {}", state.sl_order_id, futures_sym,
                )
            except Exception as e:
                # Si l'ordre n'existe plus (40109), on reset l'id et on continue
                err_str = str(e)
                if "40109" in err_str or "OrderNotFound" in err_str:
                    logger.warning("Executor: ancien SL {} déjà inexistant (40109)", state.sl_order_id)
                    state.sl_order_id = ""
                else:
                    logger.warning(
                        "Executor: échec cancel ancien SL {} pour {}: {} — fallback cancel_all",
                        state.sl_order_id, futures_sym, e,
                    )
                    await self._cancel_all_open_orders(futures_sym)

        # 2. Calculer nouveau SL
        sl_pct = self._get_grid_sl_percent(
            state.strategy_name,
            futures_sym.split(":")[0],
        )
        if state.direction == "LONG":
            new_sl = state.avg_entry_price * (1 - sl_pct / 100)
        else:
            new_sl = state.avg_entry_price * (1 + sl_pct / 100)
        new_sl = self._round_price(new_sl, futures_sym)

        # 2.5 Idempotence : vérifier si un SL identique existe déjà sur l'exchange
        # (évite l'accumulation si le tracking local a été perdu mais l'ordre est là)
        close_side = "sell" if state.direction == "LONG" else "buy"
        existing_sl_id = await self._find_existing_sl(
            futures_sym, close_side, state.total_quantity, new_sl
        )

        if existing_sl_id:
            logger.info(
                "Executor: SL identique trouvé sur l'exchange ({}), réutilisation",
                existing_sl_id
            )
            sl_order_id = existing_sl_id
        else:
            # 3. Placer SL (retry 3x) — quantité = total agrégé
            sl_order_id = await self._place_sl_with_retry(
                futures_sym, close_side, state.total_quantity, new_sl,
                state.strategy_name,
            )

        if sl_order_id is None:
            # Règle #1 : JAMAIS de position sans SL
            logger.critical(
                "Executor: SL GRID IMPOSSIBLE — close urgence {}", futures_sym,
            )
            await self._emergency_close_grid(futures_sym, state)
            return

        state.sl_order_id = sl_order_id
        state.sl_price = new_sl

        # P0-CR-1 Audit : forcer sauvegarde immédiate après succès placement SL
        await self._save_state_now()

    async def _find_existing_sl(
        self, symbol: str, side: str, quantity: float, trigger_price: float
    ) -> str | None:
        """Recherche un SL identique déjà présent sur l'exchange (idempotence)."""
        if not self._exchange:
            return None

        # Bitget v2 supporte 'stop': True ou 'plan': True selon CCXT
        for p_name, p_val in [("stop", True), ("plan", True)]:
            try:
                orders = await self._exchange.fetch_open_orders(
                    symbol, params={"type": "swap", p_name: p_val},
                )
                for o in orders:
                    # Vérifier si c'est un SL (market trigger)
                    o_trigger = float(o.get("triggerPrice") or o.get("params", {}).get("triggerPrice") or 0)
                    o_qty = float(o.get("amount") or 0)
                    o_side = o.get("side", "").lower()

                    # Tolérance minime pour les flottants
                    if (abs(o_trigger - trigger_price) < 0.0001 and
                        abs(o_qty - quantity) < 0.0001 and
                        o_side == side.lower()):
                        return str(o.get("id"))
            except Exception as e:
                logger.debug("Executor: _find_existing_sl error ({}): {}", p_name, e)

        return None

    async def _emergency_close_grid(
        self, futures_sym: str, state: GridLiveState,
    ) -> None:
        """Fermeture d'urgence si SL impossible. JAMAIS de position sans SL."""
        close_side = "sell" if state.direction == "LONG" else "buy"
        closed_ok = False
        try:
            emg_order = await self._exchange.create_order(
                futures_sym, "market", close_side, state.total_quantity,
                params={"reduceOnly": True},
            )
            self._record_order("emergency_close", futures_sym, close_side, state.total_quantity, emg_order, state.strategy_name, "grid_sl_failed")
            closed_ok = True
        except Exception as e:
            logger.critical("Executor: ÉCHEC close urgence grid: {}", e)

        if not closed_ok:
            # P0-2 Audit 9 : NE PAS supprimer le state si le close a échoué.
            # La position est toujours ouverte sur l'exchange SANS SL.
            # Le polling la détectera au prochain cycle et retentera.
            logger.critical(
                "Executor: position {} SANS SL — conservée pour retry par polling",
                futures_sym,
            )
            state.sl_order_id = ""  # Marquer SL absent pour forcer le retry
            await self._notifier.notify_live_sl_failed(futures_sym, state.strategy_name)
            return

        self._risk_manager.unregister_position(futures_sym)
        self._record_grid_close(futures_sym)
        self._grid_states.pop(futures_sym, None)

        # Cleanup pending entry limit orders
        pending_for_sym = self._pending_entry_orders.pop(futures_sym, {})
        for p in pending_for_sym.values():
            self._pending_notional = max(0.0, self._pending_notional - p.level_margin)

        await self._notifier.notify_live_sl_failed(futures_sym, state.strategy_name)

    async def _cancel_all_open_orders(self, futures_sym: str) -> int:
        """Annule TOUS les ordres ouverts (limit + trigger) pour un symbol.

        Utilisé à la fermeture d'un cycle grid pour nettoyer les éventuels
        ordres trigger orphelins (anciens SL dont le cancel a échoué).
        Sur Bitget v2, les trigger orders requièrent 'stop': True ou 'plan': True.
        """
        cancelled = 0

        # 1. Ordres normaux (limit, market)
        try:
            open_orders = await self._exchange.fetch_open_orders(
                futures_sym, params={"type": "swap"},
            )
            for order in open_orders:
                try:
                    await self._exchange.cancel_order(order["id"], futures_sym)
                    cancelled += 1
                except Exception as e:
                    logger.warning(
                        "Executor: échec cancel ordre {} sur {}: {}",
                        order.get("id"), futures_sym, e,
                    )
        except Exception as e:
            logger.error("Executor: échec fetch_open_orders {}: {}", futures_sym, e)

        # 2. Trigger orders (SL trigger) — Bitget v2 supporte 'stop': True ou 'plan': True
        for p_name, p_val in [("stop", True), ("plan", True)]:
            try:
                trigger_orders = await self._exchange.fetch_open_orders(
                    futures_sym, params={"type": "swap", p_name: p_val},
                )
                for order in trigger_orders:
                    try:
                        await self._exchange.cancel_order(
                            order["id"], futures_sym,
                            params={p_name: p_val},
                        )
                        cancelled += 1
                        logger.info(
                            "Executor: trigger orphelin annulé ({}) : {} sur {}",
                            p_name, order["id"], futures_sym
                        )
                    except Exception as e:
                        logger.warning(
                            "Executor: échec cancel trigger ({}) {} sur {}: {}",
                            p_name, order.get("id"), futures_sym, e,
                        )
            except Exception as e:
                # Log debug car certains endpoints peuvent ne pas être supportés selon la version de l'API
                logger.debug("Executor: fetch_open_orders ({}) {} non supporté: {}", p_name, futures_sym, e)

        if cancelled:
            logger.info(
                "Executor: {} ordre(s) au total annulé(s) pour {}", cancelled, futures_sym,
            )
        return cancelled

    async def _close_grid_cycle(self, event: TradeEvent) -> None:
        """Ferme toutes les positions d'un cycle DCA.

        Déclenché par :
        - tp_global (retour à la SMA, détecté par le runner)
        - sl_global (SL trigger exécuté sur exchange, détecté par watchOrders)
        - autre (signal_exit, etc.)
        """
        futures_sym = to_futures_symbol(event.symbol)
        state = self._grid_states.get(futures_sym)
        if state is None:
            return

        close_side = "sell" if state.direction == "LONG" else "buy"

        # 1. Annuler TOUS les ordres ouverts (pas juste sl_order_id)
        #    Nettoie les SL orphelins accumulés si des cancels ont échoué
        if event.exit_reason != "sl_global":
            await self._cancel_all_open_orders(futures_sym)

        # 1b. Cleanup pending entry limit orders pour ce symbole
        pending_for_sym = self._pending_entry_orders.pop(futures_sym, {})
        for p in pending_for_sym.values():
            self._pending_notional = max(0.0, self._pending_notional - p.level_margin)

        # 2. Market close (sauf si SL déjà exécuté sur exchange)
        close_qty = self._round_quantity(state.total_quantity, futures_sym)
        if event.exit_reason != "sl_global":
            try:
                close_order = await self._exchange.create_order(
                    futures_sym, "market", close_side, close_qty,
                    params={"reduceOnly": True},
                )
                self._record_order("close", futures_sym, close_side, close_qty, close_order, state.strategy_name, "grid_cycle", paper_price=event.exit_price or 0.0)
                # Hotfix 34 : prix de fill réel + fees
                exit_price_raw = close_order.get("average")
                exit_fee: float | None = None
                if exit_price_raw and float(exit_price_raw) > 0:
                    exit_price = float(exit_price_raw)
                    fee_info = close_order.get("fee") or {}
                    exit_fee = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else None
                else:
                    exit_price, exit_fee = await self._fetch_fill_price(
                        close_order.get("id", ""), futures_sym, event.exit_price or 0,
                    )
                # Sprint Journal V2 : retropropager le prix reel dans l'historique
                self._update_order_price(close_order.get("id", ""), exit_price, exit_fee)

                # Partial fill protection : vérifier que le fill est complet
                filled_qty = float(close_order.get("filled") or 0)
                if filled_qty > 0:
                    await self._handle_partial_close_fill(
                        futures_sym, close_side, close_qty,
                        filled_qty, state.strategy_name,
                    )
            except Exception as e:
                logger.error("Executor: échec close grid {}: {}", futures_sym, e)
                # P0-CR-2 Audit : NE PAS supprimer grid_states — la position
                # est potentiellement encore ouverte sur l'exchange.
                # L'exit monitor retente au prochain cycle.
                return
        else:
            exit_price = event.exit_price or state.sl_price
            exit_fee = None  # SL exécuté par exchange, fee gérée par handler

        # 3. P&L net — fees réelles si disponibles (Hotfix 34)
        if exit_fee is not None:
            net_pnl = self._calculate_real_pnl(
                state.direction, state.avg_entry_price, exit_price,
                state.total_quantity, state.total_entry_fees, exit_fee,
            )
        else:
            net_pnl = self._calculate_pnl(
                state.direction, state.avg_entry_price, exit_price, state.total_quantity,
            )

        # 4. RiskManager
        from backend.execution.risk_manager import LiveTradeResult

        self._risk_manager.record_trade_result(LiveTradeResult(
            net_pnl=net_pnl,
            timestamp=datetime.now(tz=timezone.utc),
            symbol=futures_sym,
            direction=state.direction,
            exit_reason=event.exit_reason or "unknown",
            strategy_name=state.strategy_name,
        ))
        self._risk_manager.unregister_position(futures_sym)

        # 5. Telegram
        await self._notifier.notify_grid_cycle_closed(
            event.symbol, state.direction,
            len(state.positions), state.avg_entry_price, exit_price,
            net_pnl, event.exit_reason or "unknown",
            state.strategy_name,
        )

        logger.info(
            "Executor: GRID CLOSE {} {} — {} niveaux, avg={:.2f} -> {:.2f}, "
            "net={:+.2f} ({})",
            state.direction, futures_sym, len(state.positions),
            state.avg_entry_price, exit_price, net_pnl, event.exit_reason,
        )

        # Sprint 45 : persist grid close
        margin = state.avg_entry_price * state.total_quantity / max(state.leverage, 1)
        pnl_pct = (net_pnl / margin * 100) if margin > 0 else 0.0
        trade_type = "tp_close" if event.exit_reason in ("tp_global", "signal_exit") else "sl_close"
        await self._persist_live_trade(
            trade_type, futures_sym, close_side, state.direction,
            state.total_quantity, exit_price,
            strategy_name=state.strategy_name,
            order_id=close_order.get("id", "") if event.exit_reason != "sl_global" else "",
            fee=exit_fee or 0,
            pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 2),
            leverage=state.leverage,
            grid_level=len(state.positions),
            context=f"grid_cycle_{event.exit_reason or 'unknown'}",
        )

        # 6. Cleanup
        self._record_grid_close(futures_sym)
        self._grid_states.pop(futures_sym, None)

        # 7. Filet de sécurité : vérifier qu'il n'y a plus de position sur Bitget
        await self._verify_no_residual_position(
            futures_sym, close_side, state.strategy_name,
        )

        # 8. Sync fermeture vers le runner paper (même prix, même moment)
        if self._simulator is not None:
            try:
                spot_sym = futures_sym.split(":")[0] if ":" in futures_sym else futures_sym
                self._simulator.force_close_grid(
                    strategy_name=state.strategy_name,
                    symbol=spot_sym,
                    exit_price=exit_price,
                    exit_reason=event.exit_reason or "tp_global",
                )
            except Exception as e:
                logger.warning(
                    "Executor: sync close vers paper échoué pour {}: {}", futures_sym, e
                )

    async def _handle_grid_sl_executed(
        self, futures_sym: str, state: GridLiveState, exit_price: float,
        exit_fee: float | None = None,
    ) -> None:
        """Traite l'exécution du SL grid par Bitget (watchOrders ou polling)."""
        # P0-3 Audit 9 : guard contre double traitement (watchOrders + polling
        # peuvent détecter le même SL exécuté via des await interleaved).
        if futures_sym not in self._grid_states:
            logger.debug(
                "Executor: grid {} déjà traitée, skip duplicate", futures_sym,
            )
            return

        # Hotfix 34 : fees réelles si disponibles
        if exit_fee is not None:
            net_pnl = self._calculate_real_pnl(
                state.direction, state.avg_entry_price, exit_price,
                state.total_quantity, state.total_entry_fees, exit_fee,
            )
        else:
            net_pnl = self._calculate_pnl(
                state.direction, state.avg_entry_price, exit_price, state.total_quantity,
            )

        from backend.execution.risk_manager import LiveTradeResult

        self._risk_manager.record_trade_result(LiveTradeResult(
            net_pnl=net_pnl,
            timestamp=datetime.now(tz=timezone.utc),
            symbol=futures_sym,
            direction=state.direction,
            exit_reason="sl_global",
            strategy_name=state.strategy_name,
        ))
        self._risk_manager.unregister_position(futures_sym)
        if self._is_reconciling:
            self._reconciliation_pnl += net_pnl
            self._reconciliation_count += 1

        # Convertir futures → spot pour le notifier
        spot_sym = futures_sym.split(":")[0] if ":" in futures_sym else futures_sym
        await self._notifier.notify_grid_cycle_closed(
            spot_sym, state.direction,
            len(state.positions), state.avg_entry_price, exit_price,
            net_pnl, "sl_global", state.strategy_name,
        )

        logger.info(
            "Executor: SL grid exécuté {} — net={:+.2f}", futures_sym, net_pnl,
        )

        # Sprint 45 : persist grid SL close
        close_side = "sell" if state.direction == "LONG" else "buy"
        margin = state.avg_entry_price * state.total_quantity / max(state.leverage, 1)
        pnl_pct = (net_pnl / margin * 100) if margin > 0 else 0.0
        await self._persist_live_trade(
            "sl_close", futures_sym, close_side, state.direction,
            state.total_quantity, exit_price,
            strategy_name=state.strategy_name,
            fee=exit_fee or 0,
            pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 2),
            leverage=state.leverage,
            grid_level=len(state.positions),
            context="grid_sl_global",
        )

        # Nettoyer les éventuels ordres trigger orphelins restants
        await self._cancel_all_open_orders(futures_sym)

        # Cleanup pending entry limit orders
        pending_for_sym = self._pending_entry_orders.pop(futures_sym, {})
        for p in pending_for_sym.values():
            self._pending_notional = max(0.0, self._pending_notional - p.level_margin)

        self._record_grid_close(futures_sym)
        self._grid_states.pop(futures_sym, None)

        # Filet de sécurité : vérifier qu'il n'y a plus de position sur Bitget
        close_side = "sell" if state.direction == "LONG" else "buy"
        await self._verify_no_residual_position(
            futures_sym, close_side, state.strategy_name,
        )

        # Sync SL vers le runner paper
        if self._simulator is not None:
            try:
                self._simulator.force_close_grid(
                    strategy_name=state.strategy_name,
                    symbol=spot_sym,
                    exit_price=exit_price,
                    exit_reason="sl_global",
                )
            except Exception as e:
                logger.warning(
                    "Executor: sync SL vers paper échoué pour {}: {}", futures_sym, e
                )

    # ─── Fermeture de position ─────────────────────────────────────────

    async def _close_position(self, event: TradeEvent) -> None:
        """Ferme la position réelle (signal_exit ou regime_change)."""
        futures_sym = to_futures_symbol(event.symbol)
        pos = self._positions.get(futures_sym)
        if pos is None:
            return

        close_side = "sell" if pos.direction == "LONG" else "buy"

        # 1. Annuler SL/TP en attente
        await self._cancel_pending_orders(futures_sym)

        # 2. Market close
        try:
            close_order = await self._exchange.create_order(
                futures_sym, "market", close_side, pos.quantity,
                params={"reduceOnly": True},
            )
            self._record_order("close", futures_sym, close_side, pos.quantity, close_order, event.strategy_name, f"mono_{event.exit_reason or 'unknown'}", paper_price=event.exit_price or 0.0)
            # Hotfix 34 : prix de fill réel + fees
            exit_price_raw = close_order.get("average")
            exit_fee: float | None = None
            if exit_price_raw and float(exit_price_raw) > 0:
                exit_price = float(exit_price_raw)
                fee_info = close_order.get("fee") or {}
                exit_fee = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else None
            else:
                exit_price, exit_fee = await self._fetch_fill_price(
                    close_order.get("id", ""), futures_sym, event.exit_price or 0,
                )
            # Sprint Journal V2 : retropropager le prix reel dans l'historique
            self._update_order_price(close_order.get("id", ""), exit_price, exit_fee)
        except Exception as e:
            logger.error("Executor: échec close market: {}", e)
            return

        # 3. Calculer P&L — fees réelles si disponibles (Hotfix 34)
        if exit_fee is not None:
            net_pnl = self._calculate_real_pnl(
                pos.direction, pos.entry_price, exit_price,
                pos.quantity, pos.entry_fee, exit_fee,
            )
        else:
            net_pnl = self._calculate_pnl(
                pos.direction, pos.entry_price, exit_price, pos.quantity,
            )

        logger.info(
            "Executor: CLOSE {} {} @ {:.2f} net={:+.2f} ({})",
            pos.direction, futures_sym, exit_price,
            net_pnl, event.exit_reason,
        )

        # Sprint 45 : persist mono close
        trade_type = "sl_close" if event.exit_reason in ("sl",) else "tp_close"
        if event.exit_reason in ("force_close", "emergency_close"):
            trade_type = "force_close"
        leverage = self._config.risk.position.default_leverage
        margin = pos.entry_price * pos.quantity / leverage
        pnl_pct = (net_pnl / margin * 100) if margin > 0 else 0.0
        await self._persist_live_trade(
            trade_type, futures_sym, close_side, pos.direction,
            pos.quantity, exit_price,
            strategy_name=event.strategy_name,
            order_id=close_order.get("id", ""),
            fee=exit_fee or 0,
            pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 2),
            leverage=leverage,
            context=f"mono_{event.exit_reason or 'unknown'}",
        )

        # 4. Enregistrer et notifier
        from backend.execution.risk_manager import LiveTradeResult

        self._risk_manager.record_trade_result(LiveTradeResult(
            net_pnl=net_pnl,
            timestamp=datetime.now(tz=timezone.utc),
            symbol=futures_sym,
            direction=pos.direction,
            exit_reason=event.exit_reason or "signal_exit",
            strategy_name=pos.strategy_name,
        ))
        self._risk_manager.unregister_position(futures_sym)

        await self._notifier.notify_live_order_closed(
            futures_sym, pos.direction,
            pos.entry_price, exit_price,
            net_pnl, event.exit_reason or "signal_exit",
            pos.strategy_name,
        )

        del self._positions[futures_sym]

    async def _cancel_pending_orders(self, symbol: str) -> None:
        """Annule les ordres SL/TP en attente pour un symbole."""
        pos = self._positions.get(symbol)
        if pos is None:
            return

        for order_id, label in [
            (pos.sl_order_id, "SL"),
            (pos.tp_order_id, "TP"),
        ]:
            if order_id:
                try:
                    await self._exchange.cancel_order(
                        order_id, pos.symbol,
                    )
                    logger.debug("Executor: {} annulé ({})", label, order_id)
                except Exception as e:
                    # L'ordre peut déjà être exécuté ou annulé
                    logger.debug("Executor: cancel {} ignoré: {}", label, e)

    # ─── Surveillance positions (délégué à order_monitor.py) ────────────

    async def _watch_orders_loop(self) -> None:
        await _monitor.watch_orders_loop(self)

    async def _process_watched_order(self, order: dict) -> None:
        await _monitor.process_watched_order(self, order)

    async def _poll_positions_loop(self) -> None:
        await _monitor.poll_positions_loop(self)

    async def _check_position_still_open(self, symbol: str) -> None:
        await _monitor.check_position_still_open(self, symbol)

    async def _check_grid_still_open(self, symbol: str) -> None:
        await _monitor.check_grid_still_open(self, symbol)

    async def _handle_exchange_close(
        self, symbol: str, exit_price: float, exit_reason: str,
        exit_fee: float | None = None,
    ) -> None:
        await _monitor.handle_exchange_close(self, symbol, exit_price, exit_reason, exit_fee)

    # ─── Réconciliation au boot (délégué à boot_reconciler.py) ──────────

    async def _reconcile_on_boot(self) -> None:
        await _reconciler.reconcile_on_boot(self)

    async def _reconcile_symbol(self, futures_sym: str) -> None:
        await _reconciler._reconcile_symbol(self, futures_sym)

    async def _reconcile_grid_symbol(self, futures_sym: str) -> None:
        await _reconciler._reconcile_grid_symbol(self, futures_sym)

    async def _cancel_orphan_orders(self) -> None:
        await _reconciler.cancel_orphan_orders(self)

    async def _fetch_exit_price(self, symbol: str) -> float:
        """Récupère le prix de sortie réel depuis l'historique Bitget."""
        try:
            trades = await self._exchange.fetch_my_trades(
                symbol, limit=5,
            )
            if trades:
                # Dernier trade = le plus récent
                return float(trades[-1].get("price", 0))
        except Exception as e:
            logger.warning("Executor: impossible de fetch exit price: {}", e)

        return 0.0

    async def _fetch_fill_price(
        self,
        order_id: str,
        symbol: str,
        fallback_price: float,
    ) -> tuple[float, float | None]:
        """Récupère le prix de fill réel et la fee depuis Bitget (Hotfix 34).

        Stratégie :
        1. fetch_order(order_id) → order.average + order.fee.cost
        2. Fallback : fetch_my_trades(symbol) filtré par order_id
        3. Dernier recours : (fallback_price, None)

        Returns:
            (avg_price, total_fee) — fee=float si données réelles, None si fallback.
        """
        # 1. fetch_order (souvent suffisant après quelques ms)
        if order_id:
            try:
                order = await self._exchange.fetch_order(order_id, symbol)
                avg = order.get("average")
                if avg and float(avg) > 0:
                    fee_info = order.get("fee") or {}
                    fee_cost = float(fee_info.get("cost") or 0) if fee_info.get("cost") is not None else None
                    return float(avg), fee_cost
            except Exception as e:
                logger.debug("Executor: fetch_order {} échoué: {}", order_id, e)

        # 2. fetch_my_trades (fallback, laisser le fill se propager)
        await asyncio.sleep(0.3)
        if order_id:
            try:
                trades = await self._exchange.fetch_my_trades(symbol, limit=10)
                matched = [t for t in trades if t.get("order") == order_id]
                if matched:
                    total_qty = sum(float(t.get("amount", 0)) for t in matched)
                    total_cost = sum(
                        float(t.get("price", 0)) * float(t.get("amount", 0))
                        for t in matched
                    )
                    total_fee = sum(
                        float((t.get("fee") or {}).get("cost") or 0)
                        for t in matched
                    )
                    if total_qty > 0:
                        return total_cost / total_qty, total_fee
            except Exception as e:
                logger.debug("Executor: fetch_my_trades {} échoué: {}", symbol, e)

        # 3. Fallback paper price — fee=None signale l'absence de données réelles
        logger.warning(
            "Executor: FALLBACK prix paper pour {} order={} (fill Bitget indisponible)",
            symbol, order_id,
        )
        return fallback_price, None

    async def _determine_exit_reason(self, symbol: str) -> str:
        """Détermine la raison de fermeture (SL ou TP) depuis les ordres."""
        pos = self._positions.get(symbol)
        if pos is None:
            return "unknown"

        for order_id, reason in [
            (pos.sl_order_id, "sl"),
            (pos.tp_order_id, "tp"),
        ]:
            if order_id:
                try:
                    order = await self._exchange.fetch_order(
                        order_id, symbol,
                    )
                    if order.get("status") in ("closed", "filled"):
                        return reason
                except Exception as e:
                    logger.debug(
                        "Executor: échec fetch_order {} pour exit_reason: {}",
                        order_id, e,
                    )

        return "unknown"

    # ─── Partial fill protection ─────────────────────────────────────

    def _get_min_quantity(self, futures_sym: str) -> float:
        """Retourne la quantité minimale tradeable pour un symbol."""
        market = self._markets.get(futures_sym)
        if market:
            return float(
                market.get("limits", {}).get("amount", {}).get("min") or 0
            )
        return 0.0

    async def _handle_partial_close_fill(
        self,
        futures_sym: str,
        close_side: str,
        requested_qty: float,
        filled_qty: float,
        strategy_name: str,
    ) -> None:
        """Gère un fill partiel sur un close grid.

        Compare filled vs requested avec tolérance min_qty.
        Si résidu significatif : retry market order, sinon ignore.
        """
        min_qty = self._get_min_quantity(futures_sym)
        residual_raw = abs(requested_qty - filled_qty)

        if residual_raw < min_qty:
            return  # Full fill (ou résidu < min tradeable)

        residual = self._round_quantity(residual_raw, futures_sym)

        logger.critical(
            "Executor: PARTIAL FILL close {} — demandé={}, rempli={}, résidu={}",
            futures_sym, requested_qty, filled_qty, residual,
        )

        # Retry : 2ème market order sur le résidu
        try:
            retry_order = await self._exchange.create_order(
                futures_sym, "market", close_side, residual,
                params={"reduceOnly": True},
            )
            self._record_order(
                "close_residual", futures_sym, close_side, residual,
                retry_order, strategy_name, "partial_fill_retry",
            )
            logger.info(
                "Executor: résidu {} fermé — 2ème market order {}", futures_sym, residual,
            )
        except Exception as e:
            logger.critical(
                "Executor: ÉCHEC fermeture résidu {} : {}", futures_sym, e,
            )

        await self._notifier.notify_anomaly(
            AnomalyType.PARTIAL_FILL,
            f"Partial fill {futures_sym}: rempli={filled_qty}/{requested_qty}, résidu={residual}",
        )

    async def _verify_no_residual_position(
        self,
        futures_sym: str,
        close_side: str,
        strategy_name: str,
    ) -> None:
        """Vérifie via fetch_positions qu'il n'y a plus de position sur ce symbol.

        Filet de sécurité post-close : si Bitget montre encore une position,
        envoie un market close immédiat.
        """
        await asyncio.sleep(1.5)  # laisser Bitget propager le fill
        try:
            positions = await self._fetch_positions_safe(futures_sym)
        except Exception as e:
            logger.warning(
                "Executor: vérif post-close {} échouée: {}", futures_sym, e,
            )
            return

        for pos in positions:
            contracts = abs(float(pos.get("contracts") or 0))
            if contracts > 0:
                logger.critical(
                    "Executor: POSITION RÉSIDUELLE après close {} : {} contracts",
                    futures_sym, contracts,
                )
                rounded = self._round_quantity(contracts, futures_sym)
                try:
                    cleanup_order = await self._exchange.create_order(
                        futures_sym, "market", close_side, rounded,
                        params={"reduceOnly": True},
                    )
                    self._record_order(
                        "close_residual", futures_sym, close_side, rounded,
                        cleanup_order, strategy_name, "post_close_cleanup",
                    )
                    logger.info(
                        "Executor: position résiduelle {} fermée ({} contracts)",
                        futures_sym, rounded,
                    )
                except Exception as e:
                    logger.critical(
                        "Executor: ÉCHEC cleanup résidu {} : {}", futures_sym, e,
                    )

                await self._notifier.notify_anomaly(
                    AnomalyType.PARTIAL_FILL,
                    f"Position résiduelle {futures_sym}: {contracts} contracts après close",
                )
                return

    # ─── Helpers ───────────────────────────────────────────────────────

    async def _fetch_positions_safe(self, symbol: str | None = None) -> list[dict]:
        """Fetch positions depuis Bitget (mainnet only)."""
        if symbol:
            return await self._exchange.fetch_positions([symbol])
        return await self._exchange.fetch_positions()

    def _round_quantity(self, quantity: float, futures_symbol: str) -> float:
        """Arrondit la quantité via ccxt (gère tick_size et decimal_places)."""
        try:
            rounded = float(
                self._exchange.amount_to_precision(futures_symbol, quantity),
            )
        except Exception:
            # Fallback sur config
            for asset in self._config.assets:
                if to_futures_symbol(asset.symbol) == futures_symbol:
                    step = asset.min_order_size
                    return max(step, round(quantity / step) * step)
            return quantity

        # Respecter le min_amount
        market = self._markets.get(futures_symbol)
        if market:
            min_amount = (
                market.get("limits", {}).get("amount", {}).get("min") or 0
            )
            return max(min_amount, rounded)
        return rounded

    def _round_price(self, price: float, futures_symbol: str) -> float:
        """Arrondit un prix via ccxt (gère tick_size et decimal_places)."""
        try:
            return float(
                self._exchange.price_to_precision(futures_symbol, price),
            )
        except Exception:
            return price

    def _calculate_pnl(
        self,
        direction: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
    ) -> float:
        """Calcule le P&L net (approximatif, fees réelles via l'exchange)."""
        if direction == "LONG":
            gross = (exit_price - entry_price) * quantity
        else:
            gross = (entry_price - exit_price) * quantity

        # Fees approximatives (taker entry + taker/maker exit)
        taker_fee = self._config.risk.fees.taker_percent / 100
        entry_fee = quantity * entry_price * taker_fee
        exit_fee = quantity * exit_price * taker_fee
        return gross - entry_fee - exit_fee

    def _calculate_real_pnl(
        self,
        direction: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
        entry_fees: float,
        exit_fees: float,
    ) -> float:
        """P&L net avec fees réelles Bitget (absolues en USDT, Hotfix 34).

        Utilise les fees retournées par fetch_order/fetch_my_trades.
        Ne remplace PAS _calculate_pnl() qui reste le fallback pour la réconciliation.
        """
        if direction == "LONG":
            gross = (exit_price - entry_price) * quantity
        else:
            gross = (entry_price - exit_price) * quantity
        return gross - entry_fees - exit_fees

    # ─── Status ────────────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Retourne le statut de l'executor pour /health et le dashboard."""
        # Backward compat: "position" (première) + "positions" (liste complète)
        pos_info = None
        positions_list: list[dict[str, Any]] = []

        default_leverage = self._config.risk.position.default_leverage

        for pos in self._positions.values():
            notional = pos.entry_price * pos.quantity
            info = {
                "symbol": pos.symbol,
                "direction": pos.direction,
                "entry_price": pos.entry_price,
                "quantity": pos.quantity,
                "sl_price": pos.sl_price,
                "tp_price": pos.tp_price,
                "strategy_name": pos.strategy_name,
                "leverage": default_leverage,
                "notional": notional,
                "entry_time": pos.entry_time.isoformat(),
            }
            positions_list.append(info)
            if pos_info is None:
                pos_info = info

        # Grids enrichies (Sprint 39)
        executor_grids: dict[str, dict[str, Any]] = {}
        for futures_sym, gs in self._grid_states.items():
            info = self._enrich_grid_position(futures_sym, gs)
            positions_list.append(info)
            if pos_info is None:
                pos_info = info
            # Clé format paper : strategy:spot_symbol
            spot_sym = futures_sym.split(":")[0] if ":" in futures_sym else futures_sym
            executor_grids[f"{gs.strategy_name}:{spot_sym}"] = info

        now = datetime.now(tz=timezone.utc)
        pending_entries = [
            {
                "symbol": futures_sym,
                "level": pending.level_index,
                "order_id": pending.order_id,
                "entry_price": pending.entry_price,
                "quantity": pending.quantity,
                "direction": pending.direction,
                "strategy_name": pending.strategy_name,
                "age_seconds": int((now - pending.placed_at).total_seconds()),
            }
            for futures_sym, level_orders in self._pending_entry_orders.items()
            for pending in level_orders.values()
        ]

        result: dict[str, Any] = {
            "strategy_name": self._strategy_name,
            "enabled": self.is_enabled,
            "connected": self.is_connected,
            "exchange_balance": self._exchange_balance,
            "position": pos_info,
            "positions": positions_list,
            "pending_entries": pending_entries,
            "pending_entry_count": len(pending_entries),
            "pending_margin": round(self._pending_notional, 4),
            "risk_manager": self._risk_manager.get_status(),
        }

        # Grid state au format paper-compatible (Sprint 39)
        if executor_grids:
            result["executor_grid_state"] = {
                "grid_positions": executor_grids,
                "summary": {
                    "total_positions": sum(
                        g.get("levels", 0) for g in executor_grids.values()
                    ),
                    "total_assets": len(executor_grids),
                    "total_margin_used": round(
                        sum(g.get("margin_used", 0) for g in executor_grids.values()), 2,
                    ),
                    "total_unrealized_pnl": round(
                        sum(g.get("unrealized_pnl", 0) for g in executor_grids.values()), 2,
                    ),
                },
            }

        if self._selector:
            result["selector"] = self._selector.get_status()

        return result

    def get_state_for_persistence(self) -> dict[str, Any]:
        """Retourne l'état à persister par le StateManager."""
        positions_data: dict[str, dict[str, Any]] = {}
        for symbol, pos in self._positions.items():
            positions_data[symbol] = {
                "symbol": pos.symbol,
                "direction": pos.direction,
                "entry_price": pos.entry_price,
                "quantity": pos.quantity,
                "entry_order_id": pos.entry_order_id,
                "sl_order_id": pos.sl_order_id,
                "tp_order_id": pos.tp_order_id,
                "entry_time": pos.entry_time.isoformat(),
                "strategy_name": pos.strategy_name,
                "sl_price": pos.sl_price,
                "tp_price": pos.tp_price,
                "entry_fee": pos.entry_fee,
            }

        grid_states_data: dict[str, dict[str, Any]] = {}
        for sym, gs in self._grid_states.items():
            grid_states_data[sym] = {
                "symbol": gs.symbol,
                "direction": gs.direction,
                "strategy_name": gs.strategy_name,
                "leverage": gs.leverage,
                "sl_order_id": gs.sl_order_id,
                "sl_price": gs.sl_price,
                "opened_at": gs.opened_at.isoformat(),
                "processed_entry_order_ids": sorted(gs.processed_entry_order_ids),
                "positions": [
                    {
                        "level": p.level,
                        "entry_price": p.entry_price,
                        "quantity": p.quantity,
                        "entry_order_id": p.entry_order_id,
                        "entry_time": p.entry_time.isoformat(),
                        "entry_fee": p.entry_fee,
                    }
                    for p in gs.positions
                ],
            }

        # Phase 2 : cooldown anti-churning
        last_close_times_data = {
            sym: ts.isoformat() for sym, ts in self._last_close_time.items()
        }

        return {
            "positions": positions_data,
            "grid_states": grid_states_data,
            "risk_manager": self._risk_manager.get_state(),
            "order_history": list(self._order_history),
            "last_close_times": last_close_times_data,
            "pending_entry_orders": {
                sym: {
                    str(idx): {
                        "order_id": p.order_id,
                        "futures_sym": p.futures_sym,
                        "level_index": p.level_index,
                        "entry_price": p.entry_price,
                        "quantity": p.quantity,
                        "direction": p.direction,
                        "strategy_name": p.strategy_name,
                        "side": p.side,
                        "level_margin": p.level_margin,
                        "placed_at": p.placed_at.isoformat(),
                    }
                    for idx, p in level_orders.items()
                }
                for sym, level_orders in self._pending_entry_orders.items()
            },
        }

    def restore_positions(self, state: dict[str, Any]) -> None:
        """Restaure les positions depuis l'état sauvegardé.

        Backward compat : accepte l'ancien format {"position": {...}}
        et le nouveau format {"positions": {"BTC/USDT:USDT": {...}, ...}}.
        """
        # Nouveau format : {"positions": {"BTC/USDT:USDT": {...}, ...}}
        positions_data = state.get("positions")

        if positions_data and isinstance(positions_data, dict):
            for symbol, pos_data in positions_data.items():
                self._positions[symbol] = self._restore_single_position(pos_data)
                logger.info(
                    "Executor: position restaurée — {} {} @ {:.2f}",
                    self._positions[symbol].direction,
                    symbol,
                    self._positions[symbol].entry_price,
                )
        # Ancien format : {"position": {...}} (single position)
        pos_data = state.get("position") if not positions_data else None
        if pos_data is not None:
            symbol = pos_data["symbol"]
            self._positions[symbol] = self._restore_single_position(pos_data)
            logger.info(
                "Executor: position restaurée (ancien format) — {} {} @ {:.2f}",
                self._positions[symbol].direction,
                symbol,
                self._positions[symbol].entry_price,
            )

        # Grid states (Sprint 12)
        for sym, gs_data in state.get("grid_states", {}).items():
            self._grid_states[sym] = GridLiveState(
                symbol=gs_data["symbol"],
                direction=gs_data["direction"],
                strategy_name=gs_data["strategy_name"],
                leverage=gs_data.get("leverage", 6),
                sl_order_id=gs_data.get("sl_order_id"),
                sl_price=gs_data.get("sl_price", 0.0),
                opened_at=datetime.fromisoformat(gs_data["opened_at"]),
                processed_entry_order_ids=set(
                    gs_data.get("processed_entry_order_ids", []),
                ),
                positions=[
                    GridLivePosition(
                        level=p["level"],
                        entry_price=p["entry_price"],
                        quantity=p["quantity"],
                        entry_order_id=p["entry_order_id"],
                        entry_time=datetime.fromisoformat(p["entry_time"]),
                        entry_fee=p.get("entry_fee", 0.0),
                    )
                    for p in gs_data.get("positions", [])
                ],
            )
            logger.info(
                "Executor: grid restaurée — {} {} niveaux",
                sym, len(self._grid_states[sym].positions),
            )

        # Order history (Sprint 32)
        order_history = state.get("order_history", [])
        self._order_history = deque(order_history, maxlen=200)
        if order_history:
            logger.info("Executor: {} ordres restaurés dans l'historique", len(order_history))

        # Phase 2 : cooldown anti-churning
        for sym, ts_str in state.get("last_close_times", {}).items():
            try:
                self._last_close_time[sym] = datetime.fromisoformat(ts_str)
            except (ValueError, TypeError):
                pass

        # Pending entry orders (Sprint limit orders)
        for sym, level_orders_data in state.get("pending_entry_orders", {}).items():
            sym_orders: dict[int, PendingEntryOrder] = {}
            for idx_str, p_data in level_orders_data.items():
                try:
                    sym_orders[int(idx_str)] = PendingEntryOrder(
                        order_id=p_data["order_id"],
                        futures_sym=p_data["futures_sym"],
                        level_index=p_data["level_index"],
                        entry_price=p_data["entry_price"],
                        quantity=p_data["quantity"],
                        direction=p_data["direction"],
                        strategy_name=p_data["strategy_name"],
                        side=p_data["side"],
                        level_margin=p_data.get("level_margin", 0.0),
                        placed_at=datetime.fromisoformat(p_data["placed_at"]),
                    )
                except (KeyError, ValueError, TypeError) as e:
                    logger.warning("Executor: skip pending entry restore {}: {}", idx_str, e)
            if sym_orders:
                self._pending_entry_orders[sym] = sym_orders
                total_margin = sum(p.level_margin for p in sym_orders.values())
                self._pending_notional += total_margin
                logger.info(
                    "Executor: {} pending entry orders restaurés pour {}",
                    len(sym_orders), sym,
                )

    # ─── Grid helpers ───────────────────────────────────────────────────

    @staticmethod
    def _is_grid_strategy(strategy_name: str) -> bool:
        """Vérifie si la stratégie est de type grid/DCA."""
        from backend.optimization import is_grid_strategy

        return is_grid_strategy(strategy_name)

    def _get_grid_sl_percent(
        self,
        strategy_name: str,
        symbol: str | None = None,
    ) -> float:
        """Resolve sl_percent, including the live per-asset override."""
        strat_config = getattr(self._config.strategies, strategy_name, None)
        if strat_config and hasattr(strat_config, "sl_percent"):
            if symbol and hasattr(strat_config, "get_params_for_symbol"):
                params = strat_config.get_params_for_symbol(symbol)
                if isinstance(params, dict):
                    return float(params.get("sl_percent", strat_config.sl_percent))
            return float(strat_config.sl_percent)
        return 20.0

    def _get_leverage_for_symbol(self, symbol: str) -> int:
        """Détermine le leverage de la stratégie assignée au symbol (boot)."""
        strategies = self._config.strategies
        for name in strategies.model_fields:
            strat_cfg = getattr(strategies, name, None)
            if strat_cfg is None:
                continue
            per_asset = getattr(strat_cfg, "per_asset", None)
            if not isinstance(per_asset, dict) or symbol not in per_asset:
                continue
            enabled = getattr(strat_cfg, "enabled", False)
            if not enabled:
                continue
            lev = getattr(strat_cfg, "leverage", None)
            if isinstance(lev, int) and lev > 0:
                return lev
        return self._config.risk.position.default_leverage

    def _get_grid_leverage(
        self,
        strategy_name: str,
        symbol: str | None = None,
    ) -> int:
        """Resolve leverage, including a possible per-asset override."""
        strat_config = getattr(self._config.strategies, strategy_name, None)
        if strat_config and hasattr(strat_config, "leverage"):
            if symbol and hasattr(strat_config, "get_params_for_symbol"):
                params = strat_config.get_params_for_symbol(symbol)
                if isinstance(params, dict):
                    return int(params.get("leverage", strat_config.leverage))
            return int(strat_config.leverage)
        return 6

    # ─── Enrichissement métriques live (Sprint 39) ───────────────────────

    def _enrich_grid_position(
        self, futures_sym: str, gs: GridLiveState,
    ) -> dict[str, Any]:
        """Enrichit un GridLiveState avec métriques temps réel (prix, P&L, TP/SL).

        Suit le même pattern que _check_grid_exit() pour les indicateurs.
        Matche le format de Simulator.get_grid_state() pour compatibilité frontend.
        Graceful degradation : si DataEngine/Simulator absents, champs enrichis = None/0.
        """
        import math

        spot_sym = futures_sym.split(":")[0] if ":" in futures_sym else futures_sym
        strategy = self._get_effective_strategy(gs.strategy_name, spot_sym)

        avg_entry = gs.avg_entry_price
        total_qty = gs.total_quantity
        notional = avg_entry * total_qty
        leverage = gs.leverage if gs.leverage > 0 else 6
        margin = notional / leverage if leverage > 0 else 0.0
        levels_max = self._get_grid_num_levels(gs.strategy_name, spot_sym)

        # Durée
        now = datetime.now(tz=timezone.utc)
        duration_hours = round((now - gs.opened_at).total_seconds() / 3600, 1)

        # Prix courant depuis DataEngine (fallback multi-TF)
        current_price: float | None = None
        if self._data_engine is not None:
            buffers = getattr(self._data_engine, "_buffers", {})
            symbol_buffers = buffers.get(spot_sym, {})
            for tf in ("1m", "5m", "15m", "1h"):
                tf_candles = symbol_buffers.get(tf, [])
                if tf_candles:
                    current_price = tf_candles[-1].close
                    break

        # P&L non réalisé via GridState existant
        grid_state = self._live_state_to_grid_state(futures_sym, current_price)
        unrealized_pnl = round(grid_state.unrealized_pnl, 2)
        unrealized_pnl_pct = round(
            unrealized_pnl / margin * 100 if margin > 0 else 0.0, 2,
        )

        # TP/SL depuis stratégie + contexte runner paper
        tp_price: float | None = None
        sl_price: float | None = None

        if strategy is not None and self._simulator is not None:
            ctx = self._simulator.get_runner_context(gs.strategy_name, spot_sym)
            if ctx is not None:
                strategy_tf = getattr(strategy._config, "timeframe", "1h")
                tf_indicators = ctx.indicators.get(strategy_tf, {})

                raw_tp = strategy.get_tp_price(grid_state, tf_indicators)
                raw_sl = strategy.get_sl_price(grid_state, tf_indicators)

                if not math.isnan(raw_tp):
                    tp_price = round(raw_tp, 6)
                if not math.isnan(raw_sl):
                    sl_price = round(raw_sl, 6)

        # Fallback SL depuis l'ordre exchange
        if sl_price is None and gs.sl_price > 0:
            sl_price = gs.sl_price

        # Distances
        tp_distance_pct: float | None = None
        sl_distance_pct: float | None = None
        if current_price and current_price > 0:
            if tp_price is not None:
                tp_distance_pct = round(
                    (tp_price - current_price) / current_price * 100, 2,
                )
            if sl_price is not None:
                sl_distance_pct = round(
                    (sl_price - current_price) / current_price * 100, 2,
                )

        # P&L par niveau
        direction = Direction(gs.direction)
        per_level: list[dict[str, Any]] = []
        for p in gs.positions:
            level_pnl: float | None = None
            level_pnl_pct: float | None = None
            if current_price is not None and current_price > 0:
                if direction == Direction.LONG:
                    level_pnl = (current_price - p.entry_price) * p.quantity
                else:
                    level_pnl = (p.entry_price - current_price) * p.quantity
                level_margin = (p.entry_price * p.quantity) / leverage if leverage > 0 else 0.0
                level_pnl_pct = (
                    round(level_pnl / level_margin * 100, 2) if level_margin > 0 else 0.0
                )
                level_pnl = round(level_pnl, 2)

            per_level.append({
                "level": p.level,
                "entry_price": p.entry_price,
                "quantity": p.quantity,
                "entry_time": p.entry_time.isoformat(),
                "direction": gs.direction,
                "pnl_usd": level_pnl,
                "pnl_pct": level_pnl_pct,
            })

        return {
            "symbol": gs.symbol,
            "direction": gs.direction,
            "entry_price": avg_entry,
            "quantity": total_qty,
            "sl_price": sl_price if sl_price is not None else gs.sl_price,
            "tp_price": tp_price if tp_price is not None else 0.0,
            "strategy_name": gs.strategy_name,
            "type": "grid",
            "levels": len(gs.positions),
            "levels_max": levels_max,
            "leverage": leverage,
            "notional": round(notional, 2),
            "entry_time": gs.opened_at.isoformat(),
            # Champs enrichis (Sprint 39)
            "current_price": current_price,
            "unrealized_pnl": unrealized_pnl,
            "unrealized_pnl_pct": unrealized_pnl_pct,
            "tp_distance_pct": tp_distance_pct,
            "sl_distance_pct": sl_distance_pct,
            "margin_used": round(margin, 2),
            "duration_hours": duration_hours,
            "positions": per_level,
        }

    def _get_grid_num_levels(
        self,
        strategy_name: str,
        symbol: str | None = None,
    ) -> int:
        """Resolve num_levels, including the live per-asset override."""
        strat_config = getattr(self._config.strategies, strategy_name, None)
        if strat_config and hasattr(strat_config, "num_levels"):
            if symbol and hasattr(strat_config, "get_params_for_symbol"):
                params = strat_config.get_params_for_symbol(symbol)
                if isinstance(params, dict):
                    return max(1, int(params.get("num_levels", strat_config.num_levels)))
            return max(1, int(strat_config.num_levels))
        return 4

    @staticmethod
    def _restore_single_position(pos_data: dict[str, Any]) -> LivePosition:
        """Crée une LivePosition depuis un dict sérialisé."""
        return LivePosition(
            symbol=pos_data["symbol"],
            direction=pos_data["direction"],
            entry_price=pos_data["entry_price"],
            quantity=pos_data["quantity"],
            entry_order_id=pos_data["entry_order_id"],
            sl_order_id=pos_data.get("sl_order_id"),
            tp_order_id=pos_data.get("tp_order_id"),
            entry_time=datetime.fromisoformat(pos_data["entry_time"]),
            strategy_name=pos_data.get("strategy_name", ""),
            sl_price=pos_data.get("sl_price", 0),
            tp_price=pos_data.get("tp_price", 0),
            entry_fee=pos_data.get("entry_fee", 0.0),
        )
