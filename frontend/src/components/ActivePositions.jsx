/**
 * ActivePositions — Bandeau des positions ouvertes au-dessus du Scanner.
 * Props : wsData
 *
 * Paper et live sont deux moteurs indépendants : on les sépare visuellement.
 * Les grilles paper dont le runner est en kill switch sont marquées « GELÉ »
 * (elles restent ouvertes, mais leur TP/SL n'est plus traité).
 */
import { useState } from 'react'
import { formatPrice } from '../utils/format'
import {
  isPaperGridFrozen,
  splitGrids,
  sumGrids,
} from '../utils/positions'

const SOURCE_STORAGE_KEY = 'scalp-radar-positions-source'

const SOURCE_MODES = [
  { id: 'all', label: 'Tout' },
  { id: 'live', label: 'Live' },
  { id: 'paper', label: 'Paper' },
]

function loadSourceMode() {
  try {
    const saved = localStorage.getItem(SOURCE_STORAGE_KEY)
    return SOURCE_MODES.some(m => m.id === saved) ? saved : 'all'
  } catch {
    return 'all'
  }
}

function formatPnl(value) {
  if (value == null) return null
  const abs = Math.abs(value)
  if (abs >= 10000) return `${(value / 1000).toFixed(1)}K$`
  return `${value.toFixed(2)}$`
}

function monoPaperSource(pos) {
  return { strategy: pos.strategy_name || pos.strategy, source: 'paper' }
}

export default function ActivePositions({ wsData }) {
  const [sourceMode, setSourceMode] = useState(loadSourceMode)
  const [expandedGrid, setExpandedGrid] = useState(null)

  function changeSourceMode(next) {
    setSourceMode(next)
    try {
      localStorage.setItem(SOURCE_STORAGE_KEY, next)
    } catch {
      /* localStorage indisponible */
    }
  }

  const killSwitch = wsData?.kill_switch || false

  const { liveGrids, activePaperGrids, frozenPaperGrids } = splitGrids(wsData)
  const liveStats = sumGrids(liveGrids)
  const paperStats = sumGrids(activePaperGrids)
  const frozenStats = sumGrids(frozenPaperGrids)

  const simPositions = wsData?.simulator_positions || []
  const monoPaper = simPositions.filter(p => p.type !== 'grid')
  const monoLive = (wsData?.executor?.positions || []).filter(p => p.type !== 'grid')
  const monoPaperActive = monoPaper.filter(p => !isPaperGridFrozen(wsData, monoPaperSource(p)))
  const monoPaperFrozen = monoPaper.filter(p => isPaperGridFrozen(wsData, monoPaperSource(p)))

  const liveCount = liveStats.levels + monoLive.length
  const paperCount = paperStats.levels + monoPaperActive.length
  const frozenCount = frozenStats.levels + monoPaperFrozen.length
  const liveAssets = liveStats.assets + monoLive.length
  const paperAssets = paperStats.assets + monoPaperActive.length
  const frozenAssets = frozenStats.assets + monoPaperFrozen.length

  const showLive = sourceMode !== 'paper'
  const showPaper = sourceMode !== 'live'

  const hasVisibleLive = showLive && liveCount > 0
  const hasVisiblePaper = showPaper && paperCount > 0
  const hasVisibleFrozen = showPaper && frozenCount > 0
  const hasVisiblePositions = hasVisibleLive || hasVisiblePaper || hasVisibleFrozen

  return (
    <div className="active-positions-banner">
      {/* Sélecteur de source + résumé séparé live / paper / gelé */}
      <div className="positions-toolbar">
        <div className="positions-source-toggle" role="group" aria-label="Source des positions">
          {SOURCE_MODES.map(m => (
            <button
              key={m.id}
              type="button"
              className={`positions-source-btn${sourceMode === m.id ? ' active' : ''}`}
              onClick={() => changeSourceMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="positions-summary">
          {showLive && (
            <span className="positions-summary__chip positions-summary__chip--live">
              LIVE · {liveCount} niv. / {liveAssets} assets
              {liveStats.margin > 0 && <> · marge {liveStats.margin.toFixed(0)}$</>}
              {liveStats.assets > 0 && (
                <> · P&L {liveStats.pnl >= 0 ? '+' : ''}{formatPnl(liveStats.pnl)}</>
              )}
            </span>
          )}
          {showPaper && (
            <span className="positions-summary__chip positions-summary__chip--paper">
              PAPER · {paperCount} niv. / {paperAssets} assets
            </span>
          )}
          {showPaper && frozenCount > 0 && (
            <span className="positions-summary__chip positions-summary__chip--frozen">
              GELÉ · {frozenCount} niv. / {frozenAssets} assets
            </span>
          )}
        </div>
      </div>

      {!hasVisiblePositions && (
        <div className="text-xs muted" style={{ padding: '2px 0' }}>
          {sourceMode === 'live'
            ? 'Aucune position live ouverte.'
            : sourceMode === 'paper'
              ? 'Aucune position paper.'
              : killSwitch && frozenCount === 0
                ? 'Aucune position · Kill switch actif'
                : 'Aucune position · En attente de signal'}
        </div>
      )}

      {/* LIVE */}
      {hasVisibleLive && (
        <div className="positions-section">
          <div className="positions-col-header positions-col-header--live">
            Live — ordres réels Bitget
          </div>
          <GridList
            grids={liveGrids}
            frozen={false}
            expandedGrid={expandedGrid}
            onToggle={(key) => setExpandedGrid(prev => prev === key ? null : key)}
          />
          {monoLive.map((pos, i) => {
            const spotSymbol = (pos.symbol || '').split(':')[0]
            return (
              <PositionRow
                key={`live-${i}`}
                pos={pos}
                source="LIVE"
                currentPrice={wsData?.prices?.[spotSymbol]?.last}
              />
            )
          })}
        </div>
      )}

      {/* PAPER actif */}
      {hasVisiblePaper && (
        <div className="positions-section">
          <div className="positions-col-header positions-col-header--paper">
            Paper actif — simulation
          </div>
          <GridList
            grids={activePaperGrids}
            frozen={false}
            expandedGrid={expandedGrid}
            onToggle={(key) => setExpandedGrid(prev => prev === key ? null : key)}
          />
          {monoPaperActive.map((pos, i) => (
            <PositionRow
              key={`sim-${i}`}
              pos={pos}
              source="PAPER"
              currentPrice={wsData?.prices?.[pos.symbol]?.last}
            />
          ))}
        </div>
      )}

      {/* PAPER gelé */}
      {hasVisibleFrozen && (
        <div className="positions-section positions-section--frozen">
          <div className="positions-col-header positions-col-header--frozen">
            Paper gelé — kill switch, TP/SL inactifs
          </div>
          <GridList
            grids={frozenPaperGrids}
            frozen
            expandedGrid={expandedGrid}
            onToggle={(key) => setExpandedGrid(prev => prev === key ? null : key)}
          />
          {monoPaperFrozen.map((pos, i) => (
            <PositionRow
              key={`sim-frozen-${i}`}
              pos={pos}
              source="PAPER"
              frozen
              currentPrice={wsData?.prices?.[pos.symbol]?.last}
            />
          ))}
        </div>
      )}
    </div>
  )
}

function GridList({ grids, frozen, expandedGrid, onToggle }) {
  if (!grids.length) return null

  return (
    <div>
      {grids.map(g => {
        const key = `${g.strategy}:${g.symbol}`
        return (
          <div key={key}>
            <div
              className={`active-position-item${frozen ? ' active-position-item--frozen' : ''}`}
              style={{ cursor: 'pointer' }}
              onClick={() => onToggle(key)}
              title={frozen
                ? 'Runner en kill switch : cette position paper reste ouverte mais n\'est plus gérée (TP/SL inactifs).'
                : undefined}
            >
              <span>{g.direction === 'LONG' ? '\u{1F7E2}' : '\u{1F534}'}</span>
              <span className={`badge ${g.direction === 'LONG' ? 'badge-long' : 'badge-short'}`}>
                {g.direction}
              </span>
              <span style={{ fontWeight: 600 }}>{g.symbol}</span>
              <span className="text-xs muted">{g.strategy}</span>
              {g.leverage && (
                <span className="badge" style={{ fontSize: 9, background: 'var(--surface-2)', color: 'var(--text-dim)' }}>
                  x{g.leverage}
                </span>
              )}
              <span className="badge" style={{ fontSize: 9, background: 'var(--surface)', color: 'var(--text-dim)' }}>
                {g.levels_open}/{g.levels_max}
              </span>
              <span className="mono text-xs">avg@ {formatPrice(g.avg_entry)}</span>
              <span className={`mono text-xs ${g.unrealized_pnl >= 0 ? 'pnl-pos' : 'pnl-neg'}`}>
                {g.unrealized_pnl >= 0 ? '+' : ''}{formatPnl(g.unrealized_pnl)}
                <span className="text-xs muted"> ({g.unrealized_pnl_pct >= 0 ? '+' : ''}{g.unrealized_pnl_pct?.toFixed(1)}%)</span>
              </span>
              {g.tp_distance_pct != null && (
                <span className="text-xs" style={{ color: 'var(--accent)' }}>
                  TP {g.tp_distance_pct >= 0 ? '+' : ''}{g.tp_distance_pct.toFixed(1)}%
                </span>
              )}
              {g.sl_distance_pct != null && (
                <span className="text-xs" style={{ color: 'var(--red)' }}>
                  SL {g.sl_distance_pct.toFixed(1)}%
                </span>
              )}
              {g.duration_hours != null && (
                <span className="text-xs muted">
                  {g.duration_hours >= 24 ? `${(g.duration_hours / 24).toFixed(1)}j` : `${g.duration_hours.toFixed(0)}h`}
                </span>
              )}
              <span style={{ marginLeft: 'auto', display: 'flex', gap: 4 }}>
                {frozen && (
                  <span className="badge badge-frozen" style={{ fontSize: 9 }}>
                    GELÉ
                  </span>
                )}
                <span
                  className={`badge ${g.source === 'live' ? 'badge-active' : 'badge-simulation'}`}
                  style={{ fontSize: 9 }}
                >
                  {g.source === 'live' ? 'LIVE' : 'PAPER'}
                </span>
              </span>
            </div>

            {/* Détail déplié : positions individuelles avec P&L */}
            {expandedGrid === key && (
              <div className="grid-detail-row">
                {(g.positions || []).map(p => (
                  <div key={p.level} className="active-position-item">
                    <span className="badge" style={{ fontSize: 9, background: 'var(--surface)', color: 'var(--text-dim)' }}>
                      Niv.{p.level + 1}
                    </span>
                    <span className="mono text-xs">@ {formatPrice(p.entry_price)}</span>
                    <span className="text-xs muted">qty: {p.quantity}</span>
                    {p.pnl_usd != null && (
                      <span className={`mono text-xs ${p.pnl_usd >= 0 ? 'pnl-pos' : 'pnl-neg'}`}>
                        {p.pnl_usd >= 0 ? '+' : ''}{p.pnl_usd.toFixed(2)}$
                      </span>
                    )}
                    <span className="text-xs muted">{new Date(p.entry_time).toLocaleString()}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

function PositionRow({ pos, source, frozen = false, currentPrice }) {
  const isLong = pos.direction === 'LONG'

  // P&L non réalisé
  let unrealizedPnl = null
  if (currentPrice != null && pos.entry_price != null && pos.quantity != null) {
    const diff = isLong
      ? (currentPrice - pos.entry_price) * pos.quantity
      : (pos.entry_price - currentPrice) * pos.quantity
    unrealizedPnl = diff
  }

  return (
    <div
      className={`active-position-item${frozen ? ' active-position-item--frozen' : ''}`}
      title={frozen
        ? 'Runner en kill switch : cette position paper reste ouverte mais n\'est plus gérée (TP/SL inactifs).'
        : undefined}
    >
      <span>{isLong ? '\u{1F7E2}' : '\u{1F534}'}</span>
      <span className={`badge ${isLong ? 'badge-long' : 'badge-short'}`}>
        {pos.direction}
      </span>
      <span style={{ fontWeight: 600 }}>{pos.symbol || '--'}</span>
      <span className="text-xs muted">{pos.strategy_name || pos.strategy || ''}</span>
      <span className="mono text-xs">@ {formatPrice(pos.entry_price)}</span>
      {unrealizedPnl != null && (
        <span className={`mono text-xs ${unrealizedPnl >= 0 ? 'pnl-pos' : 'pnl-neg'}`}>
          {unrealizedPnl >= 0 ? '+' : ''}{formatPnl(unrealizedPnl)}
        </span>
      )}
      <span style={{ marginLeft: 'auto', display: 'flex', gap: 4 }}>
        {frozen && (
          <span className="badge badge-frozen" style={{ fontSize: 9 }}>
            GELÉ
          </span>
        )}
        <span className={`badge ${source === 'LIVE' ? 'badge-active' : 'badge-simulation'}`} style={{ fontSize: 9 }}>
          {source}
        </span>
      </span>
    </div>
  )
}
