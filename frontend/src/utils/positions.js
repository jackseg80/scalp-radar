/**
 * Helpers de lecture des positions paper/live pour l'affichage.
 *
 * Le `grid_state` reçu par le frontend mélange les grilles paper et live.
 * Une grille paper peut appartenir à un runner gelé (kill switch) : elle
 * reste ouverte et persistée, mais son TP/SL n'est plus traité.
 */

/** Statut du runner paper d'une stratégie (depuis wsData.strategies). */
export function getPaperRunnerStatus(wsData, strategyName) {
  if (!strategyName) return null
  return wsData?.strategies?.[strategyName] || null
}

/** Vrai si une grille paper appartient à un runner gelé (kill switch/inactif). */
export function isPaperGridFrozen(wsData, grid) {
  if (!grid || grid.source === 'live') return false
  const status = getPaperRunnerStatus(wsData, grid.strategy)
  if (!status) return false
  return status.kill_switch === true || status.is_active === false
}

/** Sépare les grilles live, paper actives et paper gelées. */
export function splitGrids(wsData) {
  const grids = Object.values(wsData?.grid_state?.grid_positions || {})
  const liveGrids = grids.filter(g => g.source === 'live')
  const paperGrids = grids.filter(g => g.source !== 'live')
  const frozenPaperGrids = paperGrids.filter(g => isPaperGridFrozen(wsData, g))
  const activePaperGrids = paperGrids.filter(g => !isPaperGridFrozen(wsData, g))
  return { liveGrids, activePaperGrids, frozenPaperGrids }
}

/** Totalise niveaux, assets, marge et P&L d'un ensemble de grilles. */
export function sumGrids(grids) {
  return {
    levels: grids.reduce((sum, g) => sum + (g.levels_open ?? g.levels ?? 0), 0),
    assets: grids.length,
    margin: grids.reduce((sum, g) => sum + (g.margin_used || 0), 0),
    pnl: grids.reduce((sum, g) => sum + (g.unrealized_pnl || 0), 0),
  }
}

/**
 * Compteurs synthétiques pour le résumé du panneau Positions.
 * Retourne des nombres de niveaux/positions (pas d'assets).
 */
export function getPositionCounts(wsData) {
  const { liveGrids, activePaperGrids, frozenPaperGrids } = splitGrids(wsData)
  const monoLive = (wsData?.executor?.positions || []).filter(p => p.type !== 'grid')
  const monoPaper = (wsData?.simulator_positions || []).filter(p => p.type !== 'grid')

  return {
    live: sumGrids(liveGrids).levels + monoLive.length,
    paper: sumGrids(activePaperGrids).levels + monoPaper.length,
    frozen: sumGrids(frozenPaperGrids).levels,
  }
}
