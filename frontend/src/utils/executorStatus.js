/**
 * Helpers de statut des executors live.
 *
 * Le backend expose un executor par stratégie live dans `executor.per_strategy`.
 * L'AdaptiveSelector (`executor.selector.allowed_strategies`) ne doit pas être
 * utilisé pour déterminer si une stratégie est live : il peut exclure une
 * stratégie dont l'executor continue de tourner (entrées autonomes).
 */

/** Retourne les noms des stratégies réellement exécutées par un executor live. */
export function getLiveStrategyNames(executor) {
  if (!executor?.enabled) return []

  const perStrategy = executor.per_strategy
  if (perStrategy && typeof perStrategy === 'object') {
    const names = Object.keys(perStrategy)
    if (names.length > 0) return names
  }

  // Compatibilité avec l'ancien Executor mono-stratégie.
  return executor.strategy_name ? [executor.strategy_name] : []
}

/** Vrai si un executor live existe pour cette stratégie. */
export function isStrategyLive(executor, strategyName) {
  if (!strategyName) return false
  return getLiveStrategyNames(executor).includes(strategyName)
}

/** Vrai si l'AdaptiveSelector autorise cette stratégie en live. */
export function isStrategyAllowedBySelector(executor, strategyName) {
  if (!strategyName) return false
  return (executor?.selector?.allowed_strategies || []).includes(strategyName)
}

/**
 * Résumé des ordres d'entrée live en attente (limites non remplies).
 * Gère le format per-strategy (stratégie filtrée) et agrégé (overview).
 */
export function getPendingEntries(executor) {
  if (!executor) return { count: 0, margin: 0, entries: [] }

  if (Array.isArray(executor.pending_entries)) {
    return {
      count: executor.pending_entry_count ?? executor.pending_entries.length,
      margin: executor.pending_margin ?? 0,
      entries: executor.pending_entries,
    }
  }

  const perStrategy = executor.per_strategy
  if (perStrategy && typeof perStrategy === 'object') {
    const entries = []
    let margin = 0
    for (const status of Object.values(perStrategy)) {
      if (Array.isArray(status?.pending_entries)) entries.push(...status.pending_entries)
      margin += status?.pending_margin ?? 0
    }
    return { count: entries.length, margin, entries }
  }

  return { count: 0, margin: 0, entries: [] }
}
