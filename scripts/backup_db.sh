#!/bin/bash
# Backup de la base de données SQLite — Scalp Radar
# Usage : bash scripts/backup_db.sh
# Compatible Linux (prod + cron) et Windows Git Bash / WSL

set -euo pipefail

# Chemins résolus depuis l'emplacement du script (fonctionne depuis n'importe quel cwd,
# notamment depuis cron qui démarre dans $HOME).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

DB_PATH="${DB_PATH:-$PROJECT_DIR/data/scalp_radar.db}"
BACKUP_DIR="${BACKUP_DIR:-$PROJECT_DIR/data/backups}"
RETENTION_DAYS=7
DATE=$(date +%Y%m%d)
BACKUP_FILE="${BACKUP_DIR}/scalp_radar_${DATE}.db"
BACKUP_GZ="${BACKUP_FILE}.gz"

_log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') $1"
}

# Créer le dossier backups si absent
mkdir -p "$BACKUP_DIR"

# Vérifier que la DB source existe
if [ ! -f "$DB_PATH" ]; then
    _log "ERROR: DB introuvable : $DB_PATH"
    exit 1
fi

# Snapshot cohérent via l'API backup de SQLite (gère le mode WAL et les écritures
# concurrentes du bot — un simple cp peut produire une copie incohérente).
PYTHON_BIN="${PYTHON_BIN:-python3}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || PYTHON_BIN="python"
"$PYTHON_BIN" - "$DB_PATH" "$BACKUP_FILE" <<'PY'
import sqlite3
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
dst = sqlite3.connect(dst_path)
try:
    with dst:
        src.backup(dst)
    check = dst.execute("PRAGMA quick_check").fetchone()[0]
finally:
    dst.close()
    src.close()

if check != "ok":
    sys.stderr.write(f"quick_check en échec : {check}\n")
    sys.exit(1)
PY

# Compression (~5x sur cette base) pour limiter l'empreinte disque
gzip -6 -n -f "$BACKUP_FILE"

SIZE=$(du -h "$BACKUP_GZ" | cut -f1)
_log "INFO: Backup OK → $BACKUP_GZ ($SIZE)"

# Supprimer les backups de plus de RETENTION_DAYS jours (.db.gz et anciens .db)
DELETED=0
while IFS= read -r -d '' f; do
    rm -f "$f"
    _log "INFO: Ancien backup supprimé : $f"
    DELETED=$((DELETED + 1))
done < <(find "$BACKUP_DIR" -maxdepth 1 \( -name "scalp_radar_*.db.gz" -o -name "scalp_radar_*.db" \) -mtime +$RETENTION_DAYS -print0 2>/dev/null)

_log "INFO: Cleanup : $DELETED ancien(s) backup(s) supprimé(s)"
_log "INFO: Backups conservés :"
ls -lh "$BACKUP_DIR"/scalp_radar_*.db* 2>/dev/null || _log "  (aucun)"
