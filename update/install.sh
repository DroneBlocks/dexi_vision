#!/bin/bash
# Bar counter update for a drone already flashed with DEXI-OS v0.24 or v0.24.1.
# Runs on the drone, no internet needed:
#   bash install.sh             install the new bar counter
#   bash install.sh --rollback  put the previous bar counter back
# Then power the drone off and on.
set -euo pipefail

NEW=@VERSION@
HERE="$(cd "$(dirname "$0")" && pwd)"
D=/home/dexi/dexi_ws/install/dexi_vision
BACKUP=/home/dexi/.dexi-backup/dexi_vision
LOG=/home/dexi/.dexi-backup/updates.log
FILES=(lib/dexi_vision/bar_counter.py lib/dexi_vision/bar_counter_node.py
       share/dexi_vision/config/bar_counter_params.yaml)
# sha256 of the three files, in FILES order, for every bar counter that shipped
declare -A KNOWN=(
@KNOWN@
)

say() { printf '%s\n' "$*"; }
fail() { say "STOPPED: $*"; say "Nothing was changed."; exit 1; }

which_version() {   # which known bar counter is in directory $1, or "modified"
    local sums="" f
    for f in "${FILES[@]}"; do
        [ -f "$1/$f" ] || { echo missing; return; }
        sums+="$(sha256sum "$1/$f" | cut -d' ' -f1) "
    done
    for v in "${!KNOWN[@]}"; do
        [ "${sums% }" = "${KNOWN[$v]}" ] && { echo "$v"; return; }
    done
    echo modified
}

copy_set() {   # copy FILES from $1 to $2 (as $AS when $2 is the workspace), node executable, owned by dexi
    local f as=""
    [ "$2" = "$D" ] && as="$AS"
    for f in "${FILES[@]}"; do
        $as cp "$1/$f" "$2/$f.new" && $as mv -f "$2/$f.new" "$2/$f"
    done
    $as chmod 755 "$2/lib/dexi_vision/bar_counter_node.py"
    $as chmod 644 "$2/lib/dexi_vision/bar_counter.py" "$2/share/dexi_vision/config/bar_counter_params.yaml"
    if [ -n "$as" ] || [ "$(id -u)" = 0 ]; then for f in "${FILES[@]}"; do $as chown dexi:dexi "$2/$f"; done; fi
}

done_msg() {
    # The next step is pulling the power: flush the new files, backup and log to the SD card
    # first, or the ones written last (backup, log) come back empty after the power cycle.
    sync
    say ""
    say "Done: bar counter $1."
    say "Now power the drone off and on (battery or power supply)."
    say "Restarting only the software is not enough: the flight controller link needs a full power cycle."
}

[ -d "$D" ] || fail "no DEXI workspace at $D. Run this on the drone."
# The workspace is the dexi user's (first boot chowns /home/dexi). If something made
# it root's, use sudo, which needs no password on DEXI, and give the files back to dexi.
AS=""
if [ ! -w "$D/lib/dexi_vision" ] || [ ! -w "$D/share/dexi_vision/config" ]; then
    sudo -n true 2>/dev/null || fail "cannot write to $D and sudo needs a password. Run: sudo bash $0 $*"
    AS="sudo -n"
fi
mkdir -p "$(dirname "$LOG")"
# Run with sudo anyway? Keep the backup and log the dexi user's, so a later run without sudo works.
[ "$(id -u)" = 0 ] && trap 'chown -R dexi:dexi /home/dexi/.dexi-backup 2>/dev/null || true' EXIT
OS=$(cat /etc/dexi-version 2>/dev/null || echo unknown)
CUR=$(which_version "$D")
say "DEXI-OS $OS, bar counter now: $CUR"

if [ "${1:-}" = "--rollback" ]; then
    [ -d "$BACKUP" ] || fail "no backup found at $BACKUP."
    OLD=$(which_version "$BACKUP")
    case "$OLD" in modified|missing) fail "the backup at $BACKUP is incomplete or damaged." ;; esac
    copy_set "$BACKUP" "$D"
    [ "$(which_version "$D")" = "$OLD" ] || fail "rollback check failed; contact DroneBlocks support."
    echo "$(date -Is) rollback $CUR -> $OLD (DEXI-OS $OS)" >> "$LOG"
    done_msg "back to $OLD"
    exit 0
fi

[ "$CUR" = "$NEW" ] && { say "Already up to date. Nothing to do."; exit 0; }
case "$CUR" in
    modified|missing) fail "the bar counter files on this drone were changed by hand or are missing, so this update will not overwrite them." ;;
esac

# Check the files in this package before touching the drone.
( cd "$HERE/files" && sha256sum --quiet -c ../SHA256SUMS ) || fail "this package is damaged. Download it again."
[ "$(which_version "$HERE/files")" = "$NEW" ] || fail "this package is damaged. Download it again."

rm -rf "$BACKUP" && mkdir -p "$BACKUP/lib/dexi_vision" "$BACKUP/share/dexi_vision/config"
copy_set "$D" "$BACKUP"
copy_set "$HERE/files" "$D"
if [ "$(which_version "$D")" != "$NEW" ]; then
    copy_set "$BACKUP" "$D"
    fail "install check failed, previous bar counter restored."
fi
echo "$(date -Is) install $CUR -> $NEW (DEXI-OS $OS)" >> "$LOG"
say "Previous bar counter saved; undo with: bash install.sh --rollback"
done_msg "updated $CUR -> $NEW"
