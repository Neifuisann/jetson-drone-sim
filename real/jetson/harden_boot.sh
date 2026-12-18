#!/bin/bash
# Make the Jetson Nano safe to power without its UPS: VIO starts at boot by itself and fewer writes hit
# the SD card. Every change is reversible and recorded. Run on the Jetson (sync.sh puts it in scripts/):
#   bash ~/drone_ws/scripts/harden_boot.sh --dry-run     say what would change (no sudo needed)
#   sudo bash ~/drone_ws/scripts/harden_boot.sh          apply
#   sudo bash ~/drone_ws/scripts/harden_boot.sh --undo   put back everything a previous run changed
# docs/jetson.md "Boot and power loss" has the measurements behind this (2026-12-08).
#
# What it does, and why each default:
#   1. default target multi-user (no desktop). Already so on 2026-12-08 (gdm3 inactive); kept as a check.
#   2. disables boot services a drone does not use. Of the list below only rsyslog was still on on
#      2026-12-08: it wrote /var/log/syslog (27 MB, 226k lines) and kern.log to the SD card all the time;
#      journald keeps the same messages in RAM (step 3). apt timers, whoopsie, ModemManager, packagekit
#      and gpsd were already masked by hand earlier. Kept on purpose: networking, NetworkManager, ssh,
#      avahi (neifui-desktop.local), docker/containerd, wpa_supplicant, wifi-watchdog, wfb-link,
#      belly-cam, bench-ctl, haveged, cron (the depth supervisor's @reboot), every nv* service.
#   3. journald Storage=volatile (logs in RAM, 50 MB cap), as a drop-in file, not an edit of
#      journald.conf. There was no /var/log/journal, so journald was already in RAM: this pins it.
#   4. noatime on / in /etc/fstab (no write per file read). Already there on 2026-12-08; kept as a check.
#      Written atomically via temp file + validation + mv so a power cut cannot truncate /etc/fstab.
#   5. installs and enables vio-autostart.service (vio_autostart.py): VIO at boot through bench_ctl.py,
#      restart on failure. Enabled, not started: it starts at the next boot (or
#      sudo systemctl start vio-autostart). Off without sudo: touch ~/drone_ws/NO_AUTOSTART.
# Not done, on purpose:
#   - fsck.repair=yes on the extlinux APPEND line does nothing here: L4T R32.7.1's /boot/initrd mounts the
#     root read-write itself and has no e2fsck, so systemd-fsck-root is skipped ("ConditionPathIsReadWrite=!/
#     was not met" in its status). A real boot-time fsck needs e2fsck in a rebuilt initrd. ext4's journal
#     (data=ordered) still keeps the file system consistent after a power cut.
#   - read-only root (overlayroot): see docs/jetson.md; it needs another initrd and a second partition.
# Backups and the record of changes: /var/backups/harden_boot/ (changes.log is what --undo reverses).
set -euo pipefail
MODE=apply
if [ $# -gt 1 ]; then
	echo "usage: $0 [--dry-run|--undo]" >&2
	exit 1
fi
case "${1:-}" in
--dry-run) MODE=dry ;;
--undo) MODE=undo ;;
"") ;;
*) echo "usage: $0 [--dry-run|--undo]" >&2; exit 1 ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd)
STATE=/var/backups/harden_boot
LOG=$STATE/changes.log
UNIT_SRC=$HERE/vio-autostart.service
UNIT_DST=/etc/systemd/system/vio-autostart.service
JDROP=/etc/systemd/journald.conf.d/60-harden-volatile.conf
SERVICES=(
	rsyslog nvweston whoopsie cups cups-browsed ModemManager unattended-upgrades
	apt-daily.timer apt-daily-upgrade.timer motd-news.timer snapd kerneloops bluetooth speech-dispatcher
)
STAMP=$(date +%Y%m%d_%H%M%S)
U=${SUDO_USER:-neifui}
UHOME=$(getent passwd "$U" 2>/dev/null | cut -d: -f6 || true)
[ -n "$UHOME" ] || UHOME=/home/neifui

if [ "$MODE" != dry ] && [ "$(id -u)" != 0 ]; then echo "needs root: sudo bash $0 $*"; exit 1; fi

say() { printf '  %-8s %s\n' "$1" "$2"; }
record() { echo "$*" >> "$LOG"; }

atomic_copy() {
	local src=$1 dst=$2 tmp
	tmp="${dst}.harden.$$"
	cp -a "$src" "$tmp"
	sync "$tmp" 2>/dev/null || sync
	mv "$tmp" "$dst"
}

if [ "$MODE" = undo ]; then
	[ -f "$LOG" ] || { echo "nothing to undo: no $LOG"; exit 0; }
	echo "== undo (from $LOG, newest first)"
	tac "$LOG" | while read -r kind a b; do
		case "$kind" in
		target) systemctl set-default "$a" >/dev/null && say target "default back to $a" ;;
		disabled)
			if systemctl enable "$a" >/dev/null 2>&1; then
				say enable "$a (starts at next boot)"
			else
				say "!!" "could not re-enable $a"
			fi
			;;
		newfile) rm -f "$a" && say removed "$a" ;;
		backup)
			if [ -f "$b" ]; then
				atomic_copy "$b" "$a"
				say restored "$a from $b"
			else
				say "!!" "backup missing: $b (cannot restore $a)"
			fi
			;;
		unit)
			systemctl disable vio-autostart.service >/dev/null 2>&1 || true
			systemctl stop vio-autostart.service 2>/dev/null || true
			rm -f "$UNIT_DST"
			say removed "vio-autostart.service (disabled, stopped; a running VIO keeps running)"
			;;
		esac
	done
	systemctl daemon-reload
	systemctl restart systemd-journald
	mv "$LOG" "$LOG.undone_$STAMP"
	echo "Done. Reboot to see the old boot."
	exit 0
fi

if [ "$MODE" = dry ]; then
	echo "== dry run: nothing changes"
else
	echo "== applying"
	mkdir -p "$STATE"
fi
CHANGES=0

# 1. default target
t=$(systemctl get-default)
if [ "$t" = multi-user.target ]; then say ok "default target already multi-user.target (no desktop)"
else
	CHANGES=$((CHANGES + 1)); say change "default target $t -> multi-user.target (no desktop at boot)"
	if [ "$MODE" = apply ]; then systemctl set-default multi-user.target >/dev/null; record target "$t"; fi
fi

# 2. services
for u in "${SERVICES[@]}"; do
	st=$(systemctl is-enabled "$u" 2>/dev/null || true)
	case "$st" in
	enabled)
		CHANGES=$((CHANGES + 1)); say change "disable $u (was enabled, $(systemctl is-active "$u" 2>/dev/null || true))"
		if [ "$MODE" = apply ]; then systemctl disable --now "$u" >/dev/null 2>&1; record disabled "$u"; fi ;;
	"") ;;  # not installed
	*) say ok "$u already $st" ;;
	esac
done

# 3. journald in RAM
if [ -f "$JDROP" ]; then say ok "journald drop-in $JDROP present"
else
	CHANGES=$((CHANGES + 1)); say change "journald Storage=volatile RuntimeMaxUse=50M ($JDROP, new file)"
	if [ "$MODE" = apply ]; then
		mkdir -p "$(dirname "$JDROP")"
		jtmp="${JDROP}.harden.$$"
		printf '# harden_boot.sh %s: logs in RAM only (no SD writes); lost at power-off\n[Journal]\nStorage=volatile\nRuntimeMaxUse=50M\n' "$STAMP" > "$jtmp"
		chmod 644 "$jtmp"
		sync "$jtmp" 2>/dev/null || sync
		mv "$jtmp" "$JDROP"
		record newfile "$JDROP"
		systemctl restart systemd-journald
	fi
fi

# 4. noatime on / (atomic write: never redirect directly over /etc/fstab)
rootopts=$(awk '$1 !~ /^#/ && $2 == "/" { print $4 }' /etc/fstab)
if [ -z "$rootopts" ]; then say "!!" "no / line in /etc/fstab: noatime not checked"
elif echo ",$rootopts," | grep -q ",noatime,"; then say ok "/ already noatime in /etc/fstab ($rootopts)"
else
	CHANGES=$((CHANGES + 1)); say change "/etc/fstab: / options $rootopts -> $rootopts,noatime (backup kept)"
	if [ "$MODE" = apply ]; then
		cp -a /etc/fstab "$STATE/fstab.$STAMP"; record backup /etc/fstab "$STATE/fstab.$STAMP"
		ftmp="/etc/fstab.harden.$$"
		awk -v OFS='\t' '$1 !~ /^#/ && $2 == "/" { $4 = $4 ",noatime" } { print }' "$STATE/fstab.$STAMP" > "$ftmp"
		if [ ! -s "$ftmp" ] || ! awk '$1 !~ /^#/ && $2 == "/" { ok = 1 } END { exit !ok }' "$ftmp"; then
			rm -f "$ftmp"
			echo "harden_boot.sh: refused to install malformed /etc/fstab" >&2
			exit 1
		fi
		chmod --reference=/etc/fstab "$ftmp"
		sync "$ftmp" 2>/dev/null || sync
		mv "$ftmp" /etc/fstab
	fi
fi

# 5. VIO at boot
[ -f "$UNIT_SRC" ] || { echo "missing $UNIT_SRC (run real/jetson/sync.sh)"; exit 1; }
if [ -f "$UNIT_DST" ] && cmp -s "$UNIT_SRC" "$UNIT_DST" && [ "$(systemctl is-enabled vio-autostart 2>/dev/null || true)" = enabled ]; then
	say ok "vio-autostart.service installed and enabled"
else
	CHANGES=$((CHANGES + 1)); say change "install + enable vio-autostart.service (VIO at next boot; not started now)"
	if [ "$MODE" = apply ]; then
		if [ -f "$UNIT_DST" ]; then
			cp -a "$UNIT_DST" "$STATE/vio-autostart.service.$STAMP"; record backup "$UNIT_DST" "$STATE/vio-autostart.service.$STAMP"
		else
			record unit
		fi
		atomic_copy "$UNIT_SRC" "$UNIT_DST"
		systemctl daemon-reload
		systemctl enable vio-autostart.service >/dev/null 2>&1
	fi
fi
# bench_ctl.py must be the 2026-12-08 one (writes /run/lock/vio_user_stop on Stop VIO) or a GUI stop would
# look like a crash to the autostart. Its restart keeps a running VIO (KillMode=process).
if [ "$MODE" = apply ] && systemctl is-active -q bench-ctl; then
	if systemctl restart bench-ctl; then
		say restart "bench-ctl (picks up the Stop VIO flag; VIO keeps running)"
	else
		say "!!" "could not restart bench-ctl"
	fi
fi
if [ -f "$UHOME/drone_ws/NO_AUTOSTART" ]; then say note "$UHOME/drone_ws/NO_AUTOSTART exists: autostart will stay idle until it is removed"; fi

say skip "fsck.repair=yes: no effect on this L4T (initrd mounts / rw, has no e2fsck); see the header"
echo "== $CHANGES change(s) $([ "$MODE" = dry ] && echo "would be made" || echo "made; record in $LOG")"
if [ "$MODE" = apply ] && [ "$CHANGES" -gt 0 ]; then
	echo "Undo: sudo bash $0 --undo"
fi
