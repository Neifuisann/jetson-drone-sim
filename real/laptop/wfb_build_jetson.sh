#!/bin/bash
# Build wfb-ng's C tools on the Jetson (no internet, no sudo needed) and copy the link key.
# Run on the laptop, Jetson on the USB cable:   real/laptop/wfb_build_jetson.sh
# Then on the Jetson: sudo bash ~/drone_ws/scripts/install_wfb.sh   (docs/wfb-field.md)
#
# - Source: the laptop's ~/src/wfb-ng checkout (same version as the laptop's /usr/local/bin/wfb_*;
#   the two ends must speak the same protocol). Only src/ + Makefile are copied.
# - Headers: the Jetson has the runtime libs (libpcap, libsodium, libevent) but not the -dev
#   packages, and no internet. The three bionic arm64 -dev .debs are fetched here from
#   ports.ubuntu.com, checked against the SHA256 in the Jetson's own apt index, and unpacked into
#   ~/wfb/deps/root (dpkg -x, nothing installed system-wide).
# - gcc 7.5 (18.04) rejects two designated initializers in rx.cpp: real/jetson/wfb_gcc7.patch.
# - Keys: ~/.config/wfb/{gs,drone}.key on the laptop (wfb_keygen, made once on 2026-11-21);
#   drone.key goes to the Jetson's ~/wfb/. They encrypt and authenticate the link: keep them out of git.
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC=${WFB_SRC:-$HOME/src/wfb-ng}
KEYS=$HOME/.config/wfb
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
VER=$(cd "$SRC" && ./wfb_tx 2>&1 | sed -n 's/.*version \([0-9.]*\)-.*/\1/p' | head -1)
COMMIT=$(git -C "$SRC" rev-parse --short=8 HEAD)

ssh jetson 'mkdir -p ~/wfb/deps ~/wfb/src && chmod 700 ~/wfb'
for p in libpcap0.8-dev libsodium-dev libevent-dev; do
  info=$(ssh jetson "apt-cache show $p | grep -m2 -E '^(Filename|SHA256):'")
  file=$(echo "$info" | awk '/^Filename/{print $2}'); sum=$(echo "$info" | awk '/^SHA256/{print $2}')
  [ -n "$file" ] || { echo "no $p in the Jetson's apt index"; exit 1; }
  curl -sSf -o "$TMP/$(basename "$file")" "http://ports.ubuntu.com/ubuntu-ports/$file"
  echo "$sum  $TMP/$(basename "$file")" | sha256sum -c --quiet
done
scp -q "$TMP"/*.deb jetson:wfb/deps/
git -C "$SRC" archive HEAD src Makefile version.py | ssh jetson 'rm -rf ~/wfb/src && mkdir -p ~/wfb/src && tar -x -C ~/wfb/src'
scp -q "$REPO/real/jetson/wfb_gcc7.patch" jetson:wfb/src/
ssh jetson "set -e; cd ~/wfb/deps && for f in *.deb; do dpkg -x \$f root; done
  cd ~/wfb/src && patch -p1 -s < wfb_gcc7.patch
  R=\$HOME/wfb/deps/root; F=\"VERSION=$VER COMMIT=$COMMIT CFLAGS=-I\$R/usr/include LDFLAGS=-L\$R/usr/lib/aarch64-linux-gnu\"
  make -s wfb_tx wfb_rx wfb_keygen wfb_tx_cmd \$F 2>&1 | grep -E 'error' || true
  make -s src/wfb_tun.o \$F && gcc -o wfb_tun src/wfb_tun.o -L\$R/usr/lib/aarch64-linux-gnu -levent
  ls -l wfb_tx wfb_rx wfb_tun wfb_keygen wfb_tx_cmd; ./wfb_tx 2>&1 | grep version"
if [ ! -f "$KEYS/gs.key" ]; then mkdir -p "$KEYS"; (cd "$KEYS" && wfb_keygen && chmod 600 ./*.key); fi
scp -q "$KEYS/drone.key" jetson:wfb/drone.key && ssh jetson 'chmod 600 ~/wfb/drone.key'
echo "done. On the Jetson: sudo bash ~/drone_ws/scripts/install_wfb.sh"
