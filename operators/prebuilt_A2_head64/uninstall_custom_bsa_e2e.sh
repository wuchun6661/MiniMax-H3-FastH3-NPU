#!/bin/bash
# uninstall_custom_bsa_e2e.sh — restore mindiesd's customize_transformer vendor.
# usage: bash uninstall_custom_bsa_e2e.sh [mindiesd_vendor_dir]
set -e
if [ -n "$1" ]; then
  CT="$1"
else
  CT="$(python3 -c 'import os, mindiesd; print(os.path.join(os.path.dirname(mindiesd.__file__), "ops", "vendors", "customize_transformer"))' 2>/dev/null | tail -n1)"
fi
if [ -z "$CT" ] || [ ! -d "$CT" ]; then echo "[ERROR] mindiesd vendor dir not found: '$CT'"; exit 1; fi
BK="${CT}.bak_bsa_e2e"
if [ ! -d "$BK" ]; then echo "[ERROR] no backup found: $BK"; exit 1; fi
rm -rf "$CT"
mv "$BK" "$CT"
echo "[ok] restored: $CT"
