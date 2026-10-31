#!/bin/bash
# install_custom_bsa_e2e.sh
# ---------------------------------------------------------------------------
# Make the e2e path (torch.ops.mindiesd.block_sparse_attention) execute a
# CUSTOM-compiled BlockSparseAttention vendor package instead of the built-in.
#
# Root cause it works around:
#   mindiesd/env.py prepends its bundled vendors to ASCEND_CUSTOM_OPP_PATH, so
#   the mindiesd plugin binds `aclnnBlockSparseAttentionV2` to the FIRST vendor
#   (aie_ascendc), whose lib NEEDs the system libopapi -> built-in host tiling
#   + (env-selected) custom kernel => host/kernel mismatch => AICore crash.
#   Putting the custom package into mindiesd's FIRST vendor
#   (`ops/vendors/customize_transformer`) makes the plugin resolve the whole
#   stack (wrapper + tiling + kernel) from the custom package => correct.
#
# usage:  bash install_custom_bsa_e2e.sh <vendor_dir> [mindiesd_vendor_dir]
#   <vendor_dir>          e.g. <pkg>/packages/vendors/o8base_transformer
#   [mindiesd_vendor_dir] default: <site-packages>/mindiesd/ops/vendors/customize_transformer
#
# After install: do NOT point ASCEND_CUSTOM_OPP_PATH at the vendor dir; just
# source the CANN env and run. Undo with uninstall_custom_bsa_e2e.sh.
set -e
V="$1"
if [ -z "$V" ] || [ ! -d "$V" ]; then echo "usage: $0 <vendor_dir> [mindiesd_vendor_dir]"; exit 1; fi
if [ ! -f "$V/op_api/lib/libcust_opapi.so" ]; then
  echo "[ERROR] $V does not look like an extracted vendor dir (no op_api/lib/libcust_opapi.so)"; exit 1
fi

if [ -n "$2" ]; then
  CT="$2"
else
  CT="$(python3 -c 'import os, mindiesd; print(os.path.join(os.path.dirname(mindiesd.__file__), "ops", "vendors", "customize_transformer"))' 2>/dev/null | tail -n1)"
fi
[ -d "$CT" ] || { echo "[ERROR] mindiesd vendor dir not found: $CT"; exit 1; }

BK="${CT}.bak_bsa_e2e"
if [ ! -d "$BK" ]; then
  cp -a "$CT" "$BK"
  echo "[ok] backup created: $BK"
else
  echo "[info] backup already exists: $BK"
fi

cp -a "$V/op_api"    "$CT/"
cp -a "$V/op_proto"  "$CT/"
mkdir -p "$CT/op_impl"
cp -a "$V/op_impl/ai_core" "$CT/op_impl/"

echo "[ok] custom BSA installed into: $CT"
echo "[ok] artifacts: op_api/, op_proto/, op_impl/ai_core/"
echo "[next] run WITHOUT ASCEND_CUSTOM_OPP_PATH pointing at the vendor dir:"
echo "       unset ASCEND_CUSTOM_OPP_PATH"
echo "       source /usr/local/Ascend/ascend-toolkit/set_env.sh"
