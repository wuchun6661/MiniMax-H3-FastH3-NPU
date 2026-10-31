#!/usr/bin/env bash
# Download the weight sources required by FastH3 V1.
#
# Usage:
#   export DEST=/models
#   bash download_weights.sh
#
# Optional:
#   WITH_LIGHT_VAE=0   skip the Light VAE download (default: 1, recommended)
#   HF_CLI=hf          Hugging Face CLI command
#
# Notes:
#   - FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA is a gated repo:
#     run `hf auth login` first and make sure the account has access.
#   - Requires the Hugging Face CLI (`pip install -U huggingface_hub`).
set -euo pipefail

DEST="${DEST:-/models}"
HF_CLI="${HF_CLI:-hf}"
WITH_LIGHT_VAE="${WITH_LIGHT_VAE:-1}"

if ! command -v "${HF_CLI}" >/dev/null 2>&1; then
  echo "ERROR: '${HF_CLI}' not found. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

mkdir -p "${DEST}"

echo "[1/4] MiniMaxAI/MiniMax-H3 (FL2VA/*)"
"${HF_CLI}" download MiniMaxAI/MiniMax-H3 \
  --include "FL2VA/*" \
  --local-dir "${DEST}/MiniMax-H3"

echo "[2/4] FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA"
"${HF_CLI}" download FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA \
  --local-dir "${DEST}/fasth3-lora"

echo "[3/4] FastVideo/FastVideo-FastH3-8-Step-V2"
"${HF_CLI}" download FastVideo/FastVideo-FastH3-8-Step-V2 \
  --local-dir "${DEST}/FastVideo-FastH3-8-Step-V2"

if [ "${WITH_LIGHT_VAE}" = "1" ]; then
  echo "[4/4] stdstu123/LynnReal-Onmi-light-vae"
  "${HF_CLI}" download stdstu123/LynnReal-Onmi-light-vae \
    --local-dir "${DEST}/light-vae"
  CFG="$(find "${DEST}/light-vae" -name config.json -print -quit)"
  if [ -z "${CFG}" ]; then
    echo "WARNING: config.json not found under ${DEST}/light-vae;" >&2
    echo "         set MINIMAX_H3_LIGHT_VAE to the directory containing config.json manually." >&2
  else
    echo "Light VAE weight dir (pass to MINIMAX_H3_LIGHT_VAE):"
    echo "  $(dirname "${CFG}")"
  fi
else
  echo "[4/4] Light VAE skipped (WITH_LIGHT_VAE=0)"
fi

echo
echo "Done. Expected layout:"
echo "  ${DEST}/MiniMax-H3/FL2VA"
echo "  ${DEST}/fasth3-lora/{vsa-datafree,dense-datafree}/adapter_model.safetensors"
echo "  ${DEST}/FastVideo-FastH3-8-Step-V2/transformer"
if [ "${WITH_LIGHT_VAE}" = "1" ]; then
  echo "  ${DEST}/light-vae/.../config.json   # MINIMAX_H3_LIGHT_VAE 指向其所在目录"
fi
