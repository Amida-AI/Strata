#!/usr/bin/env bash
# Strata CUDA Inkling-2-Small TQ (mixed k=1/k=2) with Dynamic VRAM ExpertCache + STRP v1 + CLOCK
# Designed for RTX PRO 5000 48 GB (EXPERT_CACHE_GIB=40) and GB10 (EXPERT_CACHE_GIB=0 full GPU).
set -euo pipefail
BIN="$HOME/gb10lab/strata-ink2-cuda/build/strata-ink2/strata-ink2"
MODEL="${MODEL:-$HOME/models/tq1-58gb}"
PROFILE="${PROFILE:-$HOME/models/tq1-58gb/expert-profile.bin}"
CACHE_GIB="${EXPERT_CACHE_GIB:-auto}"
CLOCK_SLOTS="${CLOCK_SLOTS:-0}"
CTX="${CTX:-4096}"
GEN="${GEN:-128}"
ARGS=(--model "$MODEL" --expert-cache-gib "$CACHE_GIB" --clock-slots "$CLOCK_SLOTS" --ctx "$CTX" --gen "$GEN")
if [ -f "$PROFILE" ]; then ARGS+=(--expert-profile "$PROFILE"); fi
exec "$BIN" "${ARGS[@]}" "$@"
