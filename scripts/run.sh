#!/usr/bin/env bash
# Run installed tools with bounded JIT build parallelism and a project-local cache.
set -euo pipefail
geosungs_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$geosungs_root/.venv/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$geosungs_root/.cache/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$geosungs_root/.cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$geosungs_root/.cache/torchinductor}"
export GEOSUNGS_BUILD_PROFILE="${GEOSUNGS_BUILD_PROFILE:-full}"
case "$GEOSUNGS_BUILD_PROFILE" in
    full) ;;
    rgb)
        export NUM_CHANNELS="3,4"
        export TORCH_EXTENSIONS_DIR="$geosungs_root/.cache/torch_extensions_rgb"
        ;;
    *) echo "Unknown GEOSUNGS_BUILD_PROFILE: $GEOSUNGS_BUILD_PROFILE" >&2; exit 2 ;;
esac
export MAX_JOBS="${MAX_JOBS:-4}"
if command -v g++-14 >/dev/null; then
    export CC="${CC:-gcc-14}"
    export CXX="${CXX:-g++-14}"
fi
"$geosungs_root/.venv/bin/python" "$geosungs_root/scripts/patch_gsplat.py"
exec "$@"
