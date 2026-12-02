#!/usr/bin/env bash
# CPU-only (no CUDA) runner: builds a pip venv the first time, sets lib paths, runs app.py. usage: ./run_local.sh --source 0
set -euo pipefail

VENV="$HOME/.cache/mes-venv"
LIBS=(stdenv.cc.cc.lib zlib glib.out xorg.libxcb xorg.libX11 xorg.libXext xorg.libXrender xorg.libSM xorg.libICE libGL fontconfig.lib freetype)

LP=""
for p in "${LIBS[@]}"; do LP="$LP:$(nix eval --raw "nixpkgs#$p" 2>/dev/null)/lib"; done
export LD_LIBRARY_PATH="$LP${LD_LIBRARY_PATH:-}"

if [ ! -d "$VENV" ]; then
    nix-shell -p python311 --run "python -m venv '$VENV'"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
    "$VENV/bin/pip" install -q ultralytics opencv-python
fi

exec "$VENV/bin/python" app.py "$@"
