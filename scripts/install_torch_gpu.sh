#!/usr/bin/env bash
set -euo pipefail

# CUDA hedefi: cu121 (varsayılan) | cu118 | cpu
CUDA_TARGET="${1:-auto}"

detect_cuda () {
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "cu121"
  else
    echo "cpu"
  fi
}

if [[ "$CUDA_TARGET" == "auto" ]]; then
  CUDA_TARGET="$(detect_cuda)"
fi

case "$CUDA_TARGET" in
  cu121)
    INDEX_URL="https://download.pytorch.org/whl/cu121"
    ;;
  cu118)
    INDEX_URL="https://download.pytorch.org/whl/cu118"
    ;;
  cpu)
    INDEX_URL="https://download.pytorch.org/whl/cpu"
    ;;
  *)
    echo "Hatalı hedef: $CUDA_TARGET (desteklenen: cu121 | cu118 | cpu | auto)"
    exit 1
    ;;
esac

echo ">>> Installing torch/torchvision for: $CUDA_TARGET"
python -m pip install --upgrade pip
python -m pip install --index-url "$INDEX_URL" "torch==2.3.1" "torchvision==0.18.1"
python - <<'PY'
import torch, torchvision, platform
print("torch", torch.__version__, "| tv", torchvision.__version__, "| py", platform.python_version(), "| cuda?", torch.cuda.is_available())
PY


