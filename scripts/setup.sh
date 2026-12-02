#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Select a CUDA runtime supported by the server's installed NVIDIA driver.
flavor="${1:-cu126}"
case "$flavor" in
  cu126|cu128|cu118|cpu) ;;
  *) echo "Usage: bash scripts/setup.sh [cu126|cu128|cu118|cpu]" >&2; exit 2 ;;
esac
python_bin="${PYTHON:-python3}"
venv_dir="${VENV_DIR:-.venv}"
"$python_bin" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Use Python 3.10-3.12"'
if "$python_bin" -c 'import ensurepip' 2>/dev/null; then
  "$python_bin" -m venv "$venv_dir"
else
  # Debian/Ubuntu may ship the system pip separately from ensurepip.
  "$python_bin" -m venv --without-pip "$venv_dir"
  "$python_bin" -m pip --python "$venv_dir/bin/python" install pip
fi
py="$venv_dir/bin/python"
"$py" -m pip install "torch==2.7.1+$flavor" --index-url "https://download.pytorch.org/whl/$flavor"
"$py" -m pip install -r requirements.txt
"$py" -m pip check
"$py" -c 'import sys, torch; print("PyTorch", torch.__version__, "CUDA runtime", torch.version.cuda, "GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); sys.exit(0 if sys.argv[1] == "cpu" or torch.cuda.is_available() else "CUDA unavailable: check nvidia-smi and the chosen wheel.")' "$flavor"
