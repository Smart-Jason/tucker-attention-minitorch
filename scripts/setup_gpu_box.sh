#!/usr/bin/env bash
# One-shot setup for a fresh Ubuntu 22.04 / 24.04 GPU machine (AWS g4dn / g5 / g6,
# a lab box, WSL2...). Run from the repo root:
#
#   bash scripts/setup_gpu_box.sh
#
# What it does:
#   1. apt: build tools, python venv, CUDA toolkit (only if nvcc isn't there yet;
#      picks 12.8 if the driver supports it, else 12.4)
#   2. python venv at ~/venvs/minitorch with requirements.txt + editable install
#   3. builds the three CUDA kernels for *this* GPU (-arch=native) into
#      minitorch/cuda_kernels/ and tells git to ignore that local change
#   4. runs the HW4 kernel tests + KV cache tests as a smoke check
#   5. writes ~/.minitorch_env (source it, or use the `mt` alias, to get going)
#
# Notes from setting up WSL2 + RTX 5070 Ti:
#   - RTX 50xx (sm_120) needs CUDA >= 12.8; older toolkits can't build for it.
#   - minitorch/cuda_kernel_ops.py uses the primary CUDA context; pycuda.autoinit
#     made torch ops fail with "invalid argument".
#   - The CUDA .so files are loaded with a relative path, so run everything from
#     the repo root.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
DRIVER_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)

echo "== apt packages"
$SUDO apt-get update -qq
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential python3-venv python3-dev git wget >/dev/null

if ! command -v nvcc >/dev/null 2>&1 && ! ls /usr/local/cuda*/bin/nvcc >/dev/null 2>&1; then
  echo "== installing CUDA toolkit"
  . /etc/os-release
  if grep -qi microsoft /proc/version; then REPO_OS="wsl-ubuntu"; else REPO_OS="ubuntu${VERSION_ID//./}"; fi
  wget -q "https://developer.download.nvidia.com/compute/cuda/repos/${REPO_OS}/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/cuda-keyring.deb
  $SUDO dpkg -i /tmp/cuda-keyring.deb >/dev/null
  $SUDO apt-get update -qq
  if [ "$DRIVER_MAJOR" -ge 570 ]; then CUDA_PKG=cuda-toolkit-12-8; else CUDA_PKG=cuda-toolkit-12-4; fi
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$CUDA_PKG" >/dev/null
fi
CUDA_HOME=$(ls -d /usr/local/cuda-12.* 2>/dev/null | sort -V | tail -1)
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
echo "using $(nvcc --version | grep release)"

echo "== env file"
cat > ~/.minitorch_env <<EOF
export CUDA_HOME=$CUDA_HOME
export PATH=\$CUDA_HOME/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:/usr/lib/wsl/lib:\${LD_LIBRARY_PATH:-}
source ~/venvs/minitorch/bin/activate
cd "$REPO"
export PYTHONPATH="$REPO:\${PYTHONPATH:-}"
EOF
grep -q "alias mt=" ~/.bashrc || echo "alias mt='source ~/.minitorch_env'" >> ~/.bashrc

echo "== python venv"
[ -d ~/venvs/minitorch ] || python3 -m venv ~/venvs/minitorch
# shellcheck disable=SC1090
source ~/.minitorch_env
pip install -q --upgrade pip
pip install -q -r requirements.txt
pip install -q setuptools
pip install -q -e .
python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())"

echo "== building CUDA kernels for this GPU"
for k in combine softmax_kernel layernorm_kernel latent_rope tucker_decode; do
  nvcc -arch=native -o "minitorch/cuda_kernels/$k.so" --shared "src/$k.cu" -Xcompiler -fPIC
done
git update-index --skip-worktree minitorch/cuda_kernels/{combine,softmax_kernel,layernorm_kernel}.so

echo "== smoke tests"
for t in test_softmax_fw test_softmax_bw test_layernorm_fw test_layernorm_bw; do
  printf "%-20s " "$t"
  n=$(python -m "kernel_tests.$t" 2>&1 | grep -c "Test passed" || true)
  echo "$n / 5 passed"
done
python -m pytest tests/test_kv_cache.py -q -p no:cacheprovider 2>&1 | tail -1 || true

echo
echo "done. new shells: run 'mt' (or 'source ~/.minitorch_env') to activate."
