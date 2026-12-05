#!/bin/bash
# PyTorch on CUDA 13 (cu130) for Blackwell. ComfyUI's comfy_kitchen keeps its
# CUDA kernels off on cu128 ("You need pytorch with cu130 or higher"). Same
# torch version as before (2.9.1), only the CUDA build changes.
#
# Everything compiled against torch has to follow: torchvision, torchaudio and
# xformers come as cu130 wheels; SageAttention has no wheel and is rebuilt from
# the v2.2.0 tag with a CUDA 13 toolkit, which is removed again afterwards
# (the cu130 wheels bring their own CUDA runtime libraries).
#
# Needs an NVIDIA driver >= 580 on the host: restrict the RunPod endpoint's
# allowed CUDA versions to 13.0 and up, or workers on older hosts get no GPU.
set -euo pipefail

TORCH=2.9.1
TORCHVISION=0.24.1
TORCHAUDIO=2.9.1
XFORMERS=0.0.33.post2
SAGE_REF=v2.2.0
# Same kernels as the previous build (sm80 + sm89, which Blackwell also runs),
# plus native 12.0 for the RTX PRO 6000 / 5090.
SAGE_ARCHS="8.0;8.6;8.9;12.0"
INDEX=https://download.pytorch.org/whl/cu130

pip uninstall -y torch torchvision torchaudio xformers sageattention
# The cu12 runtime wheels go first: some cu13 ones install the same files
# (nvidia/cusparselt/lib/libcusparseLt.so.0, ...), and removing the cu12
# package afterwards would delete them.
pip list --format=freeze | grep -E '^nvidia-.*-cu12==' | cut -d= -f1 | xargs -r pip uninstall -y
pip install --no-cache-dir --index-url "$INDEX" \
    "torch==${TORCH}" "torchvision==${TORCHVISION}" "torchaudio==${TORCHAUDIO}" "xformers==${XFORMERS}"
python -c "import torch; print('torch', torch.__version__)"

# CUDA 13 toolkit, only to compile SageAttention.
cd /tmp
wget -q --tries=5 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
# The base image ships the keyring with its source list deleted, and dpkg does
# not restore a removed conffile: write it (temporarily) by hand.
echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /" \
    > /etc/apt/sources.list.d/cuda-build.list
apt-get update
apt-get install -y --no-install-recommends cuda-toolkit-13-0
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"

git clone --depth 1 --branch "$SAGE_REF" https://github.com/thu-ml/SageAttention /tmp/SageAttention
cd /tmp/SageAttention
# Low parallelism on purpose: each nvcc job on the sm89 kernels takes several
# GB, and 4 x 4 x 8 of them ran a 16 GB Docker VM out of memory.
# SAGE_JOBS=<n> raises it on a bigger build machine.
TORCH_CUDA_ARCH_LIST="$SAGE_ARCHS" EXT_PARALLEL=1 NVCC_APPEND_FLAGS="--threads 2" MAX_JOBS="${SAGE_JOBS:-3}" \
    pip install --no-cache-dir --no-build-isolation .
cd /
rm -rf /tmp/SageAttention /tmp/cuda-keyring_1.1-1_all.deb

apt-get purge -y cuda-toolkit-13-0
apt-get autoremove -y
rm -rf /usr/local/cuda-13.0 /var/lib/apt/lists/* /etc/apt/sources.list.d/cuda-build.list

# Fail the build here, not on a customer's job.
python - <<'EOF'
import torch, torchvision, torchaudio, xformers
import sageattention
from sageattention import _qattn_sm80, _qattn_sm89, _fused  # compiled kernels load
assert torch.version.cuda.startswith("13."), torch.version.cuda
print("torch", torch.__version__, "cuda", torch.version.cuda, "xformers", xformers.__version__)
EOF
