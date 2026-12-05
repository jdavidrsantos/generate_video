"""Converts a Hugging Face wav2vec2 checkpoint (pytorch_model.bin) into the
fp16 safetensors file ComfyUI's AudioEncoderLoader reads. Loads with
weights_only=True: tensors only, no pickled code is run."""
import sys

import torch
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
state = torch.load(src, map_location="cpu", weights_only=True)
# The speech-to-text head is not used for features.
tensors = {k: v.half().contiguous() for k, v in state.items()
           if not k.startswith("lm_head.") and v.is_floating_point()}
save_file(tensors, dst)
print(f"{dst}: {len(tensors)} tensors")
