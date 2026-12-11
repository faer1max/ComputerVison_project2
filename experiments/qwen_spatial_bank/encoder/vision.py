"""Offline, merged spatial tokens of the Qwen3-VL-Embedding-2B vision tower."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

HERE = Path(__file__).resolve().parent


def load_encoder(device):
    """Load only the published visual parameters, without a language model or network."""
    device = torch.device(device)
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf8"))["vision_config"]
    config = Qwen3VLVisionConfig(**cfg)
    config._attn_implementation = "sdpa"
    model = Qwen3VLVisionModel(config)
    state = load_file(HERE / "visual.safetensors")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    # The checkpoint stores BF16 values. Widen exactly for numerically stable inference.
    model = model.to(device=device, dtype=torch.float32).eval()
    model.processor = Qwen2VLImageProcessor.from_pretrained(str(HERE), local_files_only=True)
    return model


@torch.inference_mode()
def encode_images(model, rgb_arrays):
    """Return [batch, 14, 14, 2048] float32 pre-language image features in raster order."""
    if len(rgb_arrays) == 0 or any(
            im.dtype != np.uint8 or im.shape != (448, 448, 3) for im in rgb_arrays):
        raise ValueError("Expected a nonempty batch of 448x448 uint8 RGB arrays")
    inputs = model.processor(images=list(rgb_arrays), return_tensors="pt", input_data_format="channels_last")
    grid = inputs["image_grid_thw"]
    if not (grid == torch.tensor([1, 28, 28])).all():
        raise ValueError(f"Unexpected processor grid {grid.tolist()}")
    output = model(inputs["pixel_values"].to(device=model.device, dtype=model.dtype),
                   grid_thw=grid.to(model.device), return_dict=True)
    # Processor packs contiguous 2x2 patch blocks in merged-grid row-major order.
    tokens = output.pooler_output
    if tokens.shape != (len(rgb_arrays) * 196, 2048):
        raise ValueError(f"Unexpected visual output {tuple(tokens.shape)}")
    return tokens.reshape(len(rgb_arrays), 14, 14, 2048).float()
