"""Three FP32 spatial feature grids from a single frozen Qwen visual forward."""
from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from torch import inference_mode

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "qwen_spatial_bank" / "encoder" / "vision.py"
spec = spec_from_file_location("frozen_qwen_spatial_encoder", ORIGINAL)
frozen_encoder = module_from_spec(spec)
spec.loader.exec_module(frozen_encoder)

MID_BLOCK = 11
FINAL_BLOCK = 23


def load_taps(device):
    """Load the read-only original encoder and its processor, using the earlier checkpoint."""
    return frozen_encoder.load_encoder(device)


def to_patch_grid(tokens, batch_size):
    """Undo Qwen's (merge row, merge column, patch row in block, patch column in block) order."""
    blocks = tokens.reshape(batch_size, 14, 14, 2, 2, -1)
    return blocks.permute(0, 1, 3, 2, 4, 5).reshape(batch_size, 28, 28, -1)


@inference_mode()
def encode_taps(model, images):
    """Encode 448² RGB uint8 arrays as merged 14² and two pre-merger 28² feature grids.

    pre_mid and pre_final are the raw block residual outputs before any merger LayerNorm.
    model.merger.norm(pre_final) applies the checkpoint's channel-wise affine LayerNorm.
    The original encode_images path supplies all preprocessing and the merged output.
    """
    captured = {}

    def capture(key):
        def hook(module, args, output):
            captured[key] = output
        return hook

    with ExitStack() as hooks:
        for key, layer in (("pre_mid", MID_BLOCK), ("pre_final", FINAL_BLOCK)):
            hooks.enter_context(model.blocks[layer].register_forward_hook(capture(key)))
        merged = frozen_encoder.encode_images(model, images)
    grids = {key: to_patch_grid(tokens, len(images)) for key, tokens in captured.items()}
    return {"merged": merged, **grids}
