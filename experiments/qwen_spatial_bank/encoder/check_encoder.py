"""Verify actual checkpoint loading, spatial ordering in the processor and batch invariance."""
import json
import platform

import numpy as np
import torch
import transformers
from torch.nn import functional as F

from vision import HERE, load_encoder, encode_images


def main():
    torch.set_num_threads(4)
    model = load_encoder("cuda")
    blank = np.full((448, 448, 3), 127, dtype=np.uint8)
    marked = blank.copy()
    marked[3*32:4*32, 9*32:10*32] = 255
    inputs = model.processor(images=[marked], return_tensors="pt", input_data_format="channels_last")
    brightness = inputs.pixel_values.reshape(196, 4, -1).mean(dim=(1, 2))
    assert int(brightness.argmax()) == 3*14+9
    batch = encode_images(model, [blank, marked])
    solo = encode_images(model, [marked])
    repeated = encode_images(model, [marked])
    assert torch.isfinite(batch).all() and torch.isfinite(solo).all()
    difference = 1 - F.cosine_similarity(batch[0], batch[1], dim=-1)
    min_cos = F.cosine_similarity(batch[1], solo[0], dim=-1).min().item()
    repeat_err = (repeated-solo).abs().max().item()
    record = dict(torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(), weight_dtype=str(model.dtype), feature_shape=list(batch.shape),
                  processor_target_cell=[3,9], processor_brightest_index=int(brightness.argmax()),
                  min_same_image_batch_solo_cosine=min_cos, repeated_max_abs=repeat_err,
                  largest_perturbation_cosine_distance=float(difference.max()),
                  largest_perturbation_grid_index=np.unravel_index(int(difference.argmax()), (14,14)))
    record["largest_perturbation_grid_index"] = list(map(int, record["largest_perturbation_grid_index"]))
    print(json.dumps(record), flush=True)
    assert min_cos > 0.99 and repeat_err < 1e-5 and difference.max().item() > 1e-4
    (HERE / "encoder_check.json").write_text(json.dumps(record, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
