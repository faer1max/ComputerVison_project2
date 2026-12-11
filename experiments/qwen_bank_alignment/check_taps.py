"""Independent token order / official output checks using only normal training images."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from taps import FINAL_BLOCK, MID_BLOCK, encode_taps, frozen_encoder, load_taps, to_patch_grid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def processor_coordinate_check(processor):
    # R,G encode ground-truth patch coordinates, so all 784 spatial locations have unique labels.
    coords = np.arange(448, dtype=np.int32) // 16
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    image[:, :, 0] = coords[:, None]
    image[:, :, 1] = coords[None, :]
    packed = processor(images=[image], return_tensors="pt", input_data_format="channels_last")
    # The official processor emits [patch, channel, repeated time, patch h, patch w],
    # rescaled by mean=0.5/std=0.5. Recover the coordinate labels from its output.
    colors = packed.pixel_values.reshape(784, 3, 2, 16, 16)[:, :2, 0, 0, 0]
    raster = ((to_patch_grid(colors, 1)[0]+1)*127.5).round().int()
    rows, cols = torch.meshgrid(torch.arange(28), torch.arange(28), indexing="ij")
    assert torch.equal(raster, torch.stack((rows, cols), dim=-1).int())
    return int(raster.shape[0]*raster.shape[1])


def normal_inputs():
    with (ROOT / "part2/reference_selections.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    group = sorted((r for r in rows if r["category"] == "capsules" and r["seed"] == "42" and r["shot"] == "2"),
                   key=lambda r: int(r["rank"]))
    assert len(group) == 2
    paths = [r["image"] for r in group]
    arrays = []
    for path in paths:
        with Image.open(ROOT / "data/VisA" / path) as im:
            arrays.append(np.asarray(im.convert("RGB").resize((448,448), Image.Resampling.BILINEAR)).copy())
    return paths, arrays


def distances(grid):
    unit = F.normalize(grid, dim=-1)
    across = (1 - (unit[0] * unit[1]).sum(-1)).mean()
    horiz = (1 - (unit[:,:,:-1] * unit[:,:,1:]).sum(-1)).mean()
    bank, query = unit.flatten(1,2)
    nearest = (1 - (query @ bank.T).amax(-1)).mean()
    return {"between_images_same_cell_mean": across.item(),
            "within_image_horizontal_neighbor_mean": horiz.item(),
            "second_image_to_first_nearest_patch_mean": nearest.item()}


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = load_taps("cuda")
    assert len(model.blocks) == FINAL_BLOCK+1 and not model.merger.use_postshuffle_norm
    count = processor_coordinate_check(model.processor)
    paths, imgs = normal_inputs()
    taps = encode_taps(model, imgs)
    baseline = frozen_encoder.encode_images(model, imgs)
    err = float((baseline-taps["merged"]).abs().max())
    assert err == 0
    # Independently implement the official merger from the returned raster pre_final grid.
    # Block concatenation uses (top-left, top-right, bottom-left, bottom-right).
    norm = model.merger.norm
    normalized = F.layer_norm(taps["pre_final"], (1024,), norm.weight, norm.bias, norm.eps)
    packed = torch.cat([normalized[:, dy::2, dx::2] for dy in range(2) for dx in range(2)], dim=-1)
    flat = packed.reshape(-1, 4096)
    rebuilt = model.merger.linear_fc2(model.merger.act_fn(model.merger.linear_fc1(flat)))
    reconstruction = float((rebuilt.reshape_as(baseline)-baseline).abs().max())
    assert reconstruction < 1e-5
    metrics = {key: distances(grid) for key, grid in {**taps, "pre_final_merger_norm": normalized}.items()}
    assert all(value > 0 for per_grid in metrics.values() for value in per_grid.values())
    result = dict(input_images=paths, blocks_zero_based={"pre_mid":MID_BLOCK,"pre_final":FINAL_BLOCK},
                  feature_shapes={name:list(t.shape) for name,t in taps.items()},
                  verified_patch_positions=count, merged_max_abs_vs_original=err,
                  merger_rebuilt_from_raster_pre_final_max_abs=reconstruction, merger_norm_eps=norm.eps,
                  cosine_distance=metrics)
    (HERE / "tap_checks.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
