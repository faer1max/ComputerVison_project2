"""Round-trip the two actual model preprocessors on normal reference views, CPU only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2VLImageProcessor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "part2"))
sys.path.insert(0, str(ROOT / "external/AnomalyDINO"))
from course_inputs import DINO_MEAN, DINO_STD, model_tensor, shared_rgb
from src.utils import augment_image


def main():
    torch.set_num_threads(2)
    encoder = ROOT / "experiments/qwen_spatial_bank/encoder"
    processor = Qwen2VLImageProcessor.from_pretrained(str(encoder), local_files_only=True)
    with (ROOT / "part2/reference_selections.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if (r["seed"], r["shot"], r["rank"]) == ("42", "2", "1")]
    results = []
    for row in refs:
        img = shared_rgb(ROOT / "data/VisA" / row["image"])
        views = augment_image(img)
        assert len(views) == 8
        views = views[:2]  # 0 and 45 degrees from the original reference augmentation.
        output = processor(images=views, return_tensors="pt", input_data_format="channels_last")
        assert output.image_grid_thw.tolist() == [[1, 28, 28], [1, 28, 28]]
        packed = output.pixel_values.reshape(2, 14, 14, 2, 2, 3, 2, 16, 16).numpy()
        assert np.array_equal(packed[:, :, :, :, :, :, 0], packed[:, :, :, :, :, :, 1])
        qwen = packed[:, :, :, :, :, :, 0].transpose(0, 1, 3, 6, 2, 4, 7, 5).reshape(2, 448, 448, 3)
        dino = np.stack([model_tensor(v, "dino").permute(1, 2, 0).numpy() for v in views])
        rgb = np.stack(views).astype(np.float64) / 255
        results.append(dict(category=row["category"], image=row["image"],
                            qwen_rgb_max_abs=float(np.abs((qwen + 1) / 2 - rgb).max()),
                            dino_rgb_max_abs=float(np.abs(dino * np.array(DINO_STD) + np.array(DINO_MEAN) - rgb).max())))
    assert len(results) == 6
    assert max(max(x["qwen_rgb_max_abs"], x["dino_rgb_max_abs"]) for x in results) < 1e-6
    (HERE / "input_reconstruction.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
