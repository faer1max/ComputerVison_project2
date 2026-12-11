"""Extract evaluation inputs from frozen checkpoints, without training."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "part1"), str(ROOT / "part2")]
import common
from course_inputs import model_tensor, shared_rgb
from models import foreground_masks, load_clip, load_dino
from protocol import split_references


def evaluation_rows(category, smoke):
    calibration, banks = split_references(common.load_visa_split(category, "train"))
    test = common.load_visa_split(category, "test")
    if smoke:
        normals = test[test.label == "normal"].head(2)
        anomalies = test[test.label == "anomaly"].head(2)
        test = test.loc[normals.index.union(anomalies.index)]
    return calibration, banks, test


def launch_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", choices=common.REQUIRED_CATEGORIES,
                        default=common.REQUIRED_CATEGORIES)
    parser.add_argument("--smoke", action="store_true", help="Use four test queries per category.")
    return parser


def working_dir(options):
    return options.output.resolve() / ("smoke" if options.smoke else "full")


def time_images(family, paths, forward):
    warmup = model_tensor(common.DATA_ROOT / paths[0], family).unsqueeze(0).cuda()
    for _ in range(3):
        forward(warmup)
    del warmup
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    features, times = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for relative in paths:
        tensor = model_tensor(common.DATA_ROOT / relative, family).unsqueeze(0).cuda()
        start.record()
        result = forward(tensor)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        features.append(result.cpu().numpy())
    return np.concatenate(features), np.array(times), torch.cuda.max_memory_allocated()


@torch.inference_mode()
def main():
    parser = launch_options()
    parser.add_argument("model", choices=("dino", "clip"))
    options = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assets = Path(os.environ.get("CVPROJECT_ASSETS", ROOT)).resolve()
    if options.model == "dino":
        dino = load_dino(assets)
        from src.utils import augment_image

        def encode(tensor):
            return dino.model.get_intermediate_layers(tensor)[0]
    else:
        model, text = load_clip(assets)

        def encode(tensor):
            return model.encode_image(tensor, [24], DPAM_layer=20)[0]

    for category in options.categories:
        destination = working_dir(options) / category / f"{options.model}.npz"
        if destination.exists():
            print(f"{category}: using completed {options.model} features", flush=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        calibration, banks, test = evaluation_rows(category, options.smoke)
        paths = [*calibration.image, *test.image]
        features, times, peak = time_images(options.model, paths, encode)
        metadata = {
            "stage": "encoder_forward",
            "model": options.model,
            "category": category,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "input_pixels": 448,
            "batch_size": 1,
            "warmup_images": 3,
            "images": len(test),
            "ms_per_test_image": float(times[len(calibration):].mean()),
            "peak_gpu_allocated_mib": peak / (2 ** 20),
        }
        output = {"paths": paths, "timing": json.dumps(metadata)}
        if options.model == "dino":
            references = sorted({relative for bank in banks.values() for relative in bank.image})
            with threadpool_limits(limits=4):
                masks = foreground_masks(dino, features)
            reference_tokens = []
            for relative in references:
                images = augment_image(shared_rgb(common.DATA_ROOT / relative))
                reference_tokens.append(np.concatenate([
                    dino.extract_features(model_tensor(image, "dino")) for image in images
                ]))
            output.update(tokens=features, masks=masks, references=references,
                          reference_tokens=np.stack(reference_tokens))
        else:
            vectors = torch.from_numpy(features).cuda().reshape(len(paths), -1)
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
            scores = ((vectors @ text[0].T) / .07).softmax(-1)[:, 1]
            output.update(scores=scores.cpu().numpy(), image_features=features)
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, **output)
        temporary.replace(destination)
        print(f"{category}: {json.dumps(metadata)}", flush=True)


if __name__ == "__main__":
    main()
