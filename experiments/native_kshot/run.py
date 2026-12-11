"""Evaluate the locked B-101 checkpoint with the original nested Part 2 references."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/native_d8_continuation"))
from evaluate import BASE, DEFAULT_OUT, GROUPS, REF_SEEDS, datasets, make_models, measure, json_write
from native_ops import NativeOps, augment_image, native_rgb

OUT = ROOT / "outputs/part3/native_kshot"


class VariableBank(NativeOps):
    @torch.no_grad()
    def bank(self, paths):
        vectors = []
        for path in paths:
            for rgb in augment_image(native_rgb(path)):
                vectors.append(self._tail(self.student, self._prefix(rgb)))
        return F.normalize(torch.cat(vectors), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(9))
    args = parser.parse_args()
    category = GROUPS["A"][args.index // 3]
    seed = REF_SEEDS[args.index % 3]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sets = datasets()[category]
    table = pd.read_csv(ROOT / "part2/reference_selections.csv")
    refs = table[(table.category == category) & (table.seed == seed)]
    ops = VariableBank(*make_models(BASE))
    longest = refs[refs.shot == 8].sort_values("rank").image.tolist()
    for k in (1, 2, 4, 8):
        paths = refs[refs.shot == k].sort_values("rank").image.tolist()
        assert len(set(paths)) == k and paths == longest[:k]
        dst = OUT / category / f"seed-{seed}-k{k}.json"
        if dst.exists():
            continue
        if k == 2:
            result = json.loads((DEFAULT_OUT / "target/A" / category / f"ref-{seed}.json").read_text())
            assert result["references"] == paths and result["step"] == 0
        else:
            result = measure(ops, dict(sets, refs={seed: paths}), seed)
        json_write(dst, dict(category=category, seed=seed, k=k, references=paths,
                             metrics=result["metrics"], images=result["images"], calibration=result["calibration"]))
        print(category, seed, k, result["metrics"]["image_auc"], flush=True)


if __name__ == "__main__":
    main()
