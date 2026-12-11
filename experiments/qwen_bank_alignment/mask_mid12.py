"""Additional matched-mask comparison after observing the native image-level ablation."""
import json

import cv2
import numpy as np

from run_alignment import CATEGORIES, HIST, SEEDS, output_path, write_field


def main():
    for category in CATEGORIES:
        for seed in SEEDS:
            with np.load(output_path("mid12",category,seed)) as source:
                grids = source["grids"]
                paths = source["paths"].tolist()
                meta = json.loads(str(source["meta"]))
            masks = []
            archived_paths = []
            for split in ("validation","test"):
                with np.load(HIST/category/f"seed_{seed}/shot_2"/(split+".npz")) as archive:
                    old = json.loads(str(archive["meta_json"]))
                    assert old["references"] == meta["refs"]
                    archived_paths.extend(old["rel_paths"])
                    masks.append(archive["mask"].reshape(-1,32,32))
            assert archived_paths == paths
            aligned = np.stack([cv2.resize(grid,(32,32),interpolation=cv2.INTER_LINEAR) for grid in grids])
            name = "mid12_sharedmask"
            info = dict(meta, variant=name, condition="shared_mask", grid_size=32,
                        stage="exploratory_followup")
            write_field(output_path(name,category,seed), aligned*np.concatenate(masks), paths, info)


if __name__=="__main__":
    main()
