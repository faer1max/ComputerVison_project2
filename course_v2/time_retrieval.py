"""Time CPU FAISS retrieval separately from GPU encoder forward passes."""
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part2"))
from benchmark import faiss, np

import torch
from evaluate import check_queries, normalize, search, write_json
from forward import evaluation_rows, launch_options, working_dir
from protocol import SEEDS, SHOTS


def main():
    options = launch_options().parse_args()
    faiss.omp_set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = platform.processor() or platform.machine()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            device = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    for category in options.categories:
        destination = working_dir(options) / category
        calibration, banks, test = evaluation_rows(category, options.smoke)
        with np.load(destination / "dino.npz") as data:
            check_queries(data, [*calibration.image, *test.image])
            names = data["references"].tolist()
            references = data["reference_tokens"]
            masks = data["masks"][len(calibration):len(calibration) + 12]
            tokens = data["tokens"][len(calibration):len(calibration) + 12]
        queries = [feature[mask].copy() for feature, mask in zip(tokens, masks)]
        queries = [query for query in queries if len(query)]
        if not queries:
            raise ValueError(f"No foreground patches for {category} retrieval sample")
        for query in queries:
            faiss.normalize_L2(query)

        rows = []
        for seed in SEEDS:
            for shot in SHOTS:
                bank = np.concatenate([references[names.index(image)]
                                       for image in banks[seed].image.iloc[:shot]])
                faiss.normalize_L2(bank)
                index = faiss.IndexFlatL2(bank.shape[1])
                index.add(bank)
                cpu_distances, _ = index.search(queries[0], 1)
                gpu_distances = search(normalize(queries[0]), normalize(bank)).cpu().numpy()
                max_error = float(np.max(np.abs(cpu_distances.ravel() / 2 - gpu_distances)))
                if max_error > 1e-5:
                    raise ValueError(f"CPU and GPU exact search disagree: {max_error}")
                for query in queries[:3]:
                    index.search(query, 1)
                started = time.perf_counter()
                for _ in range(3):
                    for query in queries:
                        index.search(query, 1)
                elapsed = time.perf_counter() - started
                rows.append({
                    "stage": "exact_retrieval",
                    "category": category,
                    "device": device,
                    "faiss": faiss.__version__,
                    "threads": 4,
                    "seed": seed,
                    "shot": shot,
                    "input_pixels": 448,
                    "images": len(queries),
                    "repeats": 3,
                    "ms_per_test_image": elapsed * 1000 / (3 * len(queries)),
                    "bank_mib": bank.nbytes / (2 ** 20),
                    "max_cpu_gpu_distance_difference": max_error,
                })
        write_json(destination / "retrieval.json", rows)
        print(f"{category}: timed {len(rows)} retrieval configurations", flush=True)


if __name__ == "__main__":
    main()
