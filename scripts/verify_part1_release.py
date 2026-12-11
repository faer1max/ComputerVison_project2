'Verify full Part 1 outputs, source identity, splits, image and pixel metrics.'
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part1"))
import common
sys.path.insert(0,str(ROOT/'scripts'))
from source_provenance import matches_hashes


def load_eval():
    'Load the shared evaluator the same way the Part 2 runner does.'
    spec = importlib.util.spec_from_file_location("shared_evaluation", ROOT / "part1/03_evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_release():
    'Fail on inconsistent sources, configurations, rows, maps or metrics.'
    metrics = pd.read_csv(common.OUTPUT_DIR / "evaluation/metrics.csv")
    expected_hashes = common.source_revision()
    evaluation = load_eval()
    protocol = common.PROTOCOL
    eval_protocol = json.loads((common.OUTPUT_DIR / "evaluation/evaluation_protocol.json").read_text())
    # The published evaluation settings must be the protocol settings, not stale literals.
    for key, expected in [("aupro_thresholds", int(protocol["aupro_thresholds"])),
                          ("aupro_connectivity", int(protocol["aupro_connectivity"])),
                          ("aupro_max_fpr", float(protocol["aupro_max_fpr"]))]:
        if eval_protocol.get(key) != expected:
            raise ValueError(f"evaluation_protocol.json {key} != experiment_protocol.json")
    checks = []
    compared = 0
    for method in ["template", "autoencoder"]:
        for category in common.REQUIRED_CATEGORIES:
            directory = common.OUTPUT_DIR / method / category
            metadata = json.loads((directory / "run_metadata.json").read_text())
            if not matches_hashes(metadata["source_sha256"],expected_hashes,ROOT):
                raise ValueError(f"Source identity mismatch: {method}/{category}")
            if metadata["image_size"] != list(common.IMAGE_SIZE):
                raise ValueError("Input size mismatch")
            if metadata.get("seed") != protocol["split_seed"]:
                raise ValueError(f"Split seed differs from the protocol: {method}/{category}")
            if method == "autoencoder" and metadata["epochs_requested"] != common.PROTOCOL["autoencoder_epochs"]:
                raise ValueError("AE epoch count differs from the protocol")
            if method == "autoencoder":
                import torch
                history = pd.read_csv(directory / "training_history.csv")
                expected_epochs = common.PROTOCOL["autoencoder_epochs"]
                if history.epoch.tolist() != list(range(1, expected_epochs + 1)):
                    raise ValueError("Training history has missing epochs")
                best_epoch = int(history.loc[history.validation_mse.idxmin(), "epoch"])
                checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
                if (best_epoch != metadata["best_epoch"] or checkpoint["best_epoch"] != best_epoch
                        or checkpoint["image_size"] != list(common.IMAGE_SIZE)
                        or checkpoint["category"] != category):
                    raise ValueError("Best epoch or parameters differ from the protocol")
                if checkpoint.get("seed") != protocol["split_seed"]:
                    raise ValueError("Checkpoint seed differs from the protocol")
            fit, validation = common.split_normal_train(common.load_visa_split(category, "train"))
            test = common.load_visa_split(category, "test")
            if set(fit.image) & set(validation.image) or set(fit.image) & set(test.image) or set(validation.image) & set(test.image):
                raise ValueError("Reference leakage detected")
            count = 0
            tables = {}
            for split, expected in [("validation", validation), ("test", test)]:
                predictions = pd.read_csv(directory / split / "predictions.csv")
                if set(predictions.image) != set(expected.image) or len(predictions) != len(expected):
                    raise ValueError(f"Missing, repeated or unexpected rows: {method}/{category}/{split}")
                # Labels and resolved paths must be the official split, not self-consistent copies.
                if predictions.set_index("image").label.to_dict() != expected.set_index("image").label.to_dict():
                    raise ValueError(f"Label column differs from the official split: {method}/{category}/{split}")
                for column in ("image_path", "mask_path"):
                    left = predictions.set_index("image")[column].fillna("").astype(str)
                    right = expected.set_index("image")[column].fillna("").astype(str)
                    if left.to_dict() != right.to_dict():
                        raise ValueError(f"{column} differs from the official split: {method}/{category}/{split}")
                maps = []
                for row in predictions.itertuples():
                    anomaly_map = np.load(row.map_path)
                    if anomaly_map.dtype != np.float32:
                        raise ValueError(f"Anomaly map is not float32: {row.map_path}")
                    if anomaly_map.shape != common.IMAGE_SIZE[::-1] or not np.isfinite(anomaly_map).all():
                        raise ValueError(f"Invalid anomaly map: {row.map_path}")
                    if not np.isclose(common.image_score(anomaly_map), row.score, atol=1e-6, rtol=1e-5):
                        raise ValueError("CSV score differs from the raw map")
                    maps.append(anomaly_map)
                    count += 1
                tables[split] = (predictions, maps)
            row = metrics.query("method == @method and category == @category").iloc[0]
            validation, validation_maps = tables["validation"]
            test, test_maps = tables["test"]
            threshold = evaluation.calibrate_threshold(validation)
            labels = test.label.eq("anomaly").to_numpy()
            expected_image = {"image_auroc": roc_auc_score(labels, test.score),
                              "image_ap": average_precision_score(labels, test.score),
                              "image_fpr_at_threshold": float((test.loc[~labels, "score"] > threshold).mean())}
            for key, value in expected_image.items():
                if not np.isclose(row[key], value, rtol=0, atol=1e-9):
                    raise ValueError(f"Recomputed image metric differs: {key}")
            target = float(protocol["image_target_fpr"])
            if float((validation.score > threshold).mean()) > target + 1e-9:
                raise ValueError("Validation FPR exceeds the target limit")
            # Localization metrics are recomputed from the raw maps and official masks.
            pixel_threshold = evaluation.calibrate_pixel_threshold(validation)
            pixel_truth = np.concatenate([common.load_mask(path, common.IMAGE_SIZE).ravel()
                                          for path in test.mask_path.where(test.mask_path.notna(), None)])
            pixel_scores = np.concatenate([anomaly_map.ravel() for anomaly_map in test_maps])
            recomputed = {"pixel_threshold": pixel_threshold,
                          "pixel_auroc": roc_auc_score(pixel_truth, pixel_scores),
                          "pixel_ap": average_precision_score(pixel_truth, pixel_scores),
                          "aupro": evaluation.compute_aupro(test, test_maps)}
            for key, value in recomputed.items():
                if not np.isclose(row[key], value, rtol=1e-6, atol=1e-9):
                    raise ValueError(f"Recomputed localization metric differs: {key}")
            if float(row["aupro_max_fpr"]) != float(protocol["aupro_max_fpr"]):
                raise ValueError("AUPRO FPR limit differs from the protocol")
            checks.append({"method": method, "category": category, "finite_maps_verified": count,
                           "image_metrics_recomputed": 3, "localization_metrics_recomputed": 3})
            compared += 1
    return {"status": "passed", "rows_verified": compared, "source_sha256": expected_hashes,
            "checks": checks,
            "total_maps_verified": sum(item["finite_maps_verified"] for item in checks)}


if __name__ == "__main__":
    result = verify_release()
    path = common.OUTPUT_DIR / "evaluation/release_verification.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
