"""Select the cosine-distance exponent on source validation at fixed f and Q."""
import math

from fryum_score_control import (
    OUT as PREVIOUS, RUN, SOURCE, REFS, F0, F, FrozenCache, adapt, augment_image,
    datasets, features, json_write, load_json, mask_for, measures, native_map,
    native_rgb, new_encoder, np, patch_distances, pd, ranking_metrics, restore, torch,
)
from report_fryum_score_control import bootstrap_small_auc

OUT = PREVIOUS.parent / "d8_native_fryum_power_sweep"
POWERS = (.25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3., 4., 6., 8.)
Q = .95


@torch.inference_mode()
def scores_for(model, cache, sets, category, split, seeds, powers):
    samples = pd.concat([sets["calibration"].assign(part="cal"), sets[split].assign(part=split)])
    assert samples.image.is_unique
    banks = {}
    for seed in seeds:
        vectors = [features(model, view, "native").reshape(-1, 384)
                   for path in sets["refs"][seed] for view in augment_image(native_rgb(path))]
        banks[seed] = F.normalize(torch.cat(vectors), dim=-1)
    records = []
    for row in samples.itertuples():
        rgb = native_rgb(row.image)
        patches = features(model, rgb, "native")
        foreground = cache.get([row.image], ["foreground"])["foreground"].reshape(1, 1, 32, 32)
        mask = mask_for(row.mask) if row.label == "anomaly" else None
        small = mask is not None and 0 < mask.mean() <= .01
        for seed, bank in banks.items():
            distance = patch_distances(patches.reshape(1, -1, 384), bank).reshape(patches.shape[:2])
            for p in powers:
                transformed = distance if p == 1 else distance.clamp_min(0).pow(p)
                heat = native_map(transformed, foreground, *rgb.shape[:2])
                count = math.ceil(heat.size * F0)
                top = np.partition(heat.ravel(), -count)[-count:]
                score = top.mean(dtype=np.float64) ** (1 / p)
                pixel_ap = ranking_metrics(heat[mask], np.sort(heat[~mask]))[1] if small else None
                records.append(dict(category=category, reference_seed=seed, part=row.part, image=row.image,
                                    label=row.label, small=small, p=p, score=score, small_pixel_ap=pixel_ap))
    return pd.DataFrame(records)


def archived(category, split, seeds, powers):
    frames = []
    for seed in seeds:
        frame = pd.read_csv(PREVIOUS / "scores" / f"{category}-{split}-{seed}.csv")
        frames.append(frame[(frame.f == F0) & frame.p.isin(powers)].drop(columns="f"))
    return pd.concat(frames, ignore_index=True)


def summarize(scores):
    stats = []
    for (category, seed, p), rows in scores.groupby(["category", "reference_seed", "p"]):
        calibration = rows[rows.part == "cal"]
        threshold = np.quantile(calibration.score, Q, method="higher")
        stats.append(dict(category=category, reference_seed=seed, p=p, threshold=threshold,
                          **measures(rows[rows.part != "cal"], threshold)))
    return pd.DataFrame(stats)


def choose(frame):
    macro = frame.groupby("p")[["small_auc", "auc"]].mean().round(12)
    return min(macro.index, key=lambda p: (-macro.at[p, "small_auc"], -macro.at[p, "auc"], abs(math.log(p)), p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    settings = dict(p_grid=list(POWERS), top_fraction=F0, calibration_quantile=Q,
                    primary="source category macro small-defect image AUROC",
                    tie_break=["macro image AUROC", "smallest absolute log(p)", "smaller p"],
                    source=list(SOURCE), source_reference=42, checkpoint="B/D8-101/step-180",
                    target="fryum", target_references=list(REFS))
    json_write(OUT / "protocol.json", settings)
    assert "4060" in torch.cuda.get_device_name(0)
    model = new_encoder()
    adapt(model, 4, 0)
    folder = RUN / "B/D8-101"
    assert load_json(folder / "selected.json")["step"] == 180
    restore(folder / "step-180.pt", model)
    data = datasets()
    cache = FrozenCache(RUN / "frozen_features")
    validations = []
    for category in SOURCE:
        path = OUT / f"validation_{category}.csv"
        if path.exists():
            scores = pd.read_csv(path)
        else:
            scores = scores_for(model, cache, data[category], category, "holdout", (42,), POWERS)
            pending = path.with_suffix(".pending")
            scores.to_csv(pending, index=False)
            pending.replace(path)
        assert set(scores.p) == set(POWERS)
        old = archived(category, "holdout", (42,), [1, 2, 4]).set_index(["image", "p"])
        check = scores.set_index(["image", "p"]).loc[old.index]
        np.testing.assert_allclose(check.score, old.score, rtol=3e-6, atol=1e-7)
        validations.append(summarize(scores))
        print("Completed source", category, flush=True)
    val = pd.concat(validations)
    val.to_csv(OUT / "source_metrics.csv", index=False)
    val.groupby("p").mean(numeric_only=True).drop(columns=["reference_seed", "threshold"]).to_csv(OUT / "source_macro.csv")
    winner = float(choose(val))
    omitted = {c: float(choose(val[val.category != c])) for c in SOURCE}
    json_write(OUT / "source_lock.json", dict(**settings, selected_p=winner, leave_one_source_out=omitted))
    print("Locked exponent", winner, "leave-one-product-out", omitted, flush=True)

    target = archived("fryum", "test", REFS, {1., 2., winner} & {1., 2., 4.})
    if winner not in {1., 2., 4.}:
        extra = scores_for(model, cache, data["fryum"], "fryum", "test", REFS, [winner])
        target = pd.concat([target, extra], ignore_index=True)
    sizes = target.groupby(["reference_seed", "p", "part"]).size().unstack()
    assert sizes.cal.eq(45).all() and sizes.test.eq(150).all()
    target.to_csv(OUT / "target_scores.csv", index=False)
    test = summarize(target)
    test.to_csv(OUT / "target_per_reference.csv", index=False)
    mean = test.groupby("p").mean(numeric_only=True).drop(columns=["reference_seed", "threshold"])
    mean.to_csv(OUT / "target_macro.csv")
    decisions = target[target.part == "test"].rename(columns={"reference_seed": "ref"}).copy()
    decisions["policy"] = decisions.p.map(lambda p: "native_base" if p == 1 else f"p={p:g}")
    bootstrap_small_auc(decisions).to_csv(OUT / "target_small_auc_intervals.csv")
    print(mean.to_string(), flush=True)


if __name__ == "__main__":
    main()
