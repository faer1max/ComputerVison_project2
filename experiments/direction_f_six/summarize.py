"""Audit binary decisions, sparse pixel edits and aggregate frozen cohorts with equal category weights."""
import numpy as np
import pandas as pd

from experiment import FULL, NEW, OLD, OUT, group_dirs, read
from compare import paired_counts, selected_ids, verify_pixel_edits
from prepare import quant
from review import MODEL, parse

COHORTS = {"original_two": OLD, "new_four": NEW, "all_six": OLD + NEW}


def summarize(frame, group_keys, rates, counts):
    # Every category contributes one average of its three matched reference seeds.
    means = frame.groupby(group_keys)[rates].mean()
    totals = frame.groupby(group_keys)[counts].sum()
    return means.join(totals).reset_index()


def tables(frame, stem, rates, counts):
    frame.to_csv(OUT / f"{stem}_per_seed.csv", index=False)
    category = summarize(frame, ["category", "method"], rates, counts)
    category.to_csv(OUT / f"{stem}_by_category.csv", index=False)
    scopes = []
    for cohort, categories in COHORTS.items():
        section = category[category.category.isin(categories)]
        scopes.append(summarize(section, ["method"], rates, counts).assign(cohort=cohort))
    result = pd.concat(scopes, ignore_index=True)
    result.to_csv(OUT / f"{stem}_summary.csv", index=False)
    return result


def audit_requests(directory, group):
    cases = []
    for item in group["items"]:
        if not (item["review_image"] or item["review_pixel"]):
            continue
        rec = read(directory / "reviews" / (item["id"] + ".json"))
        parsed = parse(rec["raw"], item["review_image"])
        if parsed != rec["result"] or rec["identity"]["model"] != MODEL or rec["model_returned"] != MODEL:
            raise ValueError(f"Review provenance mismatch in {directory.name}/{item['id']}")
        cases.append(dict(category=group["category"], seed=group["seed"], split=item["split"],
                          image=item["review_image"], pixel=item["review_pixel"],
                          both=item["review_image"] and item["review_pixel"], requests=1,
                          tokens=rec["usage"]["total_tokens"], seconds=rec["seconds"]))
    return cases


def main():
    images, pixels, requests, assignments, score_rows = [], [], [], [], []
    pixel_rates = ["pixel_auroc","pixel_ap","aupro","dice","iou","pixel_fpr","pixel_fnr",
                   "pixel_coverage","accepted_pixel_risk"]
    pixel_counts = ["eligible_pixels","held_pixels","pixel_corrected","pixel_harmed"]
    for category, seed, directory in group_dirs(OLD + NEW):
        group = read(directory / "queue.json")
        base = read(directory / "offline_metrics.json")
        reviewed = read(directory / "reviewed_metrics.json")
        requests.extend(audit_requests(directory, group))
        frame = pd.read_csv(directory / "reviewed_images.csv")
        test = frame[frame.split == "test"]
        archive = FULL / "dino" / f"seed_{seed}/shot_2" / category
        ref_test = pd.read_csv(archive / "test/predictions.csv")
        ref_val = pd.read_csv(archive / "validation/predictions.csv")
        if (ref_test.image.tolist() != test.image.tolist() or
            not np.array_equal(ref_test.score > quant(ref_val.score, .95), test.base)):
            raise ValueError("DINO decisions differ from Part 2 archive")
        selected = selected_ids(test, group["image_thresholds"][1])
        assert len(selected["normal_side"]) == len(selected["both_sides"])
        gates = {"dino":set(), "all_gray":set(test.loc[test.review_image, "id"]), **selected}
        for method, ids in gates.items():
            row = paired_counts(test, ids)
            if method in ("dino", "all_gray"):
                expected = (base if method=="dino" else reviewed)["image"]
                assert all(expected["direct_review"][k]==row[k] for k in ("fp","fn"))
                assert all(expected[k]==row[k] for k in ("corrected","harmed"))
            images.append(dict(category=category, seed=seed, method=method,
                               accuracy=1-row["risk"], recall=1-row["fnr"], **row))
        for r in test.itertuples():
            single = r.id in selected["normal_side"]
            final = int(r.decision == "defect") if single and r.decision in ("normal","defect") else r.base
            assignments.append(dict(category=category,seed=seed,image=r.image,id=r.id,truth=r.label,
                                    base=r.base,decision=r.decision,all_gray=r.review_image,
                                    both_sides=r.id in selected["both_sides"],normal_side=single,
                                    single_final=final))
        verify_pixel_edits(directory,group,reviewed["pixel"])
        for method,record in (("dino",base),("reviewed",reviewed)):
            pixels.append(dict(category=category,seed=seed,method=method,
                               **{k:record["pixel"][k] for k in pixel_rates+pixel_counts}))
            metrics = record["image"]["direct_review"]
            calibrated = record["image"]["validation_calibrated"]
            score_rows.append(dict(category=category,seed=seed,method=method,auroc=metrics["auroc"],
                                   ap=metrics["ap"],fnr_at_test_fpr_le_05=metrics["fnr_at_test_fpr_le_05"],
                                   validation_calibrated_fpr=calibrated["fpr"],
                                   validation_calibrated_fnr=calibrated["fnr"],
                                   coverage=record["image"]["retained_coverage"],
                                   retained_risk=record["image"]["retained_risk"]))
    image = pd.DataFrame(images)
    assert len(image)==72 and not image.duplicated(["category","seed","method"]).any()
    tables(image,"image",["accuracy","recall","fpr","fnr","risk"],
           ["test_images","reviewed","held","fp","fn","corrected","harmed"])
    tables(pd.DataFrame(pixels),"pixel",pixel_rates,pixel_counts)
    scores = pd.DataFrame(score_rows)
    scores.to_csv(OUT/"image_scores_per_seed.csv",index=False)
    cohort_scores = [scores[scores.category.isin(categories)].groupby(["category","method"])
                     .mean(numeric_only=True).groupby("method").mean().drop(columns="seed")
                     .assign(cohort=name).reset_index() for name,categories in COHORTS.items()]
    pd.concat(cohort_scores,ignore_index=True).to_csv(OUT/"image_scores_summary.csv",index=False)
    detail = pd.DataFrame(assignments)
    detail.to_csv(OUT/"image_assignments.csv",index=False)
    unique_changes = []
    for name, categories in COHORTS.items():
        subset=detail[detail.category.isin(categories)]
        corrected=subset[(subset.base!=subset.truth)&(subset.single_final==subset.truth)]
        harmed=subset[(subset.base==subset.truth)&(subset.single_final!=subset.truth)]
        unique_changes.append(dict(cohort=name,corrected_decisions=len(corrected),corrected_images=corrected.image.nunique(),
                                   harmed_decisions=len(harmed),harmed_images=harmed.image.nunique()))
    pd.DataFrame(unique_changes).to_csv(OUT/"normal_side_unique_changes.csv",index=False)
    calls=pd.DataFrame(requests)
    assert len(calls[calls.category.isin(NEW)])==782
    calls.groupby(["category","seed","split"])[["image","pixel","both","requests","tokens","seconds"]].sum().to_csv(
        OUT/"review_cost.csv")
    print("Verified 18 category/seed groups, 72 image-policy rows and all saved pixel flips.",flush=True)


if __name__=="__main__":
    main()
