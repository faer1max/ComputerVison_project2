# Part 3 experiments on VisA

The experiments below ask how the reference bank, feature representation, score aggregation and review policy affect detection, localization and cost. The course comparison uses the team's original normal split and reference seeds. The supervised transfer experiments also use labeled defects **from other products**. Their scores belong to a different training regime. Several efficiency sweeps used seed 42 only.

| Study | What was tested | Evidence |
| --- | --- | --- |
| A. Layers, scales and readout | DINO layers 6/9/12, CLIP depth and scale, feature-map fusion, and the fraction of the heatmap used for image scoring. At 1-shot, selecting the tail width on the other five products raised the held-out macro AUROC from 0.9438 to 0.9525. Other products' labels participated in selection. | [Layer and readout tables](direction_a/local), [selection code](direction_a/local/agg_locv.py) |
| D. DINO and CLIP | Equal-weight fusion of normal-calibrated image scores; CLIP native versus heatmap scoring; an exploratory rank control. The directory also preserves the few-shot CLIP evaluator, harvest code and design proposals. | [Paired results and command](direction_d/README.md), [few-shot evaluator](direction_d/evaluate.py) |
| E. Memory and efficiency | Exact search, ANN indexes, quantization, PCA/PQ, prototypes, k-center and backbone variants. With 8 references, k-center reduced resident bank memory from 48 to 6 MiB and GPU search time from 1.917 to 0.275 ms/image. AUPRO fell from 0.9578 to 0.9558. Timings cover retrieval only. | [Per-product accuracy](direction_e/sweep_per_category.csv), [memory and timings](direction_e/sweep_memory_time.csv), [quantized backbone runs](direction_e/quant_all_configs.csv) |
| F. Selective review | DINO or fused decisions near the normal-calibrated threshold were sent to Qwen. Whole-image and local-grid review, both sides, normal side and abnormal side were evaluated. At the same 170-image-review budget, normal-side replay reduced six-product FNR from 21.83% to 21.00% at 6.83% FPR. Reviewing the whole gray zone raised FNR to 26.50%. | [Six-product results](../experiments/direction_f_six/results), [report with examples](../experiments/direction_f_six/six_product_review.pdf) |
| Supervised DINO transfer | Two complementary product folds; frozen D0, LoRA, full-block updates and loss ablations. With two references and the full bank, updating the final four blocks (D8) raised held-out image AUROC from 0.9525 to 0.9717 and pixel AP from 0.4566 to 0.5609. | [Training code](../experiments/cross_category_study), [held-out macro table](../results/part3/dino_real_4060/target_macro.csv) |
| CLIP transfer | Compared wording, soft prompts, learned prototypes, visual LoRA and full visual updates. The saved experiments distinguish global ranking from pixel AP, source-selected checkpoints from fixed-step controls, and the final retest from the first run. | [Text results](../results/part3/clip_prompt_study), [visual results](../results/part3/clip_visual_frozen), [selected-checkpoint retest](../results/part3/clip_visual_retest_selected) |
| Native resolution and shot count | Checkpoint diagnostics, whole-image/tile controls, fryum readout, native continuation and D8 at four reference budgets. In the completed B-to-A continuation, source validation selected step zero in all three arms; the three held-out results coincide on 460 unique images. | [Continuation receipt](../results/part3/native_d8_continuation/target/COMPLETE.json), [shot results](../results/part3/native_kshot), [diagnostic tables](../results/part3) |
| Qwen reference selection | Compared model-selected normal references with random and DINO-based selection, first on two products and then four additional products. Candidate-pool size and final bank size differ. | [Two-product results](../experiments/part3_qwen/results), [four-product validation](../experiments/part3_qwen_validation/results) |
| Qwen feature banks | Tested gateway capabilities, extracted spatial tokens from a pinned public visual encoder, compared banks against DINO, then varied tap, spatial alignment and foreground masking. | [Interface probe](../experiments/qwen_feature_bank_probe), [spatial bank](../experiments/qwen_spatial_bank), [alignment results](../experiments/qwen_bank_alignment/results) |
| Native tiles and SkillOpt | Tested quadrant-based review and text guidance updates. The first updated rule failed its selection gate. The follow-up has offline diagnostics; a completed two-round blind evaluation is unavailable. | [Gate](../experiments/qwen_native_tiles/results/gate.json), [follow-up evidence](../experiments/qwen_skillopt_followup/results), [Qwen study report](../experiments/qwen_part3_report/qwen_studies.pdf) |

Files ending in PLAN and the synthetic-adaptation proposal describe possible experiments. Tables, per-image records and completion receipts identify measured runs. Each direction has its own paired baseline. The 8-shot memory sweep and the 2-shot supervised transfer cannot be added together as an end-to-end speed or accuracy gain.

## Environment and inputs

Start with [environment, dependencies, weights and VisA preparation](../PREPARATION.md) and run the full [Part 2 commands](../part2/README.md). Run commands below from the repository root with the same Python environment. Use the standard Part 2 output location, `outputs/course448/part2`, for the extended experiments. The original training scripts write to `outputs/part3`; archived summaries are under [results/part3](../results/part3). A fresh clone retains the archived results when rerunning these training scripts. Some historical evaluators write into their own experiment directory and reuse existing replies or skip existing predictions. Use a separate clone for a fresh collection; keep the published records for comparison.

The Qwen spatial encoder used transformers 5.22.2 and safetensors. Install these in a compatible copy of the model environment. Install requests and Pillow for remote image review. SkillOpt experiments use the upstream revision below. A new live Qwen call requires a compatible service, supported model and authorized credential. Set QWEN_API_BASE to the service's API base URL (ending in /v1) and supply CAMPUS_LLM_KEY or the --key-file argument indicated by the script. Stored decisions and answers allow offline analysis. A live service may produce different replies. Cluster submission wrappers require the site's Slurm configuration and an OpenSSH host alias in CVPROJECT_SSH_HOST.

```powershell
python -m pip install transformers==5.22.2 safetensors requests
python -m pip install "git+https://github.com/microsoft/SkillOpt.git@1729976294d07511131d391063da5fce22353d60"
```

## A and D. Rebuild features and compare decisions

The included inventories fix image paths and order. To rebuild the shared feature archive, use the pinned models from Part 2. DINO harvests the three layers and reference rotations; CLIP harvests the multiscale token data. The offline evaluators then consume the same archive.

```powershell
python part3/direction_a/remote/harvest_dino.py --src . --out part3/direction_a/harvest
python part3/direction_a/remote/harvest_clip.py --src . --out part3/direction_a/harvest
python part3/direction_a/remote/clipfs_dist.py --src . --out part3/direction_a/harvest
python part3/direction_a/local/rebuild_maps.py --verify
python part3/direction_a/local/evaluate_layer_fusion.py
python part3/direction_a/local/evaluate_few_shot.py --kind dino --layer 12
python part3/direction_a/local/evaluate_variants.py --pixel
python part3/direction_a/local/evaluate_fusion.py
python part3/direction_a/local/agg_simple.py
python part3/direction_a/local/agg_locv.py
python part3/direction_a/local/agg_locv_continuous.py
python part3/direction_d/fusion_gain_vs_shot.py
```

The last command uses only Part 2 prediction CSVs. The leave-one-product-out selection script can also run immediately against the published agg_simple_image.csv. See the [aggregation specification](direction_a/aggregation_spec.json) and the [paired fusion experiment](direction_d/README.md).

## E. Reconcile the original efficiency measurements

```powershell
python part3/direction_e/verify_retrieval.py . "$env:TEMP/visa-retrieval-audit"
```

This CPU-only command checks 288 macro values against the six per-product rows and reconstructs the accuracy/resource comparisons. The original A4500 sweep driver was unavailable in the local project; the published tables, figures, analysis and verifier support result replay. Reproducing those GPU timings from scratch still requires the original benchmark implementation. The separate two-reference transfer study includes an executable [k-center implementation](../experiments/cross_category_study/dino_real_data.py) with a different protocol.

## F and Qwen. Rebuild the selective-review and reference experiments

Run the two-product experiments before the six-product extension, which reuses their queues and decisions. The following order follows the actual dependencies. Remote collection steps are marked in the commands. For replay use the published responses and proceed to evaluation after preparing the required Part 2 outputs.

```powershell
python experiments/direction_f_qwen/prepare.py
python experiments/direction_f_qwen/review.py                  # live collection
python experiments/direction_f_qwen/evaluate.py
python experiments/direction_f_dino/run.py prepare
python experiments/direction_f_dino/run.py review             # live collection
python experiments/direction_f_dino/run.py evaluate
python experiments/direction_f_dino/compare.py
python experiments/direction_f_six/experiment.py prepare
python experiments/direction_f_six/experiment.py review       # live collection
python experiments/direction_f_six/experiment.py evaluate
python experiments/direction_f_six/summarize.py
python experiments/direction_f_six/abnormal_side.py
```

For reference selection run select_references.py with --key-file in each of [part3_qwen](../experiments/part3_qwen) and [part3_qwen_validation](../experiments/part3_qwen_validation), then evaluate.py in that directory. The published picks and combination score arrays support replay. The spatial-bank experiment uses a downloadable visual encoder. The gateway capability probe, stored separately, does not supply these features.

```powershell
python experiments/qwen_spatial_bank/encoder/fetch_visual.py
python experiments/qwen_spatial_bank/encoder/check_encoder.py
python experiments/qwen_spatial_bank/run_bank.py dino
python experiments/qwen_spatial_bank/run_bank.py qwen
python experiments/qwen_spatial_bank/score_banks.py dino
python experiments/qwen_spatial_bank/score_banks.py qwen
python experiments/qwen_spatial_bank/score_banks.py summarize
python experiments/qwen_bank_alignment/check_taps.py
python experiments/qwen_bank_alignment/run_alignment.py
python experiments/qwen_bank_alignment/mask_mid12.py
python experiments/qwen_bank_alignment/score_alignment.py
python experiments/qwen_bank_alignment/score_alignment.py --summarize
```

For native tiles run pilot.py prepare, optimize.py, pilot.py test and summarize.py in [qwen_native_tiles](../experiments/qwen_native_tiles). The [follow-up](../experiments/qwen_skillopt_followup) provides experiment.py prepare and experiment.py offline plus the ceiling and earlier-gate analyses. A new two-round live run uses experiment.py run.

## Cross-product training and native-resolution controls

Train the two-fold DINO experiment first. Its historical training driver checks for an RTX 4060 CUDA device. Its manifest fixes the source/target split for the text and visual CLIP experiments; its checkpoints are also inputs to the native-resolution controls. Target comparisons use held-out products. Source training and validation have real defect labels and masks.

```powershell
python experiments/cross_category_study/run_dino_real.py --out outputs/part3/dino_real_4060
python experiments/clip_prompt_study/cache.py
python experiments/clip_prompt_study/run.py
python experiments/clip_prompt_study/report.py
python experiments/clip_visual/prepare.py --cache outputs/part3/clip_visual_frozen/prefix
python experiments/clip_visual/launch.py --out outputs/part3/clip_visual_frozen
python experiments/clip_visual/fixed180.py --out outputs/part3/clip_visual_frozen
python experiments/clip_visual/retest_selected.py outputs/part3/clip_visual_retest_selected
```

The cross-category directory also contains the checkpoint, resolution, small-defect and fryum controls. Use the archived [checkpoint audit](../results/part3/dino_real_checkpoint_audit), [resolution comparison](../results/part3/dino_real_resolution_control), [power sweep](../results/part3/d8_native_fryum_power_sweep) and [fryum readout](../results/part3/d8_native_fryum_readout) to check the resulting tables. Native continuation requires the B-fold D8-101 step-180 checkpoint and the fryum readout's source-score anchors. Generate the score anchors with the trained cross-product model before launching the two continuations:

```powershell
python experiments/cross_category_study/pilot_d8_localization.py
python experiments/cross_category_study/compare_d8_resolution.py
python experiments/cross_category_study/fryum_score_control.py
python experiments/cross_category_study/report_fryum_score_control.py
python experiments/cross_category_study/select_fryum_power.py
```

With those outputs in place:

```powershell
python experiments/native_d8_continuation/train.py --arm B
python experiments/native_d8_continuation/train.py --arm C
python experiments/native_d8_continuation/evaluate.py
0..8 | ForEach-Object { python experiments/native_kshot/run.py $_ }
python experiments/native_kshot/compare.py
```

The [published native continuation](../results/part3/native_d8_continuation/target) and [36 per-reference/shot records](../results/part3/native_kshot) preserve the completed held-out evaluations. Dataset images, model binaries, feature harvests, training checkpoints, local credentials and cluster-transfer archives are excluded. The results are from the original runs; the release checks cover code parsing, result replay and table reconciliation. Full GPU retraining and new hosted-model calls were not repeated for publication.
