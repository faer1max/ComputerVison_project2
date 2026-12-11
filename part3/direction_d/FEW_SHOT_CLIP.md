# Does zero-shot CLIP + k-shot DINO waste the shots?

Status: measurement + method options. The measurement is reproducible from the
saved Part 2 artefacts only (`part3/direction_d/fusion_gain_vs_shot.py`,
`fusion_gain_vs_shot.json`); no new inference was run and no threshold, map or
label was modified. Everything in Sections 3-5 is a proposal, not a result.

## 1. First, the accounting question

The k normal references are **not a budget that DINOv2 consumes**. The same k
images are available to both branches; nothing is spent by using them in DINO.
So "combining zero-shot CLIP with k-shot DINO and reporting few-shot numbers" is
not unfair, as long as the row says which question it answers:

* **Q1 - best detector at k references.** Every branch may use the references.
  A CLIP branch that ignores them is leaving information on the table, not
  stealing it.
* **Q2 - how much does a zero-shot text prior add to few-shot visual memory.**
  Here CLIP *must* stay zero-shot by construction; the k-dependence belongs to
  DINO alone. This is an ablation row, not a competing method.

Mixing the two into one table without saying which is which is the actual
mistake, and it is the one worth fixing in the report.

## 2. Measured: the marginal value of the zero-shot branch decays with k

Fixed 1:1 fusion of the two image scores. In the `z` variant each column is
standardised with mean/SD estimated on the **normal validation split only**, and
the operating threshold is the 5% quantile of the fused validation score. In the
`rank` variant each column is rank-normalised within its own split, which leaves
AUROC intact but makes the threshold non-transferable, so only AUROC is reported
for it. Nothing is tuned in either variant. AUROC is a per-category average over
the six required categories, then mean/SD over seeds 42/43/44; DINO uses the
project's existing nested reference selections.

Two normalisations of the two columns are reported, so the conclusion does not
depend on one choice. Both use fixed 1:1 weights.

| k | DINO | fused(map) z | gain z | fused(native) z | gain z | gain rank(map) | gain rank(native) | recall (DINO -> fused) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.9440 | 0.9620 | **+0.0180** | 0.9594 | +0.0155 | +0.0113 | +0.0138 | 0.788 -> 0.836 |
| 2 | 0.9473 | 0.9631 | +0.0158 | 0.9619 | +0.0146 | +0.0095 | +0.0135 | 0.782 -> 0.831 |
| 4 | 0.9579 | 0.9668 | +0.0089 | 0.9672 | +0.0093 | +0.0031 | +0.0066 | 0.815 -> 0.858 |
| 8 | 0.9665 | 0.9704 | **+0.0039** | 0.9714 | +0.0049 | **-0.0025** | +0.0011 | 0.852 -> 0.871 |

CLIP alone, zero-shot, for reference: map score 0.9026, native score 0.8913.
Test FPR at the fused validation threshold stays between 0.065 and 0.073 across
k, so the recall gain is not bought by a looser operating point.

The two normalisations agree on the decay (+0.018 -> +0.004, and +0.011 -> -0.003),
so the conclusion is not an artefact of the scaling rule. Fusion with CLIP's
*native* score is slightly stronger than with its map score from k = 4 upward.

Read it as a contribution curve rather than a ranking: the zero-shot branch buys
about two image-AUROC points at 1-2 shots and half a point at 8 shots. The
user's intuition is therefore half right - the shots are not wasted, but the
fusion as currently constructed only ever spends them on one branch, and the
CLIP side's contribution is flattening exactly where the extra references
should have helped it too.

## 3. Three roles a reference set can play for CLIP, and only two matter

This distinction decides which ideas are worth implementing:

| Role | Mechanism | Can change within-category ranking? |
| --- | --- | --- |
| R1 calibration | per-category location/scale from the k references, applied to the text score | **No.** A per-category affine map is monotone, so AUROC, AP and AUPRO are bit-identical; only the operating point and cross-category pooling move |
| R2 memory | reference patch bank in CLIP feature space; distance d(x) varies per patch | **Yes** |
| R3 adaptation | change the text anchors themselves using the references | **Yes** |

R1 is what "let CLIP use the shots" usually degenerates into, and it is why most
quick attempts show no AUROC change. Anything that is supposed to move the
number has to add a reference-dependent *function of the patch*, or change the
prompts.

## 4. Options, ordered by cost

### O1. Text-axis score normalised and gated by references (cheapest, R1 + a gate)

Keep the per-pixel score m(x) = cosine to the abnormal prompt minus cosine to the
normal prompt (the pre-softmax quantity that the current adapter throws away, see
`part3/direction_a/ANOMALYCLIP_SIGNALS.md` E5). The k references give the
distribution of m over *normal* patches, so the per-category score becomes
z = (m - mu_ref) / sigma_ref, and the threshold becomes a reference quantile.

Cost: a forward pass on the k references only. Honest expectation: within-category
AUROC unchanged (R1), but the *operating point* becomes category-adaptive and the
calibration gap between normal validation and test shrinks. Worth reporting as a
calibration result, never as an accuracy improvement.

### O2. Reference memory in CLIP space, with the text axis as a prior (R2, no gradients)

Build a normal patch bank from the k references using the same 448 geometry and
the same nested selections as DINO. Then combine two per-patch evidences that are
both genuinely reference-dependent:

* d(x): cosine distance from the test patch to the nearest reference patch;
* m(x): signed cosine margin along the normal->abnormal text axis.

Proposal: score(x) = d(x) * sigmoid(m(x) / tau), or a two-parameter gate fitted on
the reference side only. The text axis decides *whether* a far patch is an
anomaly or just a different but valid appearance; the references decide *how far*
it is from this category's normal. Both directions are testable:

* text-only (current CLIP), memory-only in CLIP space, and text+memory at matched
  k - the decisive 3x4 ablation table;
* a residual variant: remove the component along the normal text direction before
  computing d(x), so a global lighting shift (which moves the normal axis) does
  not masquerade as a defect.

Cost: CLIP patch features are already computed in the current adapter but not
saved; caching them is ~3 MB/image float32 (~4 GB per category for validation+test,
less with float16 or reference-only). No gradients, backbone frozen, so this stays
inside the Part 3 rule.

### O3. Reference-conditioned prompt tuning (R3, gradients on ~10^7 prompt parameters only)

AnomalyCLIP's learnable object is the prompt: 12 context tokens plus 8x4
layer-wise compound tokens. Fine-tune exactly those on the k references with a
normal-only, label-free objective - entropy/minimum-abnormal-mass over the
references, or a margin objective against synthetic defects generated from the
references (ties into Direction C). The backbone stays frozen and only the text
branch is optimised, so the cost is a handful of text forward passes per step.

This is the only option that changes the text anchors and can therefore change
what the text branch is sensitive to. Risks that must be pre-registered:

* entropy minimisation on normal-only data has a degenerate optimum (all p_abn -> 0);
  augment averaging plus a margin term against synthetic defects is the minimum
  safeguard;
* it is *target-category normal-only self-supervision*, not zero-shot. The report
  must move it out of the "no VisA gradient training" row and label it a small
  adapter, exactly as the course rule requires;
* with 1 shot the objective is very under-determined; expect O3 to be usable only
  at k >= 4, which would itself be a useful finding.

### O4. Do not adapt CLIP: report the contribution curve instead

Given the measured decay, a defensible Part 3 option is to keep CLIP zero-shot and
make the *curve* the contribution: fusion gain versus k, plus the per-defect-size
decomposition (the zero-shot branch is strongest exactly on the <0.2%-area bin
where the few-shot branches are weakest, see the direction A diagnostics). That is
a claim about where text priors substitute for references, and it needs no new
adaptation code.

## 5. Pre-registered comparison matrix

Rows, all at the shared 448 protocol, same split, same thresholds from normal
validation only, same nested references per k = 1/2/4/8, three seeds:

| # | Row | Uses k refs in CLIP? | Answers |
| --- | --- | --- | --- |
| a | AnomalyCLIP zero-shot | no | Q2 baseline |
| b | AnomalyCLIP + reference calibration (O1) | yes (calibration) | Q2 + calibration |
| c | CLIP-space memory only (O2 without text) | yes (memory) | how much of the gain is just memory |
| d | CLIP-space text + memory (O2) | yes (memory) | Q1 candidate |
| e | AnomalyCLIP with reference-tuned prompts (O3) | yes (adaptation) | Q1 candidate |
| f | DINOv2 k-shot | n/a | Q1 baseline |
| g | f = any of b/c/d/e at equal weight | mixed | fusion contribution curve |

Acceptance rules fixed before running: a row counts as an improvement only if
macro image AUROC **and** pixel AP rise over row (f) at the same k, while the
recall on the <0.2%-area defect bin does not fall and the normal-image pixel
false-alarm rate at the pre-calibrated threshold does not rise. Row (e) is never
reported in the same table as the zero-shot rows without the adapter label.

## 6. Fit against the GPU harvest already planned in this workspace

`part3/direction_a/HARVEST_PLAN.md` (written in a parallel session) plans one GPU
pass that dumps cosines for 8 layers x 3 input scales x 2 attention streams per
image, plus DINO distance grids and the text-anchor depth states, and evaluates
every variant afterwards on CPU. Checked against O1-O4, three of the four options
fit that cube and two do not:

| Option | Covered by the planned cube? | What is missing |
| --- | --- | --- |
| O1 reference calibration | **Yes** | nothing; per-layer, per-scale cosines to both anchors are enough to build margin maps and reference quantiles on CPU |
| O2 CLIP-space memory | **No** | the cube stores 2-d cosine projections plus patch norms, not patch vectors, so a reference-to-test distance in CLIP space cannot be reconstructed |
| O3 prompt tuning | **No, by construction** | the stored cosines are against the *original* text anchors, so a tuned anchor cannot be applied afterwards |
| O4 contribution curve | **Yes** | nothing |

Two additions close the gap, both cheap relative to the 1.7 GB budget:

* **S2b - CLIP-space reference distances.** With the payload already on the GPU
  host, for each category and each k in 1/2/4/8, run the same nearest-neighbour
  search as DINO but in CLIP V-V layer-24 space (and optionally per layer), and
  write `clip/dist/<cat>/<k>/<split>.npz` with the identical `(N, g*g)` float32
  schema as `dino/dist`. References are at most 8 images per category, so the
  extra cost is minutes and ~62 MB back, and it makes O2 fully CPU-evaluable.
* **A text-anchor hook for O3.** Either (a) tune the prompt on the GPU host and
  re-run the CLIP cube with the tuned anchors (~8 min and ~1.2 GB per variant), or
  (b) store layer-24 patch tokens at 448 only, which is ~1.5 MB/image fp16, about
  2 GB for the 1,284 images, and lets *any* anchor be applied on CPU later.
  Option (b) is the better trade if more than one tuning variant is expected.
  Note that the plan's "CLIP patch tokens would be ~1 TB" estimate only holds for
  the full 8-layer x 3-scale x 2-stream scope (~300 GB fp32, ~150 GB fp16); the
  layer-24/448 subset is three orders of magnitude smaller.

One further gap worth closing in the same pass, because it costs almost nothing
and it is the only route to signal E4: the cube stores cosines only against the
two *final* anchors. Adding **depth-matched cosines** (patch layer d against text
depth state d, d in {3,6,...,24}) at 448 in both streams costs about a quarter of
the 448 cube (~0.26 GB) and makes depth-matched image-text alignment evaluable on
CPU. That is currently impossible from either the cube or the saved Part 2 maps.

## 7. What is still unmeasured

* Whether O2's gate fitted on the reference side transfers to the test split at
  1-2 shots. The reference sets are tiny, and a two-parameter gate can be fitted
  to noise; this needs a leave-one-reference-out check before any k-shot number
  is believed.
* Whether CLIP patch features and the text axis are comparably scaled across the
  six categories once the posteriors are not saturated.
* Whether O3's degenerate optimum is avoidable at all with 4 references; the
  pinned clone ships no adaptation script, so this is new code.
## 8. Stage 2

The follow-up that turns Sections 3-5 into measurements is pre-registered in
`FUSION_D_STAGE2_PLAN.md`: three-level fusion (map / score / feature), four label-free
adaptive gates, a feature-group ablation that measures CLIP's marginal value against
DINO, and the defect-size test of the "text substitutes for references" claim.
