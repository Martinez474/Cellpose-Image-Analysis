# Plan: add DTECMA alongside the existing segmentation pipeline

Based on Tong Zou, Tianyu Pan, Michael Taylor, and Hal Stern, **Recognition of
overlapping elliptical objects in a binary image**, Pattern Analysis and
Applications 24, 1193–1206 (2021), DOI:
[10.1007/s10044-020-00951-z](https://doi.org/10.1007/s10044-020-00951-z). Repository inspected
December 1, 2026. The experimental core, standalone CLI, optional scratch/batch
splitter, comparison tool, and synthetic benchmark are now implemented on
`plan/dtecma-integration`. See [usage and initial evidence](dtecma_usage.md).
An experimental image-only Cellpose → DTECMA → prominence workflow and a separate
ImageJ entry point are also implemented; see [image-only usage](image_only_pipeline.md).
It has been evaluated on the three development crops, with documented misses
and unwanted detections. Broader real-data validation remains unfinished. The
roadmap below retains the intended design and validation criteria.

## Recommendation and scope

Implement the paper's Distance Transform-based Ellipse-Contour Matching
Algorithm (DTECMA) as a reusable **binary-mask-to-ellipses** module. Expose it
first as a standalone method, then as an optional replacement for the scratch
model's watershed splitting stage. Evaluate Cellpose integration afterward.

DTECMA does not train a neural network or segment raw intensity images itself.
It explains the boundary of a connected foreground region using a small set of
possibly overlapping ellipses. It is especially relevant to merged oval cells.
The inspected 500×500 micrograph has many approximately oval cells, touching
groups, bright cell interiors, and a scale bar: promising geometry, but a binary
mask must represent cell bodies rather than dark outline rings.

The first scientific question is: **given exactly the same foreground mask,
does DTECMA separate touching cells better than the existing watershed?**
This isolates splitting quality from foreground prediction quality.

## Existing code and concrete integration points

| Current component                                | Observed behavior                                                                                 | Planned use                                                               |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `predict.py::run_model`                          | Dispatches existing `.pt` model files to the scratch branch; otherwise calls Cellpose             | Add an explicit optional scratch splitter without changing the default    |
| `tools/simple_model.py::predict_binary_mask`     | Predicts at checkpoint resolution, thresholds, opens the mask, and resizes to original dimensions | Supply its mask directly to DTECMA                                        |
| `tools/simple_model.py::binary_mask_to_outlines` | Uses EDT seeds at `0.35 * global maximum distance`, watershed, and contour simplification         | Retain as the comparison baseline                                         |
| `predict.py::run_cellpose`                       | Gets instance labels from `model.eval`, immediately converts them to polygons                     | Preserve labels internally if a later Cellpose refinement mode needs them |
| `predict_ellipse.py`                             | Thresholds both polarities and fits one ellipse to each accepted external contour                 | Keep as the simple ellipse baseline; add a separate DTECMA CLI            |
| `predict.py::write_predictions`                  | Atomically writes `{"predictions": [...]}`                                                        | Reuse for DTECMA polygon output                                           |
| `src/Run_AI_DetectionEllipse.java`               | Launches `predict_ellipse.py`, imports ellipse JSON into ROI Manager                              | Add an explicit method choice after CLI validation                        |
| `src/JsonLoader.java`, `src/RoiCreator.java`     | Import independent polygon ROIs, including overlapping polygons                                   | Reuse the existing JSON boundary                                          |
| `tools/batch_predict.py`                         | Hardcodes `cpsam_v2`                                                                              | Add explicit model/method selection for reproducible comparisons          |
| `cellpose_finetune/source_manifest.tsv`          | Contains source-level train/validation/test membership and extracted instance masks               | Reuse source provenance after auditing labels                             |

Model choice needs to be recorded explicitly in experiments: `trained_model.txt`
can redirect default single-image inference, while batch inference currently
specifies `cpsam_v2` directly. The inspected `cellpose-config.json` also explicitly
selects `cpsam_v2`. Do not infer which model generated a result from its filename.

```mermaid
flowchart TD
    I[Micrograph] --> S[Scratch model binary mask]
    I --> T[Thresholded binary mask]
    S --> W[Existing watershed baseline]
    S --> D[DTECMA per connected component]
    T --> D
    D --> E[Overlapping ellipse polygons]
    E --> J[Existing prediction JSON]
    J --> R[Existing ImageJ ROI importer]
    I --> C[Cellpose instance masks: comparison baseline]
    C -. Later optional refinement of flagged instances .-> D
```

## Method to implement

### 1. Prepare connected foreground components

Accept a 2D binary array with known foreground polarity. Label connected
components, crop each with background padding, and retain its original-image
offset. Process independently to limit both memory and optimization size.

For raw-image mode, select one validated foreground polarity and use Otsu or
adaptive thresholding as a separate preprocessing choice. The paper's cell
experiments use a modified Bradley thresholding method, so Otsu is an adaptation,
not an exact reproduction. Inspect intermediate masks before tuning ellipses.

Exclude the scale bar/text using a documented image-space exclusion region
shared by every comparison method. Reject small noise, but avoid aggressive
opening/closing that removes necks between cells or joins separate cells.
Fill small interior artifacts cautiously: genuine holes between overlapping
objects carry contour information and must be preserved. Extract outer and
inner contour loops; the paper's figures include informative interior loops.
Flag image-border components as truncated rather than silently dropping them.

### 2. Generate candidate ellipses using compressed masks and EDT

For each axis ratio `sigma >= 1` and orientation `phi in [0, pi)`:

1. Compress the component along the hypothesized major-axis direction, with
   nearest-neighbor binary resampling and enough output padding.
2. Compute the Euclidean distance transform of the transformed foreground.
3. Find regional maxima on a smoothed EDT; collapse flat maxima deterministically.
4. Map maxima back to component coordinates using the full inverse affine
   transform, including translation. Read the radius from the original EDT at
   the selected maximum. Recover `b = radius`, `a = sigma * b`.
5. Store floating-point center, semiaxes, and major-axis angle; filter invalid or
   physically implausible sizes and deduplicate nearly identical hypotheses.

Proposed initial engineering grid: `sigma = 1..3` in steps of `0.25` and
orientation steps of `10 degrees`, evaluating the circular case once. These
steps are proposed defaults, not reported paper settings. The paper uses ratios
between 1 and 3 for synthetic truth; widen the search if reviewed real cells
require it. Check convergence against a finer grid before freezing settings.

**Resolve an apparent error in Equation 2.** The printed `T = S R S^-1` becomes
the identity when `phi = 0`, regardless of `sigma`, so it cannot implement the
stated directional compression in that case. For column-vector coordinates,
use a geometrically derived compression such as
`T = R(phi) diag(1/sigma, 1) R(phi)^T`, where `R` maps the x-axis to the major
axis. Verify inverse mapping and OpenCV's image-coordinate angle convention
on known isolated ellipses. Document this correction; do not claim a literal
port of the printed equation.

### 3. Prune by the paper's overlay method

Compute distance to the observed component contour. For every candidate,
sample distances along its ellipse perimeter and calculate the 30th, 50th,
and 70th percentiles. For each percentile separately, rasterize filled candidate
ellipses from worst score to best score onto an ID image. Retain candidates
whose IDs remain visible in any of the three images.

Use the union of the three survivor sets. Keep deterministic tie ordering and
record candidate counts before and after pruning. This is not ordinary IoU
nonmaximum suppression; replacing it with that would change the method.
The paper reports typical reductions from thousands of candidates to fewer
than a hundred; measure actual counts on these micrographs rather than assuming
the same reduction.

### 4. Divide observed contours at concave points

Implement the modified polygon approximation in Algorithm 1: test the maximum
deviation of all intermediate contour points from the current chord. Identify
concave vertices with an orientation-aware cross product/interior test, then
partition the original dense contour into arcs. Handle closed-loop wraparound
and holes explicitly. Do not substitute `cv2.approxPolyDP` without marking it
as an approximation and comparing the resulting splits.

Keep each original boundary pixel assigned once. A loop with no concave points
still supplies a segment; it must not produce an empty optimization problem.
Start validation around the paper's synthetic `dt = 1 pixel`, then tune at the
actual mask working resolution. Excessively small `dt` creates spurious
segments; large `dt` misses evidence for splitting.

### 5. Select ellipses using a mixed-integer program

For contour segment `i` and candidate `j`, compute
`d[i,j] = sum(distance(pixel, candidate j's boundary))` across its pixels.
Use rasterized ellipse boundary EDTs at first; compute and discard each
distance image after filling its cost column to bound memory. Retain the sum,
not the mean, to match the paper's objective.

Minimize:

```text
sum_i sum_j d[i,j] * x[i,j] + lambda * sum_j z[j]

sum_j x[i,j] = 1                  for every observed contour segment i
x[i,j] <= z[j]                   for every i,j
z[j] <= sum_i x[i,j]              for every candidate j
x[i,j], z[j] in {0,1}
```

Use `scipy.optimize.milp` with sparse constraints, explicit binary bounds,
per-component time limits, and recorded solver status/gap. The local environment
has SciPy 1.17.1 and imports `milp` successfully. See the
[SciPy MILP documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).

**Resolve an apparent error in Equation 10.** The printed
`0 <= sum_j x[i,j] <= 1` permits all assignments and selections to be zero,
which gives zero loss. Equality to one implements the prose requirement that
every segment belongs to exactly one ellipse and avoids this empty solution.
Check small cases against exhaustive subset enumeration.

Initialize the penalty using the paper's `lambda = sqrt(S) * lambda_star`,
starting near its synthetic `lambda_star = 0.5`. Define and record `S`: the
paper describes binary-image area, and component cropping/padding changes that
area. Use the unpadded component bounding-box image area consistently for the
initial port, explicitly recording that convention. Tune on validation data.
Do not claim scale invariance: summed distances and pixel counts also change
with resolution. Keep resolution fixed during tuning.

On timeout, retain only a verified feasible incumbent and mark it approximate.
If no feasible solution or candidates exist, return an explicit failure/review
status and use the configured baseline fallback. Never silently report a
fallback or time-limited result as an optimal DTECMA result.

### 6. Export geometry and optional instance masks separately

Export the selected full ellipses as polygons through `write_predictions`.
Canonical internal geometry uses `(cx, cy, a, b, phi)` with semiaxes and radians;
convert to integer polygon coordinates only at the JSON boundary and restore
the original-image offsets. Sample polygons sufficiently densely for the
largest ellipses and keep them within the image domain under a documented
border policy.

Full ellipses can overlap, and their areas can include inferred hidden cell
regions. They are useful for shape/count measurements but differ from visible
cell segmentation. Preserve geometry/overlap in a sidecar; a single integer
label image cannot encode multiple cells at one pixel.

If disjoint masks are required, add a separate conversion restricted to the
observed foreground. The paper's cell application uses equal algebraic-distance
boundaries between ellipse pairs; define the ellipse equation normalization,
multi-ellipse assignment, and tie handling explicitly. Evaluate these masks
separately from full ellipse reconstruction. Do not sum overlapping ellipse
areas when measuring foreground coverage.

## Implementation sequence and deliverables

| Stage                           | Files/work                                                                                                                                                  | Completion criterion                                                                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Freeze inputs and baselines  | Review existing source splits and annotation-derived labels; save current masks, watershed results, OpenCV ellipses, and explicit Cellpose model results    | Audited development/validation clumps and untouched source-level test set; identical masks saved for splitter comparisons                   |
| 2. Core geometry                | New `tools/dtecma.py`: transforms, candidate generation, overlay pruning, contour segmentation, costs, MILP, geometry export                                | Known ellipses survive generation/pruning; assignments cover all segments; small optimization cases match enumeration                       |
| 3. Standalone CLI               | New `predict_dtecma.py image output`, supporting `--mask`, validated threshold mode, parameters, and diagnostic output                                      | One micrograph produces aligned JSON, overlay, geometry, timing, and solver metadata without loading a neural model when a mask is supplied |
| 4. Scratch integration          | Add an optional `--splitter watershed\|dtecma` through `predict.py` and batch execution                                                                     | Both modes consume the same scratch mask and produce separately named results; existing default still works                                 |
| 5. Evaluation                   | New `tools/evaluate_dtecma.py`, synthetic generator/tests, validation sweep, failure gallery                                                                | Frozen configuration and paired source-level comparison report, including misses, merges, splits, and runtime                               |
| 6. ImageJ access                | Explicit method selection in `Run_AI_DetectionEllipse.java` or a separate entry point; pass configuration and distinct output paths; update README/diagrams | Original saved-image coordinates align, overlapping ROIs load, and errors/timeouts are visible                                              |
| 7. Optional Cellpose refinement | Preserve instance masks internally; apply DTECMA only to validated merge candidates                                                                         | Demonstrated gain on merged instances with acceptable false splitting on isolated cells                                                     |

Suggested callable core: `decompose_mask(binary_mask, config) -> result`, where
the result contains ellipses, component offsets, segment assignments, timing,
solver status, and failure flags. Keep neural inference and JSON writing outside
the core. Add explicit OpenCV/SciPy requirements and an evaluation dependency
for ARI; the existing dependency lists do not explicitly cover all these imports.

Refer to the usage guide for the implemented commands; some later-stage files
above are still proposed interfaces. Reuse `write_predictions`, polygon
normalization, and ROI export helpers where suitable. Confidence fields must not
be presented as calibrated probabilities: keep fit quality and solver diagnostics
in the sidecar.

## Validation and decision criteria

Use multi-cell source images/clumps, not only `cellpose_cell_crops`, whose masks
contain just one target cell. Keep every crop from a source image in its existing
split. Audit yellow-outline extraction: these are derived labels, not automatically
reliable ground truth. Review image pairing, missed outlines, annotation text,
and shared boundaries. If multiple images come from the same specimen/field,
group them before making any new split. Do not tune parameters on current test
images or use the scratch dataset's existing test split as a validation set.

1. **Geometry and optimization tests:** isolated circles/ellipses across angles,
   affine round trips and crop offsets, flat maxima, holes, no-concavity loops,
   empty masks, border objects, and timeouts. Verify the corrected constraints
   cannot return an empty fit for a nonempty valid problem.
2. **Synthetic reconstruction:** generate known unions of 2–9 ellipses, using
   the paper's semimajor axes 12.5–37.5 pixels, ratios 1–3, orientations
   0–180 degrees, and per-ellipse overlap below 60% as a reproduction-oriented
   set. Add isolated and harder/noisy cases separately. Record candidate recall
   before/after overlay pruning, count error, and contour ARI. Preserve true
   visible-boundary ownership; omit ambiguous intersection pixels consistently.
3. **Real-data splitter comparison:** run watershed and DTECMA on identical
   saved scratch masks. Also compare both on reviewed foreground masks to
   estimate how much error originates upstream. Score object precision/recall,
   merge/split counts, and absolute count error using a declared one-to-one
   instance matching rule. For disjoint output masks, add matched IoU/Dice.
4. **Whole-pipeline comparison:** compare explicit Cellpose models, the current
   OpenCV ellipse baseline, threshold+DTECMA, scratch+watershed, and
   scratch+DTECMA on the same source images and reviewed labels. This measures
   the combined effect of foreground segmentation and object separation.
5. **Cost and shape checks:** report per-image/per-component runtime, candidate
   counts, solver timeouts/fallbacks, and peak memory. Report ellipse axis/area
   bias on manually checked isolated cells, especially irregular and budding
   cells. Aggregate paired results by source image rather than treating adjacent
   crops or contour pixels as independent samples.

Contour ARI reproduces the paper's metric only where true contour ownership is
known; pixel-label ARI is a different metric. Union IoU alone can hide incorrect
cell counts, and the paper does not establish improvement over Cellpose.

Tune `dt`, `lambda_star`, candidate-grid resolution, and minimal preprocessing
on validation data only. Start with a small reviewed pilot spanning isolated,
touching, and dense clumps. Freeze the configuration before the final test.
Adopt DTECMA as the preferred splitter only if the paired comparison shows fewer
merges/count errors without an unacceptable increase in false splits, shape bias,
or runtime. Agree on numerical tolerances from pilot measurements before the
final test; no improvement is assumed in advance.

## Main limitations and first action

DTECMA depends on the foreground contour. It cannot restore cells omitted from
the mask, reliably infer completely hidden objects, or guarantee correct biology
from an ellipse fit. The scratch predictor currently resizes entire images to
256×256 before inference; fine necks/concavities lost there cannot be restored
by resizing masks up. If that dominates errors, consider native-resolution
tiling/probability handling as a separately evaluated upstream change.

Do not collapse all Cellpose instances into one foreground union by default:
that discards separations it has already learned. For a later hybrid, identify
suspected merged instances using validation-calibrated shape/size evidence,
process those locally, and retain isolated-instance controls to measure false
splitting. Introduce candidate gating only after evaluating the full method.

The paper states that its code was available but not published at publication
time (p. 1205); this plan assumes a documented Python reimplementation, not an
available drop-in package. Record deviations, especially Equations 2 and 10,
working scale, binary resampling, contour closure, and solver termination.

**Next validation action:** curate reviewed foreground clumps and instance labels
from development/validation sources. Use the implemented comparison tool to
separate foreground-model failures from ellipse-splitting failures, then tune
parameters on validation sources before assessing the frozen test set.
