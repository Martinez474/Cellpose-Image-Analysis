# Image-only detection of prominent cells

The user-facing workflow is **open a raw image → run detection → inspect cell
ROIs**. No foreground mask, label image, or ROI annotation is an inference input.
Manual annotations are development/training references only.

## Run in ImageJ

1. Open a 2D micrograph or crop in ImageJ.
2. Choose **Plugins → Compile and Run…** and select
   `src/Run_Prominent_Cells.java` from this checkout.
3. Wait for cell ROIs to appear in ROI Manager. Enable Show All and Labels.

To compare without the RBF prominence classifier, use **Plugins → Compile and
Run… → `src/Run_Unfiltered_Cells.java`** on the same image. This uses identical
preprocessing, Cellpose, DTECMA, and boundary generation, then retains every
valid proposal. It does not load the prominence profile or compute classifier
scores. The existing geometric validity and minimum-area checks still apply.
Expect more faint or unwanted cells; this option is for comparison.

ROI Manager preserves previous results. Save each set using **More → Save…**,
then clear the list before running the other option so the sets do not mix.
Each run also saves its own predictions and diagnostics in a separate directory.
The CLI equivalent is `--pipeline unfiltered`; batch inference supports it too.

This separate experimental entry point builds into `bin/prominent` and loads
its own project classes, so it works alongside previously compiled baseline
plugins without overwriting their `.class` files or requiring an ImageJ restart.
It needs a JDK (`javac` on PATH), ImageJ, and the existing project Python
environment. If automatic project detection fails, select the project folder
once. No mask chooser is displayed.

The current pixel plane is snapshotted internally, including unsaved crops and
edits. An active selection does not crop the submitted image. Original pixels,
ROIs, dimensions, and spatial calibration stay attached to the displayed image;
the detector adds prediction ROIs in pixel coordinates. Stacks must first be
reduced to one 2D plane. Existing ROI Manager entries are preserved, so display
one prediction/reference set at a time when comparing results.

Each run gets a separate `analysis_runs/cells-*` directory containing the input
snapshot, predictions, overlay, automatically generated foreground, preprocessing
output, and diagnostics. The directory is printed in ImageJ's log and result
message and is ignored by Git. The source image is not modified.

The updated `Run_AI_Detection.java` also supports this pipeline through its
method selector; `detectionPipeline` in `cellpose-config.json` controls that
selector's initial choice (`prominent` or `cellpose`). Already compiled versions
of the old entry point continue to run their old baseline behavior. Use the new
`Run_Prominent_Cells.java` entry point to avoid mixing old and new class versions.

## CLI and dependencies

The current project environment already contains the needed inference packages.
For a new environment install `requirements-prominent.txt` and an appropriate
PyTorch CPU/CUDA build as described in the main README. First use may download
the built-in Cellpose weights. The checked-in prominence profile is small; it
does not contain a copy of Cellpose's weights.

```bash
.venv/bin/python predict.py image.tif output.json --pipeline prominent --gpu
```

The existing CLI default remains `--pipeline cellpose` for baseline comparisons.
Batch inference accepts `--pipeline prominent` as well. Useful development
controls include `--prominence-profile`, `--prominence-threshold`, and
`--dtecma-config`. A higher prominence threshold selects fewer cells. Its score
is an uncalibrated ranking score, not a probability. `--cellprob-threshold`,
`--flow-threshold`, and `--min-size` control the Cellpose proposal stage; DTECMA's
minimum component area is separately recorded in its configuration.

## Automatic stages

1. Read the image and form a grayscale inference input. On these phase-contrast
   crops, this substantially improves the baseline's response compared with
   passing the green-tinted RGB image directly.
2. Detect a long bright horizontal scale bar near the lower image edge. When
   found, suppress its bright bar/text pixels by inpainting in the inference
   copy. The removed-pixel mask is saved for review. This heuristic is intended
   for the supplied micrographs; cells obscured by burned-in graphics remain
   inherently uncertain.
3. Run Cellpose to obtain automatic instance proposals.
4. Apply DTECMA per instance with the development contour tolerance of 2 pixels.
   Preserve Cellpose's boundaries when one ellipse explains an instance. When
   multiple ellipses are selected, partition its observed foreground by minimum
   normalized elliptical radius and export those boundaries. Already learned
   instance separations are not discarded by collapsing all labels to a union.
5. Rank proposals by local focus/contrast, color, and shape features using
   `configs/prominence_phase_v1.json`. The target is the user's **most prominent
   cells**, rather than every faint or partial cell visible in a micrograph.
6. Export the existing prediction JSON contract and import it as ImageJ ROIs.

Diagnostics record all proposal scores and geometry, intermediate foreground,
scale-bar suppression, solver status, thresholds, model/profile paths, and
`annotation_input: null`. An incomplete solver run reports failure rather than
silently importing a complete-looking partial result. Compatibility `confidence`
values in prediction JSON remain placeholders; diagnostic prominence scores are
also not calibrated probabilities.

## Initial end-to-end evidence

These runs supplied **only the raw image** during inference. The profile was
trained using the three provided annotated crops, so the following are
development/in-sample measurements, not independent test accuracy. Reference
and prediction ROIs were rasterized by ImageJ, with one-to-one IoU ≥ 0.5 matching.

| Sample | Manual prominent cells | Automatic output | Matched cells | Unmatched reference | Unmatched output |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 13 | 13 | 13 | 0 | 0 |
| 02 | 10 | 11 | 8 | 2 | 3 |
| 03 | 14 | 14 | 10 | 4 | 4 |

The equal count on sample 03 does **not** mean all 14 are correct: it contains
four unmatched detections and four unmatched reference cells. The workflow now
runs automatically from a raw image, but prominent-cell selection and boundaries
still need improvement. The earlier 37/37 result used manually supplied
foreground masks and must not be cited as raw-image performance.

The user confirmed that the three crops came from different originals. Grouped
cross-validation was used to select the prominence classifier; that classifier
selection score excludes uncertain training labels and is not an end-to-end
segmentation score. Fresh source images, more examples of prominent versus
blurred cells, and separately frozen testing are needed for further validation.

Detailed local outputs are in `../results/dtecma/raw_image_evaluation`. A headless
Java integration check also verified current-image snapshot dimensions with an
active ROI, the Java-to-Python image-only call, JSON loading, and ROI creation.

## Reproduce training

`tools/train_image_pipeline.py` takes a development CSV with `sample_id`,
`source_id`, `image_path`, and `rois_path`. All crops from the same original must
share `source_id`. Annotation ZIPs mark the prominent cells the user wants counted.
An optional `instances_path` NPZ column reuses cached automatic proposals during
development; inference never reads that manifest or those annotations.

```bash
.venv/bin/python tools/train_image_pipeline.py \
  --manifest development.csv \
  --output new_prominence_profile.json \
  --records prominence_training_audit.json --gpu
```

The trainer derives focus/contrast/shape features from automatic proposals,
labels relevance from manual ROI overlap, and fits a regularized RBF object
classifier. IoU ≥ 0.4 defines relevant training proposals, IoU ≤ 0.2 defines
irrelevant ones, and intermediate proposals are excluded from classifier fitting.
These training thresholds differ from the stricter final evaluation threshold.
It selects kernel width/regularization with leave-source-out classifier validation,
fits the final profile on development sources, and stores hashes/provenance and
selection results. The trainer requires at least three distinct source groups.
Its rounded OpenCV reference rasterization is documented in profile metadata;
final matching above uses ImageJ's rasterization.

The shipped profile is a pilot based on only 37 manually selected cells. Model
or preprocessing changes require new end-to-end evaluation and typically a new
profile. Do not tune on the images reserved for final testing.
