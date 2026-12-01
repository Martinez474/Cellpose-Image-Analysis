# Experimental DTECMA implementation

For the user-facing **raw image → prominent cell ROIs** workflow, use the
[image-only detector](image_only_pipeline.md). It creates its foreground
automatically. The mask-based commands below are development and comparison
tools; a manual mask is not required by the new ImageJ entry point.

DTECMA now runs as an independent binary-mask ellipse detector and an optional
scratch-model splitter. The default Cellpose and watershed paths retain their
existing behavior. This is a Python reimplementation of Zou et al. (2021), with
the equation corrections and adaptations documented in the
[implementation plan](dtecma_implementation_plan.md).

Run these commands from the project directory using Python 3.11 or newer.
For a standalone environment, install `requirements-dtecma.txt`; the core and
`predict_dtecma.py` do not require Cellpose or PyTorch. The scratch and watershed
comparison paths use the existing AI environment, including PyTorch and Pillow.

## Fit a saved binary mask

```bash
.venv/bin/python predict_dtecma.py image.png dtecma_predictions.json \
  --mask foreground.png
```

The mask must be aligned to the original image and contain zero background and
one nonzero foreground value (e.g., 1 or 255). Instance-label images are rejected.
Use cell bodies, not unfilled rings around bright interiors. Image size and
coordinates are preserved. No automatic hole filling or morphology is applied
by DTECMA: genuine gaps between overlapping objects are informative, while
annotation artifacts inside a cell can cause false splits.

Outputs next to the requested JSON:

- `dtecma_predictions.json`: existing ImageJ prediction/polygon schema.
- `dtecma_predictions.diagnostics.json`: full ellipse geometry, contour segments,
  candidate/segment assignments, parameters, timing, component bounds, border
  flags, solver termination and optimality gap.
- `dtecma_predictions.mask.png`: exact foreground submitted to the detector.
- `dtecma_predictions.overlay.png`: ellipse polygons over the input image.

The confidence field is a compatibility placeholder, not a probability. Full
ellipse ROIs can overlap; their areas include inferred hidden regions. The
detector does not yet export disjoint instance masks.

For a raw 8-bit image, explicitly select foreground polarity:

```bash
.venv/bin/python predict_dtecma.py image.png dtecma_predictions.json \
  --foreground dark --exclude 350 440 150 60
```

This uses Otsu thresholding unless `--threshold 120` is supplied. The exclusion
rectangle in this example is only appropriate for a 500×500 image whose scale
bar/text occupies that region; choose the rectangle for your own image. Inspect
the saved mask: thresholding the phase-contrast micrographs can select cell
outlines instead of cell bodies. This threshold mode does not implement the
paper's modified Bradley preprocessing.

## Configure and compare

Copy `dtecma-config.example.json` and pass it with `--config path.json` to the
standalone, comparison, or synthetic benchmark command. Omitted fields use
defaults. `dt` and `lambda_star` are initial development values, not calibrated
settings for these micrographs. Larger penalties favor fewer ellipses. Limits
on candidates and assignments report component failures rather than dropping
work silently. `time_limit` applies to each MILP, not to candidate generation or
the whole image. Border components are fitted with zero padding, flagged as
truncated, and exported with image-clipped polygon vertices.

Save one mask and run both splitters on it:

```bash
.venv/bin/python tools/compare_splitters.py image.png /tmp/splitter-comparison \
  --mask foreground.png
```

Or run the scratch model once to generate their common input:

```bash
.venv/bin/python tools/compare_splitters.py image.png /tmp/scratch-comparison \
  --model models/simple_scratch_model.pt
```

Comparison output directories must be new or empty. They receive the shared
foreground, each method's polygons and overlay, DTECMA diagnostics, and a count/
runtime summary. Watershed retains its existing internal opening operation;
the saved starting mask is identical. Counts alone do not establish accuracy.

## Optional scratch-model inference

```bash
.venv/bin/python predict.py image.png scratch_dtecma_predictions.json \
  --model models/simple_scratch_model.pt --splitter dtecma
```

This writes a diagnostic JSON sidecar as well. Without a DTECMA configuration,
`--min-size` sets its minimum component area, matching the scratch branch's
existing area control. When `--dtecma-config path.json` is provided, that file's
`min_area` (or the Config default of 40 if omitted) controls it instead.

Batch inference also accepts `--model`, `--splitter`, and `--dtecma-config`:

```bash
.venv/bin/python tools/batch_predict.py input_folder results_folder \
  --model models/simple_scratch_model.pt --splitter dtecma
```

DTECMA refinement of Cellpose instances is not implemented; requesting the
DTECMA splitter with a Cellpose model fails explicitly. No fallback to watershed
occurs. Incomplete scratch runs save diagnostics and report failure rather than
exporting a result as a successful complete prediction. Standalone/comparison
commands save inspectable partial results and return exit code 2 if any
component is approximate or failed (0 means all retained components were solved
optimally; 1 means an input/runtime error). Solver optimality refers to the
candidate/contour objective, not correctness of the detected cells.

The separately compiled `Run_Prominent_Cells.java` entry point now runs the
image-only pipeline and imports its ROIs. Previously compiled baseline classes
remain intact. The standalone JSON outputs below also use the polygon importer
contract.

## Synthetic checks and initial evidence

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python tools/benchmark_dtecma.py /tmp/dtecma-benchmark \
  --seed 7 --samples-per-count 2 --max-count 9
```

The benchmark creates connected clumps with known ellipses, per-ellipse overlap
below 60%, and the paper's nominal axis/ratio ranges. It saves every mask, truth
geometry, prediction, solver diagnostics, contour ARI, union IoU, count error,
and timing. ARI uses DTECMA's segment assignments and nearest true rasterized
boundary ownership, excluding tied nearest-boundary pixels. This custom smoke
generator and ownership convention are not the original paper's dataset.

The initial development run (seed 7, two samples each for 1–9 ellipses) recovered
the correct count in 16 of 18 cases. One six-ellipse case yielded four ellipses;
one seven-ellipse case yielded six. Every optimization completed. These small
development cases are not held-out evidence of real-image accuracy.
The [saved smoke report](dtecma_synthetic_smoke.json) records every case and its
configuration (OpenCV 5.0.0, SciPy 1.17.1, NumPy 2.4.6 in the local environment).

On one training-source micrograph,
`SSA D0.1 50x -12 22 min 1,19 Grain Pic.jpg`, two smoke checks exposed limitations:

| Input foreground | Watershed count | DTECMA count | Observation |
| --- | --- | --- | --- |
| Existing `models/simple_scratch_model.pt` | 1 | 2 | Model marked almost the entire 500×500 image foreground; no usable individual-cell boundaries |
| Existing annotation-derived mask, labels collapsed to foreground | 71 | 332 | Mask has 116 connected components and internal holes/artifacts; initial DTECMA settings over-split many regions |

These are failure observations, not a ranking of accuracy. The annotation-derived
mask is unreviewed and is not accepted as ground truth. Neither preprocessing nor
parameters were tuned to match its label count. The first run took approximately
8 seconds for DTECMA and the second 17 seconds on this machine. The next research
step is reviewed foreground/instance labels and validation-only parameter tuning;
the scratch model's foreground collapse also needs separate investigation.
