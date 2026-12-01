#!/usr/bin/env python3
"""Decompose binary foreground into ellipses and export ImageJ-compatible JSON."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from predict import write_predictions
from tools.dtecma import decompose_mask, load_config, write_diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mask", type=Path, help="Aligned binary cell-body mask; skips thresholding")
    parser.add_argument("--foreground", choices=("bright", "dark"), help="Required without --mask")
    parser.add_argument("--threshold", type=int, help="0..255; default is Otsu on an 8-bit image")
    parser.add_argument("--exclude", type=int, nargs=4, action="append", default=[],
                        metavar=("X", "Y", "WIDTH", "HEIGHT"), help="Ignore rectangle (repeatable)")
    parser.add_argument("--config", type=Path, help="JSON object containing tools.dtecma.Config fields")
    args = parser.parse_args(argv)
    if args.mask is None and args.foreground is None:
        parser.error("Supply --mask or explicitly choose --foreground bright/dark")
    if args.mask is not None and (args.foreground is not None or args.threshold is not None):
        parser.error("--mask cannot be combined with thresholding options")
    if args.threshold is not None and not 0 <= args.threshold <= 255:
        parser.error("--threshold must be between 0 and 255")
    image_path, output = args.image.expanduser().resolve(), args.output.expanduser().resolve()
    mask_path = args.mask.expanduser().resolve() if args.mask else None
    diagnostics = output.with_suffix(".diagnostics.json")
    mask_output, overlay_output = output.with_suffix(".mask.png"), output.with_suffix(".overlay.png")
    destinations = [output, diagnostics, mask_output, overlay_output]
    if len(set(destinations)) != len(destinations) or any(path in (image_path, mask_path) for path in destinations):
        parser.error("All output paths must differ from each other and from the inputs")
    try:
        config = load_config(args.config)
        if args.config and args.config.expanduser().resolve() in destinations:
            raise ValueError("Output paths must differ from the configuration path")
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim not in (2, 3):
            raise ValueError(f"Could not read a 2D image: {image_path}")
        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError("Only grayscale, BGR, or BGRA images are supported")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        threshold_used = None
        if mask_path:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None or mask.shape != gray.shape:
                raise ValueError("Mask must be a readable single-channel image aligned to the input")
        else:
            if gray.dtype != np.uint8:
                raise ValueError("Threshold mode requires an 8-bit image; supply a binary --mask for other images")
            polarity = cv2.THRESH_BINARY if args.foreground == "bright" else cv2.THRESH_BINARY_INV
            mode = polarity | (cv2.THRESH_OTSU if args.threshold is None else 0)
            threshold_used, mask = cv2.threshold(gray, args.threshold or 0, 255, mode)
        # Reject instance-label images before exclusions could accidentally hide invalid labels.
        if np.any(mask < 0) or not np.all(np.isfinite(mask)) or len(np.unique(mask[mask != 0])) > 1:
            raise ValueError("Supply a binary foreground mask, not an instance-label mask")
        mask = (mask > 0).astype(np.uint8) * 255
        for x, y, width, height in args.exclude:
            if x < 0 or y < 0 or width <= 0 or height <= 0 or x+width > mask.shape[1] or y+height > mask.shape[0]:
                raise ValueError("Exclusion rectangles must lie within the image and have positive size")
            mask[y:y+height, x:x+width] = 0
        result = decompose_mask(mask, config)
        # Normalize display only; fitting always uses the supplied/prepared mask.
        display = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        overlay = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        for ellipse in result.ellipses:
            cv2.polylines(overlay, [np.asarray(ellipse.polygon(mask.shape), np.int32)], True, (0, 0, 255), 1)
        output.parent.mkdir(parents=True, exist_ok=True)
        for path, array in ((mask_output, mask), (overlay_output, overlay)):
            if not cv2.imwrite(str(path), array):
                raise OSError(f"Could not write {path}")
        write_diagnostics(diagnostics, result, image=str(image_path), mask=str(mask_path) if mask_path else None,
                          foreground=args.foreground, threshold=threshold_used, exclusions=args.exclude)
        write_predictions(output, result.predictions())
    except (OSError, ValueError, cv2.error) as error:
        print(f"DTECMA failed: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(result.ellipses)} ellipses in {result.seconds:.2f}s to {output}")
    print(f"Diagnostics: {diagnostics}")
    incomplete = [c for c in result.components if c.status != "optimal"]
    for component in incomplete:
        print(f"Component {component.component}: {component.status}: {component.message}", file=sys.stderr)
    # Partial predictions are inspectable but must not be mistaken for a complete run.
    return 2 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
