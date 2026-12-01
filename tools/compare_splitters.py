#!/usr/bin/env python3
"""Run watershed and DTECMA on the same saved mask; no accuracy claim without labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predict import masks_to_predictions, write_predictions
from tools.dtecma import decompose_mask, load_config, write_diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output_dir", type=Path, help="Must be new or empty")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mask", type=Path)
    source.add_argument("--model", type=Path, help="Scratch-model checkpoint; model runs once")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        output = args.output_dir.expanduser().resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("Comparison output directory must be new or empty")
        config = load_config(args.config)
        image_path = args.image.expanduser().resolve()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read {image_path}")
        # Import the existing implementation unchanged, including its preprocessing.
        from tools.simple_model import binary_mask_to_outlines, predict_binary_mask

        if args.mask:
            mask = cv2.imread(str(args.mask.expanduser().resolve()), cv2.IMREAD_UNCHANGED)
        else:
            mask = predict_binary_mask(image_path, args.model.expanduser().resolve())
        if mask is None or mask.shape != image.shape[:2]:
            raise ValueError("Mask must be single-channel and aligned with the image")
        if not np.all(np.isfinite(mask)) or np.any(mask < 0) or len(np.unique(mask[mask != 0])) > 1:
            raise ValueError("Expected a binary mask, not instance labels")
        mask = (mask > 0).astype(np.uint8)*255
        result = decompose_mask(mask, config)
        started = time.monotonic()
        outlines = binary_mask_to_outlines(mask.copy(), minimum_area=config.min_area)
        watershed_seconds = time.monotonic() - started
        watershed = masks_to_predictions(mask, lambda unused: outlines)
        output.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output/'foreground.png'), mask):
            raise OSError("Could not save foreground mask")
        write_predictions(output/'watershed.json', watershed)
        write_predictions(output/'dtecma.json', result.predictions())
        write_diagnostics(output/'dtecma.diagnostics.json', result, image=str(image_path))
        for name, predictions in (("watershed", watershed), ("dtecma", result.predictions())):
            overlay = image.copy()
            for prediction in predictions:
                cv2.polylines(overlay, [np.asarray(prediction['polygon'], np.int32)], True, (0, 0, 255), 1)
            if not cv2.imwrite(str(output/f'{name}.overlay.png'), overlay):
                raise OSError(f"Could not save {name} overlay")
        summary = {
            "image": str(image_path),
            "mask": str(args.mask.expanduser().resolve()) if args.mask else None,
            "model": str(args.model.expanduser().resolve()) if args.model else None,
            "watershed": {"count": len(watershed), "seconds": watershed_seconds},
            "dtecma": {"count": len(result.ellipses), "seconds": result.seconds, "complete": result.complete},
            "note": "Both splitters received the saved foreground; watershed retains its existing internal morphological opening. Counts are not accuracy metrics without reviewed labels.",
        }
        (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(json.dumps(summary, indent=2))
        return 0 if result.complete else 2
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
