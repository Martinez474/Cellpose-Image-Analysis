#!/usr/bin/env python3
"""Reproducible synthetic clump benchmark; not a reproduction of the paper's dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predict import write_predictions
from tools.dtecma import Ellipse, _raster, decompose_mask, load_config, write_diagnostics


def adjusted_rand(truth: np.ndarray, predicted: np.ndarray) -> float:
    """ARI of two partitions, without a scikit-learn runtime dependency."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.shape != predicted.shape or truth.ndim != 1:
        raise ValueError("ARI expects equally sized label vectors")
    if len(truth) < 2:
        return 1.0
    _, x = np.unique(truth, return_inverse=True)
    _, y = np.unique(predicted, return_inverse=True)
    table = np.zeros((x.max()+1, y.max()+1), dtype=np.int64)
    np.add.at(table, (x, y), 1)
    def pairs(values):
        return float(np.sum(values*(values-1)/2))
    observed = pairs(table)
    row, column = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = row*column/(len(x)*(len(x)-1)/2)
    denominator = (row+column)/2 - expected
    return (observed-expected)/denominator if denominator else 1.0


def make_clump(rng: np.random.Generator, count: int, shape=(256, 256)) -> tuple[np.ndarray, list[Ellipse]]:
    ellipses, layers = [], []
    for _ in range(5000):
        a, ratio, phi = rng.uniform(12.5, 37.5), rng.uniform(1, 3), rng.uniform(0, math.pi)
        if ellipses:
            anchor = ellipses[int(rng.integers(len(ellipses)))]
            direction = rng.uniform(0, 2*math.pi)
            separation = rng.uniform(0.5, 1.2)*(anchor.a + a)
            cx, cy = anchor.cx + separation*math.cos(direction), anchor.cy + separation*math.sin(direction)
        else:
            cx, cy = shape[1]/2, shape[0]/2
        ellipse = Ellipse(cx, cy, a, a/ratio, phi)
        points = ellipse.points()
        if np.any(points < 3) or np.any(points[:, 0] >= shape[1]-3) or np.any(points[:, 1] >= shape[0]-3):
            continue
        trial = layers + [_raster(ellipse, shape, True).astype(bool)]
        stack = np.asarray(trial)
        multiplicity = stack.sum(axis=0)
        if any(np.count_nonzero(layer & (multiplicity > 1))/layer.sum() >= .6 for layer in trial):
            continue
        union = np.any(stack, axis=0).astype(np.uint8)
        if cv2.connectedComponents(union, connectivity=8)[0] != 2:
            continue
        ellipses.append(ellipse)
        layers = trial
        if len(ellipses) == count:
            return union*255, ellipses
    raise RuntimeError(f"Could not generate a connected {count}-ellipse clump within 5000 proposals")


def contour_ari(result, truth: list[Ellipse]) -> tuple[float | None, int]:
    if not result.complete:
        return None, 0
    distance = np.asarray([ndimage.distance_transform_edt(_raster(e, result.shape, False) == 0) for e in truth])
    true_labels, predicted_labels = [], []
    offset = 0
    for component in result.components:
        for segment, assignment in zip(component.contour_segments, component.assignments):
            points = np.asarray(segment)
            values = distance[:, points[:, 1], points[:, 0]]
            owner = np.argmin(values, axis=0)
            # Drop all pixels with tied nearest true boundaries (ambiguous intersections).
            keep = np.sum(np.isclose(values, values.min(axis=0), atol=1e-9, rtol=0), axis=0) == 1
            true_labels.extend(owner[keep].tolist())
            predicted_labels.extend([offset+assignment]*int(keep.sum()))
        offset += component.candidates
    if not true_labels:
        return None, 0
    return adjusted_rand(np.asarray(true_labels), np.asarray(predicted_labels)), len(true_labels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or empty directory")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples-per-count", type=int, default=2)
    parser.add_argument("--max-count", type=int, default=9)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    if args.samples_per_count < 1 or not 1 <= args.max_count <= 9:
        parser.error("Require positive samples-per-count and max-count between 1 and 9")
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Output directory must be new or empty")
    config = load_config(args.config)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for count in range(1, args.max_count+1):
        for sample in range(args.samples_per_count):
            mask, truth = make_clump(rng, count)
            name = f"ellipses_{count}_{sample:03d}"
            result = decompose_mask(mask, config)
            ari, points = contour_ari(result, truth)
            fitted = np.zeros(mask.shape, bool)
            for ellipse in result.ellipses:
                fitted |= _raster(ellipse, mask.shape, True).astype(bool)
            foreground = mask > 0
            iou = float(np.count_nonzero(fitted & foreground)/np.count_nonzero(fitted | foreground))
            row = dict(case=name, expected=count, detected=len(result.ellipses),
                       count_error=len(result.ellipses)-count, contour_ari=ari,
                       scored_contour_pixels=points, union_iou=iou, complete=result.complete,
                       seconds=result.seconds)
            rows.append(row)
            if not cv2.imwrite(str(output/f'{name}.mask.png'), mask):
                raise OSError("Could not save synthetic mask")
            write_predictions(output/f'{name}.json', result.predictions())
            write_diagnostics(output/f'{name}.diagnostics.json', result, truth=[asdict(e) for e in truth])
            print(f"{name}: count {row['detected']}/{count}, ARI {ari}, IoU {iou:.3f}", flush=True)
    summary = dict(seed=args.seed, config=asdict(config), cases=rows,
                   note="Synthetic development smoke benchmark; custom generator, corrected equations, component-bbox penalty area, ambiguous nearest-boundary ties excluded. Not the paper's dataset or a held-out accuracy estimate.")
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return 0 if all(row['complete'] for row in rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
