#!/usr/bin/env python3
"""Train a prominence profile from development images and manually selected ROIs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.dtecma import Config
from tools.image_pipeline import FEATURE_NAMES, prepare_image, proposals_from_instances


def fit_profile(records: list[dict], gamma: float, ridge: float) -> dict:
    usable = [row for row in records if row["label"] >= 0]
    x = np.asarray([row["features"] for row in usable], float)
    target = np.asarray([2*row["label"]-1 for row in usable], float)
    if len(set(target)) != 2:
        raise ValueError("Training needs prominent and non-prominent automatic proposals")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.
    x = (x-center)/scale
    kernel = np.exp(-gamma*cdist(x, x, "sqeuclidean"))
    intercept = float(target.mean())
    dual = np.linalg.solve(kernel+ridge*np.eye(len(x)), target-intercept)
    return dict(version=1, kind="rbf", feature_names=FEATURE_NAMES, center=center.tolist(),
                scale=scale.tolist(), centers=x.tolist(), dual=dual.tolist(),
                intercept=intercept, gamma=gamma, ridge=ridge, threshold=.5)


def decisions(profile: dict, records: list[dict]) -> np.ndarray:
    x = (np.asarray([row["features"] for row in records])-profile["center"])/profile["scale"]
    kernel = np.exp(-profile["gamma"]*cdist(x, profile["centers"], "sqeuclidean"))
    return kernel @ profile["dual"] + profile["intercept"]


def select_profile(records: list[dict]) -> tuple[dict, list[dict]]:
    groups = sorted(set(row["source_id"] for row in records))
    if len(groups) < 3:
        raise ValueError("Use at least three distinct source images for grouped model selection")
    trials = []
    for gamma in (.25/len(FEATURE_NAMES), .5/len(FEATURE_NAMES), 1./len(FEATURE_NAMES)):
        for ridge in (.01, .1, 1.):
            tp = fp = fn = 0
            folds = []
            for group in groups:
                train = [row for row in records if row["source_id"] != group]
                test = [row for row in records if row["source_id"] == group and row["label"] >= 0]
                profile = fit_profile(train, gamma, ridge)
                accepted = decisions(profile, test) >= 0
                positive = np.asarray([row["label"] == 1 for row in test])
                a, b, c = int((accepted & positive).sum()), int((accepted & ~positive).sum()), int((~accepted & positive).sum())
                folds.append(dict(source_id=group, tp=a, fp=b, fn=c))
                tp += a; fp += b; fn += c
            trials.append(dict(gamma=gamma, ridge=ridge, f1=2*tp/max(1, 2*tp+fp+fn), tp=tp, fp=fp, fn=fn, folds=folds))
    trials.sort(key=lambda row: (row["f1"], -row["fp"], -row["gamma"], row["ridge"]), reverse=True)
    best = trials[0]
    return fit_profile(records, best["gamma"], best["ridge"]), trials


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV: sample_id,source_id,image_path,rois_path; optional instances_path NPZ cache")
    parser.add_argument("--output", type=Path, required=True, help="New prominence JSON profile")
    parser.add_argument("--records", type=Path, required=True, help="New feature/label audit JSON")
    parser.add_argument("--model", default="cpsam_v2")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() or args.records.exists() or args.output.resolve() == args.records.resolve():
        parser.error("Use distinct new paths for output and records")
    from roifile import roiread
    with args.manifest.open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if not manifest or any(not row.get(key) for row in manifest for key in ("sample_id", "source_id", "image_path", "rois_path")):
        parser.error("Manifest needs sample_id, source_id, image_path and rois_path for each sample")
    if len({row["sample_id"] for row in manifest}) != len(manifest):
        parser.error("sample_id must be unique")
    def resolve(value):
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (args.manifest.resolve().parent/path).resolve()
    records, inputs, model = [], [], None
    config = Config(dt=2.)
    for row in manifest:
        image_path, archive = resolve(row["image_path"]), resolve(row["rois_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot read {image_path}")
        bgr, prepared, overlay, bars = prepare_image(image)
        if row.get("instances_path"):
            with np.load(resolve(row["instances_path"])) as cache:
                labels = cache["masks"]
        else:
            if model is None:
                from cellpose import models
                model = models.CellposeModel(gpu=args.gpu, pretrained_model=args.model)
            labels = model.eval(prepared, cellprob_threshold=0., flow_threshold=.4, min_size=15)[0]
        reference = []
        rois = roiread(archive)
        for roi in rois:
            mask = np.zeros(labels.shape, np.uint8)
            points = np.rint(roi.coordinates()).astype(np.int32)
            if not len(points) or np.any(points < 0) or np.any(points[:, 0] > labels.shape[1]) or np.any(points[:, 1] > labels.shape[0]):
                raise ValueError(f"Reference ROI outside image: {archive}")
            cv2.fillPoly(mask, [points], 1)
            reference.append(mask > 0)
        proposals, components = proposals_from_instances(bgr, labels, overlay, config)
        if not all(component["complete"] for component in components):
            raise ValueError(f"Incomplete DTECMA proposals for {row['sample_id']}")
        for proposal in proposals:
            mask = np.zeros(labels.shape, np.uint8)
            cv2.fillPoly(mask, [np.asarray(proposal.polygon, np.int32)], 1)
            iou = [np.count_nonzero((mask > 0) & ref)/np.count_nonzero((mask > 0) | ref) for ref in reference]
            best = float(max(iou))
            records.append(dict(sample_id=row["sample_id"], source_id=row["source_id"],
                                **asdict(proposal), best_reference_iou=best,
                                label=1 if best >= .4 else (0 if best <= .2 else -1)))
        inputs.append(dict(sample_id=row["sample_id"], source_id=row["source_id"],
                           image=image_path.name, rois=archive.name, model=args.model,
                           image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                           rois_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                           reference_count=len(reference), proposals=len(proposals), cached_instances=bool(row.get("instances_path"))))
        print(f"Prepared {row['sample_id']}: {len(reference)} reference ROIs, {len(proposals)} automatic proposals", flush=True)
    profile, trials = select_profile(records)
    profile.update(training=dict(inputs=inputs, config=asdict(config), target="user-selected prominent cells",
                                 positive_iou=.4, negative_iou=.2, intermediate="ignored during fitting",
                                 reference_rasterization="OpenCV rounded ROI polygons",
                                 classifier_model_selection=trials,
                                 caveat=f"{len(inputs)} development crops; grouped classifier validation is model selection, not a held-out end-to-end accuracy estimate"))
    for path, payload in ((args.output, profile), (args.records, records)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Saved {args.output}; best grouped classifier F1={trials[0]['f1']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
