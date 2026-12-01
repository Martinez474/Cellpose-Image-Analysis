"""Raw phase-contrast image -> Cellpose proposals -> DTECMA -> prominence filter.

Manual annotations are used by the separate trainer/evaluator, never by inference.
The prominence profile is a small supervised object classifier, distinct from Cellpose.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.special import expit
from scipy.spatial.distance import cdist

from tools.dtecma import Config, Ellipse, _raster, decompose_mask


PROFILE_PATH = Path(__file__).resolve().parents[1] / "configs" / "prominence_phase_v1.json"
FEATURE_NAMES = [
    "log_area", "axis_ratio", "visible_fraction", "support_iou",
    "core_intensity", "intensity_variation", "core_rim_contrast", "core_surround_contrast",
    "rim_gradient_mean", "rim_gradient_p90", "core_gradient_mean", "rim_laplacian_mean",
    "rim_laplacian_p90", "core_blue_green", "core_red_green", "overlay_fraction",
]


def prepare_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Grayscale inference and automatic suppression of a bright scale-bar overlay."""
    image = np.asarray(image)
    if image.ndim not in (2, 3) or not image.size or not np.all(np.isfinite(image)):
        raise ValueError("Expected a finite nonempty 2D grayscale/RGB image")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Expected grayscale, BGR, or BGRA pixels")
    if image.dtype != np.uint8:
        low, high = np.percentile(image, [1, 99])
        image = (np.clip((image.astype(float)-low)/max(float(high-low), 1), 0, 1)*255).astype(np.uint8)
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image.copy()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray >= 240).astype(np.uint8))
    h, w = gray.shape
    bars = [(int(x), int(y), int(bw), int(bh)) for x, y, bw, bh, area in stats[1:]
            if bw >= max(24, .3*w) and bw/max(1, bh) >= 6 and bh <= .1*h and y >= .5*h]
    overlay = np.zeros(gray.shape, np.uint8)
    if bars:
        lower = max(0, min(y for x, y, bw, bh in bars)-3)
        overlay[lower:] = (gray[lower:] >= 230).astype(np.uint8)*255
        overlay = cv2.dilate(overlay, np.ones((3, 3), np.uint8))
    prepared = cv2.inpaint(gray, overlay, 5, cv2.INPAINT_TELEA) if overlay.any() else gray.copy()
    return bgr, prepared, overlay, bars


def ellipse_features(image: np.ndarray, ellipse: Ellipse, support: np.ndarray,
                     overlay: np.ndarray) -> np.ndarray:
    """Local focus/contrast and shape evidence; no absolute crop coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    scale = max(float(np.std(gray)), 5.)
    median = float(np.median(gray))
    mask = _raster(ellipse, gray.shape, True).astype(bool)
    if not mask.any():
        raise ValueError("Ellipse lies outside the image")
    distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    core = distance >= max(1., .6*float(distance.max()))
    rim = mask & (distance <= 2)
    surround = ndimage.binary_dilation(mask, iterations=4) & ~mask
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gradient = cv2.magnitude(gx, gy)/scale
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))/scale
    def mean(values, selection):
        return float(np.mean(values[selection])) if selection.any() else 0.
    def p90(values, selection):
        return float(np.percentile(values[selection], 90)) if selection.any() else 0.
    core_mean = mean(gray, core)
    blue, green, red = (image[:, :, channel].astype(float) for channel in range(3))
    intersection = np.count_nonzero(mask & support)
    union = np.count_nonzero(mask | support)
    return np.array([
        np.log1p(np.count_nonzero(mask)), ellipse.b/ellipse.a,
        min(1., np.count_nonzero(mask)/(np.pi*ellipse.a*ellipse.b)), intersection/max(1, union),
        (core_mean-median)/scale, float(np.std(gray[mask]))/scale,
        (core_mean-mean(gray, rim))/scale, (core_mean-mean(gray, surround))/scale,
        mean(gradient, rim), p90(gradient, rim), mean(gradient, core),
        mean(laplacian, rim), p90(laplacian, rim), mean(blue-green, core)/scale,
        mean(red-green, core)/scale, float(np.mean(overlay[mask] > 0)),
    ], dtype=float)


@dataclass
class Proposal:
    instance: int
    ellipse: Ellipse
    features: list[float]
    polygon: list[list[int]]
    geometry: str
    score: float | None = None
    accepted: bool = False


def proposals_from_instances(image: np.ndarray, labels: np.ndarray, overlay: np.ndarray,
                             config: Config) -> tuple[list[Proposal], list[dict]]:
    if labels.ndim != 2 or labels.shape != image.shape[:2]:
        raise ValueError("Automatic instance mask dimensions differ from the image")
    proposals, components = [], []
    for label in np.unique(labels):
        if label <= 0:
            continue
        support = labels == label
        if np.count_nonzero(support) < config.min_area:
            continue
        result = decompose_mask(support.astype(np.uint8), config)
        components.append(dict(instance=int(label), complete=result.complete,
                               components=[asdict(component) for component in result.components]))
        ellipses = result.ellipses
        if not ellipses:
            continue
        # Preserve learned instance boundaries. Only partition a mask when DTECMA
        # finds multiple ellipses, rather than replacing every cell with an oval.
        partition = None
        if len(ellipses) > 1:
            yy, xx = np.indices(labels.shape)
            radii = []
            for ellipse in ellipses:
                dx, dy = xx-ellipse.cx, yy-ellipse.cy
                c, s = np.cos(ellipse.phi), np.sin(ellipse.phi)
                radii.append(((dx*c+dy*s)/ellipse.a)**2+((-dx*s+dy*c)/ellipse.b)**2)
            partition = np.argmin(radii, axis=0)
        for index, ellipse in enumerate(ellipses):
            part = support if partition is None else support & (partition == index)
            if np.count_nonzero(part) < config.min_area:
                continue
            outlines, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = max(outlines, key=cv2.contourArea)
            contour = cv2.approxPolyDP(contour, .002*cv2.arcLength(contour, True), True).reshape(-1, 2)
            if len(contour) < 3:
                continue
            features = ellipse_features(image, ellipse, part, overlay)
            proposals.append(Proposal(int(label), ellipse, features.tolist(), contour.tolist(),
                                      "cellpose_boundary" if partition is None else "dtecma_partition"))
    return proposals, components


def apply_prominence(proposals: list[Proposal], profile: dict, threshold: float | None = None) -> None:
    if profile.get("feature_names") != FEATURE_NAMES or profile.get("version") != 1:
        raise ValueError("Unsupported prominence model feature schema")
    center, scale = (np.asarray(profile[key], float) for key in ("center", "scale"))
    if any(array.shape != (len(FEATURE_NAMES),) for array in (center, scale)):
        raise ValueError("Invalid prominence model dimensions")
    if not all(np.all(np.isfinite(a)) for a in (center, scale)) or np.any(scale <= 0):
        raise ValueError("Invalid prominence model coefficients")
    cutoff = float(profile["threshold"] if threshold is None else threshold)
    intercept = float(profile["intercept"])
    if not np.isfinite(intercept) or not 0 <= cutoff <= 1:
        raise ValueError("Invalid prominence threshold/intercept")
    kind = profile.get("kind", "linear")
    if kind == "rbf":
        centers = np.asarray(profile["centers"], float)
        dual = np.asarray(profile["dual"], float)
        gamma = float(profile["gamma"])
        if (centers.ndim != 2 or centers.shape[1] != len(FEATURE_NAMES) or dual.shape != (len(centers),)
                or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(dual)) or not np.isfinite(gamma) or gamma <= 0):
            raise ValueError("Invalid RBF prominence coefficients")
    elif kind == "linear":
        weights = np.asarray(profile["weights"], float)
        if weights.shape != center.shape or not np.all(np.isfinite(weights)):
            raise ValueError("Invalid linear prominence coefficients")
    else:
        raise ValueError("Unsupported prominence model kind")
    for proposal in proposals:
        values = (np.asarray(proposal.features)-center)/scale
        decision = (np.exp(-gamma*cdist(values[None], centers, "sqeuclidean")) @ dual)[0] if kind == "rbf" else values @ weights
        proposal.score = float(expit(decision + intercept))
        proposal.accepted = proposal.score >= cutoff


def run_image_pipeline(image_path: Path, model_name: str, use_gpu: bool,
                       config: Config | None = None, profile_path: Path | None = None,
                       threshold: float | None = None, cellprob_threshold: float = 0.,
                       flow_threshold: float = .4, min_size: int = 15,
                       filter_prominence: bool = True) -> tuple[list[dict], dict, dict[str, np.ndarray]]:
    from cellpose import models

    started = time.monotonic()
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    bgr, prepared, overlay, bars = prepare_image(image)
    config = config or Config(dt=2.)
    profile = None
    if filter_prominence:
        profile_path = profile_path or PROFILE_PATH
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        try:
            apply_prominence([], profile, threshold)
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid prominence profile: {error}") from error
    model = models.CellposeModel(gpu=use_gpu, pretrained_model=model_name)
    labels = model.eval(prepared, cellprob_threshold=cellprob_threshold, flow_threshold=flow_threshold,
                        min_size=max(1, min_size))[0]
    proposals, components = proposals_from_instances(bgr, labels, overlay, config)
    if filter_prominence:
        apply_prominence(proposals, profile, threshold)
    else:
        for proposal in proposals:
            proposal.accepted = True
    predictions = []
    for proposal in proposals:
        if not proposal.accepted:
            continue
        polygon = proposal.polygon
        if len(polygon) >= 3:
            predictions.append(dict(label="Prominent cell" if filter_prominence else "Cell", confidence=1., polygon=polygon))
    metadata = dict(pipeline="image-cellpose-dtecma-prominence" if filter_prominence else "image-cellpose-dtecma", image=str(image_path),
                    prominence_filter=filter_prominence,
                    model=model_name, profile=str(profile_path) if filter_prominence else None, config=asdict(config),
                    shape=list(labels.shape), seconds=time.monotonic()-started,
                    automatic_cellpose_instances=int(len(np.unique(labels))-1),
                    cellprob_threshold=cellprob_threshold, flow_threshold=flow_threshold,
                    min_size=min_size,
                    proposals=[asdict(proposal) for proposal in proposals],
                    feature_names=FEATURE_NAMES, scale_bars=bars, components=components,
                    complete=all(component["complete"] for component in components),
                    confidence="JSON confidence is a placeholder; prominence scores are uncalibrated ranking scores",
                    prominence_threshold=float(profile["threshold"] if threshold is None else threshold) if filter_prominence else None,
                    annotation_input=None)
    return predictions, metadata, dict(prepared=prepared, foreground=(labels > 0).astype(np.uint8)*255,
                                      overlay_mask=overlay, original=bgr)


def diagnostic_artifacts(path: Path) -> dict[str, Path]:
    stem = path.name.removesuffix(".diagnostics.json")
    return {key: path.with_name(stem+suffix) for key, suffix in (
        ("prepared", ".prepared.png"), ("foreground", ".foreground.png"),
        ("overlay_mask", ".removed-overlay.png"), ("overlay", ".overlay.png"))}


def save_diagnostics(path: Path, predictions: list[dict], metadata: dict, arrays: dict) -> None:
    paths = diagnostic_artifacts(path)
    overlay = arrays["original"].copy()
    for number, prediction in enumerate(predictions, 1):
        points = np.asarray(prediction["polygon"], np.int32)
        cv2.polylines(overlay, [points], True, (0, 0, 255), 1)
        cv2.putText(overlay, str(number), tuple(np.rint(points.mean(axis=0)).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, .3, (255, 0, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, destination in paths.items():
        if not cv2.imwrite(str(destination), overlay if key == "overlay" else arrays[key]):
            raise OSError(f"Could not write {destination}")
    metadata = {**metadata, "artifacts": {key: str(value) for key, value in paths.items()},
                "accepted": len(predictions)}
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
