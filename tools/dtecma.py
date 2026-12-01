"""Binary-mask ellipse decomposition after Zou et al. (2021).

Python reimplementation, with corrected directional compression (Eq. 2) and
mandatory contour assignment (Eq. 10). See docs/dtecma_implementation_plan.md.
No neural inference, image thresholding, or implicit baseline fallback occurs here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Config:
    min_area: float = 40.0
    min_semiaxis: float = 2.0
    max_ratio: float = 3.0
    ratio_step: float = 0.25
    angle_step: float = 10.0  # degrees
    smoothing: float = 1.0  # transformed EDT pixels
    dt: float = 1.0  # original contour pixels
    lambda_star: float = 0.5
    time_limit: float = 10.0  # seconds per component's MILP, not the whole pipeline
    max_candidates: int = 20000
    max_assignments: int = 250000  # bound MILP allocation before building constraints

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("DTECMA parameters must be finite")
        if self.min_area <= 0 or self.min_semiaxis <= 0:
            raise ValueError("Minimum area and semiaxis must be positive")
        if self.max_ratio < 1 or self.ratio_step <= 0 or not 0 < self.angle_step <= 180:
            raise ValueError("Require max_ratio >= 1, ratio_step > 0, 0 < angle_step <= 180")
        if self.smoothing < 0 or self.dt <= 0 or self.lambda_star < 0:
            raise ValueError("Require smoothing >= 0, dt > 0, lambda_star >= 0")
        if self.time_limit <= 0 or self.max_candidates < 1 or self.max_assignments < 1:
            raise ValueError("Time limit and candidate limit must be positive")


def load_config(path: Path | None) -> Config:
    if path is None:
        return Config()
    try:
        values = json.loads(path.expanduser().read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("DTECMA configuration must be a JSON object")
        return Config(**values)
    except TypeError as error:
        raise ValueError(f"Invalid DTECMA configuration: {error}") from error


def write_diagnostics(path: Path, result: Result, **provenance) -> None:
    payload = result.metadata()
    payload.update(provenance)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Ellipse:
    cx: float
    cy: float
    a: float  # major semiaxis, pixels
    b: float  # minor semiaxis, pixels
    phi: float  # major-axis radians in image coordinates (y increases downward)

    def points(self) -> np.ndarray:
        # Approximately one sample per perimeter pixel, including elongated ellipses.
        count = max(72, int(math.ceil(2 * math.pi * self.a)))
        t = np.arange(count) * (2 * math.pi / count)
        x, y = self.a * np.cos(t), self.b * np.sin(t)
        c, s = math.cos(self.phi), math.sin(self.phi)
        return np.column_stack((self.cx + c*x - s*y, self.cy + s*x + c*y))

    def shifted(self, x: float, y: float) -> Ellipse:
        return Ellipse(self.cx + x, self.cy + y, self.a, self.b, self.phi)

    def polygon(self, shape: tuple[int, int]) -> list[list[int]]:
        points = np.rint(self.points()).astype(int)
        points[:, 0] = np.clip(points[:, 0], 0, shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, shape[0] - 1)
        keep = np.any(points != np.roll(points, 1, axis=0), axis=1)
        return points[keep].tolist()


@dataclass
class ComponentResult:
    component: int
    bbox: tuple[int, int, int, int]
    border: bool
    status: str
    raw_candidates: int = 0
    candidates: int = 0
    segments: int = 0
    selected: list[int] = field(default_factory=list)
    assignments: list[int] = field(default_factory=list)
    ellipses: list[Ellipse] = field(default_factory=list)
    contour_segments: list[list[list[int]]] = field(default_factory=list)
    objective: float | None = None
    mip_gap: float | None = None
    message: str = ""
    seconds: float = 0.0


@dataclass
class Result:
    shape: tuple[int, int]
    config: Config
    components: list[ComponentResult]
    seconds: float

    @property
    def ellipses(self) -> list[Ellipse]:
        return [ellipse for component in self.components for ellipse in component.ellipses]

    @property
    def complete(self) -> bool:
        return all(component.status == "optimal" for component in self.components)

    def predictions(self) -> list[dict]:
        predictions = []
        for ellipse in self.ellipses:
            polygon = ellipse.polygon(self.shape)
            if len(polygon) >= 3:
                predictions.append({"label": "Ellipse", "confidence": 1.0, "polygon": polygon})
        return predictions

    def metadata(self) -> dict:
        payload = asdict(self)
        payload.update(
            method="dtecma", complete=self.complete,
            geometry="semiaxes in pixels; phi in radians, clockwise in image coordinates",
            confidence="Compatibility placeholder 1.0; not a probability or fit score",
            penalty_area="unpadded component bounding-box area",
            border_policy="fit with zero padding, flag truncated components, clip export vertices",
        )
        return payload


def compression(sigma: float, phi: float) -> np.ndarray:
    """Compress by sigma along phi; unlike printed Eq. 2, phi=0 still compresses."""
    c, s = math.cos(phi), math.sin(phi)
    rotation = np.array([[c, -s], [s, c]])
    return rotation @ np.diag([1.0 / sigma, 1.0]) @ rotation.T


def _warp(mask: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    corners = np.array([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]]) @ matrix.T
    lower, upper = np.floor(corners.min(axis=0)), np.ceil(corners.max(axis=0))
    translation = 2 - lower
    affine = np.column_stack((matrix, translation))
    size = tuple((upper - lower + 5).astype(int))
    return cv2.warpAffine(mask, affine, size, flags=cv2.INTER_NEAREST), translation


def generate_candidates(mask: np.ndarray, config: Config) -> list[Ellipse]:
    candidates: list[Ellipse] = []
    seen = set()
    ratios = np.unique(np.append(np.arange(1, config.max_ratio, config.ratio_step), config.max_ratio))
    for ratio in ratios:
        angles = [0.0] if ratio == 1 else np.deg2rad(np.arange(0, 180, config.angle_step))
        for phi in angles:
            matrix = compression(float(ratio), float(phi))
            warped, translation = _warp(mask, matrix)
            edt = ndimage.distance_transform_edt(warped)
            smoothed = ndimage.gaussian_filter(edt, config.smoothing) if config.smoothing else edt
            maxima = (smoothed == ndimage.maximum_filter(smoothed, size=3)) & (edt >= config.min_semiaxis)
            plateaus, _ = ndimage.label(maxima)
            for label, region in enumerate(ndimage.find_objects(plateaus), start=1):
                if region is None:
                    continue
                # Pick the plateau's strongest EDT value, with deterministic row-major ties.
                block = plateaus[region]
                values = np.where(block == label, edt[region], -1)
                yy, xx = np.unravel_index(np.argmax(values), values.shape)
                y, x = yy + region[0].start, xx + region[1].start
                center = np.linalg.solve(matrix, np.array([x, y]) - translation)
                b = float(edt[y, x])
                ellipse = Ellipse(float(center[0]), float(center[1]), float(ratio*b), b, float(phi))
                key = (round(ellipse.cx), round(ellipse.cy), round(ellipse.a), round(b), round(float(phi), 3))
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(ellipse)
                if len(candidates) > config.max_candidates:
                    raise ValueError(f"Candidate limit ({config.max_candidates}) exceeded")
    return candidates


def _raster(ellipse: Ellipse, shape: tuple[int, int], filled: bool) -> np.ndarray:
    image = np.zeros(shape, np.uint8)
    cv2.ellipse(
        image, (round(ellipse.cx*256), round(ellipse.cy*256)),
        (max(1, round(ellipse.a*256)), max(1, round(ellipse.b*256))),
        math.degrees(ellipse.phi), 0, 360, 1, -1 if filled else 1, shift=8,
    )
    return image


def contours(mask: np.ndarray) -> list[np.ndarray]:
    """Outer loops clockwise in image coordinates, holes counterclockwise."""
    loops, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    result = []
    for index, contour in enumerate(loops):
        if len(contour) < 3:
            continue
        outer = hierarchy[0, index, 3] == -1
        if (cv2.contourArea(contour, oriented=True) > 0) != outer:
            contour = contour[::-1]
        result.append(contour.reshape(-1, 2))
    return result


def overlay_prune(mask: np.ndarray, candidates: list[Ellipse]) -> list[Ellipse]:
    if not candidates:
        return []
    boundary = np.zeros(mask.shape, np.uint8)
    for loop in contours(mask):
        boundary[loop[:, 1], loop[:, 0]] = 1
    distance = ndimage.distance_transform_edt(boundary == 0)
    scores = []
    for ellipse in candidates:
        perimeter = _raster(ellipse, mask.shape, False).astype(bool)
        scores.append(np.percentile(distance[perimeter], [30, 50, 70]))
    scores = np.asarray(scores)
    surviving = set()
    for percentile in range(3):
        overlay = np.full(mask.shape, -1, np.int32)
        # Larger indices win exact score ties, consistently across platforms.
        order = sorted(range(len(candidates)), key=lambda j: -scores[j, percentile])
        for j in order:
            overlay[_raster(candidates[j], mask.shape, True) > 0] = j
        surviving.update(int(j) for j in np.unique(overlay) if j >= 0)
    return [candidates[j] for j in sorted(surviving)]


def polygon_vertices(loop: np.ndarray, dt: float) -> list[int]:
    """Modified moving-chord approximation (Algorithm 1), including closing arc."""
    points = np.vstack((loop, loop[0])).astype(float)
    vertices = [0]
    i, k = 0, 2
    while k < len(points):
        chord = points[k] - points[i]
        length = np.linalg.norm(chord)
        relative = points[i+1:k] - points[i]
        distances = (np.abs(relative[:, 0]*chord[1] - relative[:, 1]*chord[0]) / length
                     if length else np.linalg.norm(relative, axis=1))
        index = int(np.argmax(distances))
        if distances[index] > dt:
            i += index + 1
            vertices.append(i)
            k = i + 2
        else:
            k += 1
    return vertices


def contour_segments(mask: np.ndarray, dt: float) -> list[np.ndarray]:
    segments = []
    for loop in contours(mask):
        vertices = polygon_vertices(loop, dt)
        cuts = []
        for position, index in enumerate(vertices):
            previous, current, following = loop[vertices[position-1]], loop[index], loop[vertices[(position+1) % len(vertices)]]
            incoming, outgoing = current - previous, following - current
            cross = incoming[0]*outgoing[1] - incoming[1]*outgoing[0]
            if cross < 0:
                cuts.append(index)
        if len(cuts) < 2:
            segments.append(loop)
        else:
            for start, end in zip(cuts, cuts[1:] + cuts[:1]):
                segment = loop[start:end] if end > start else np.vstack((loop[start:], loop[:end]))
                if len(segment):
                    segments.append(segment)
    return segments


def segment_costs(segments: list[np.ndarray], candidates: list[Ellipse], shape: tuple[int, int]) -> np.ndarray:
    costs = np.empty((len(segments), len(candidates)))
    for j, ellipse in enumerate(candidates):
        distance = ndimage.distance_transform_edt(_raster(ellipse, shape, False) == 0)
        for i, segment in enumerate(segments):
            costs[i, j] = distance[segment[:, 1], segment[:, 0]].sum()
    return costs


def select_ellipses(costs: np.ndarray, penalty: float, time_limit: float) -> dict:
    """Solve exact-one segment assignment; validate any time-limited incumbent."""
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 2 or 0 in costs.shape or not np.all(np.isfinite(costs)) or np.any(costs < 0):
        raise ValueError("Costs must be a nonempty finite nonnegative matrix")
    if not math.isfinite(penalty) or penalty < 0 or not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Require finite penalty >= 0 and time_limit > 0")
    m, n = costs.shape
    # Variables: row-major x[i,j], followed by z[j].
    assignment = sparse.hstack((sparse.kron(sparse.eye(m), np.ones((1, n))), sparse.csr_matrix((m, n))))
    linkage = sparse.hstack((sparse.eye(m*n), -sparse.vstack([sparse.eye(n)] * m)))
    used = sparse.hstack((-sparse.hstack([sparse.eye(n)] * m), sparse.eye(n)))
    constraints = [
        LinearConstraint(assignment.tocsc(), 1, 1),
        LinearConstraint(linkage.tocsc(), -np.inf, 0),
        LinearConstraint(used.tocsc(), -np.inf, 0),
    ]
    result = milp(
        np.r_[costs.ravel(), np.full(n, penalty)],
        integrality=np.ones(m*n+n), bounds=Bounds(0, 1), constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    output = dict(status="failed", selected=[], assignments=[], objective=None,
                  mip_gap=None, message=str(result.message))
    if result.x is None or result.status not in (0, 1):
        return output
    if not np.all(np.isfinite(result.x)) or np.max(np.abs(result.x - np.rint(result.x))) > 1e-5:
        return output
    bits = np.rint(result.x).astype(int)
    x, z = bits[:m*n].reshape(m, n), bits[m*n:]
    if np.any((bits < 0) | (bits > 1)) or np.any(x.sum(axis=1) != 1) or np.any(x > z) or np.any(z > x.sum(axis=0)):
        return output
    gap = getattr(result, "mip_gap", None)
    output.update(
        status="optimal" if result.status == 0 else "approximate",
        selected=np.flatnonzero(z).tolist(), assignments=np.argmax(x, axis=1).tolist(),
        objective=float((costs*x).sum() + penalty*z.sum()),
        mip_gap=float(gap) if gap is not None and np.isfinite(gap) else None,
    )
    return output


def decompose_mask(mask: np.ndarray, config: Config | None = None) -> Result:
    config = config or Config()
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.all(np.isfinite(mask)):
        raise ValueError("Expected a nonempty finite 2D binary mask")
    if np.any(mask < 0) or len(np.unique(mask[mask != 0])) > 1:
        raise ValueError("Expected a binary foreground mask, not instance labels")
    started = time.monotonic()
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < config.min_area:
            continue
        tick = time.monotonic()
        component = ComponentResult(label, (x, y, width, height),
                                    x == 0 or y == 0 or x+width == mask.shape[1] or y+height == mask.shape[0], "failed")
        components.append(component)
        padding = 3
        local = np.pad((labels[y:y+height, x:x+width] == label).astype(np.uint8), padding)
        offset = (x-padding, y-padding)
        try:
            candidates = generate_candidates(local, config)
            component.raw_candidates = len(candidates)
            candidates = overlay_prune(local, candidates)
            component.candidates = len(candidates)
            segments = contour_segments(local, config.dt)
            component.segments = len(segments)
            component.contour_segments = [(segment + offset).tolist() for segment in segments]
            if not candidates or not segments:
                component.message = "No valid candidates or contour segments"
                continue
            if len(segments)*len(candidates) > config.max_assignments:
                component.message = f"Assignment limit ({config.max_assignments}) exceeded"
                continue
            costs = segment_costs(segments, candidates, local.shape)
            solution = select_ellipses(costs, math.sqrt(width*height)*config.lambda_star, config.time_limit)
            for key, value in solution.items():
                setattr(component, key, value)
            component.ellipses = [candidates[j].shifted(*offset) for j in component.selected]
        except ValueError as error:
            component.message = str(error)
        finally:
            component.seconds = time.monotonic() - tick
    return Result(tuple(mask.shape), config, components, time.monotonic() - started)
