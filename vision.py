"""VisionSort: aligned optical-axis depth in mm. No robot commands."""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0:
            raise ValueError("Invalid intrinsics")

    def rays(self, x, y):
        return np.column_stack(((x-self.cx)/self.fx, (y-self.cy)/self.fy, np.ones_like(x)))


@dataclass(frozen=True)
class Policy:
    radius_mm: float = 8
    margin_mm: float = 2
    near_mm: float = 200
    far_mm: float = 1500
    tolerance_mm: float = 1.5
    max_tilt_deg: float = 12
    min_coverage: float = 0.68

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or not (
            0 < self.near_mm < self.far_mm and self.radius_mm > 0 and self.margin_mm >= 0
            and self.tolerance_mm > 0 and 0 < self.min_coverage <= 1 and 0 <= self.max_tilt_deg < 90
        ):
            raise ValueError("Invalid suction policy")


def instances(bgr, min_area=150):
    """Classical instance segmentation for separated, saturated tabletop parts."""
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    for name, hue in [('red', (h < 10) | (h >= 170)), ('yellow', (h >= 10) & (h < 35)),
                      ('green', (h >= 35) & (h < 90)), ('blue', (h >= 90) & (h < 135))]:
        binary = (hue & (s > 90) & (v > 45)).astype('uint8')
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                yield name, labels == i


def fit_plane(points, tolerance):
    """Deterministic three-point RANSAC followed by orthogonal least squares."""
    rng = np.random.default_rng(42)
    sample = points[rng.choice(len(points), min(3000, len(points)), replace=False)]
    best = 0
    model = None
    for _ in range(96):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b-a, c-a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        d = n @ a
        score = np.count_nonzero(abs(sample @ n - d) <= tolerance)
        if score > best:
            best, model = score, (n, d)
    if model is None:
        return None
    n, d = model
    for _ in range(2):
        subset = points[abs(points @ n - d) <= tolerance]
        if len(subset) < 3:
            return None
        center = subset.mean(axis=0)
        _, spread, vt = np.linalg.svd(subset-center, full_matrices=False)
        if spread[1] < 1e-6:
            return None
        n = vt[-1] if vt[-1, 2] < 0 else -vt[-1]
        d = n @ center
    return n, d


def evaluate(depth, mask, camera, kind='unknown', policy=Policy()):
    """One binary instance in, one candidate or explicit rejection out."""
    mask = np.asarray(mask, bool)
    if mask.ndim != 2 or depth.shape != mask.shape:
        raise ValueError("Depth and mask must be aligned H x W arrays")
    result = dict(valid=False, kind=kind)

    def reject(reason):
        return dict(result, reason=reason)

    if not mask.any():
        return reject('empty')
    x, y, w, h = cv2.boundingRect(mask.astype('uint8'))
    raw = float(depth[y+h//2, x+w//2])
    result['center_mm'] = raw if np.isfinite(raw) and raw > 0 else None
    if kind.lower() in ('cone', 'conical'):
        return reject('cone_no_flat_top')
    if x == 0 or y == 0 or x+w == mask.shape[1] or y+h == mask.shape[0]:
        return reject('truncated')
    total = int(mask.sum())
    good = mask & np.isfinite(depth) & (depth >= policy.near_mm) & (depth <= policy.far_mm)
    if good.sum() < max(30, policy.min_coverage*total):
        return reject('missing_depth')
    z = depth[good].astype(float)
    median = np.median(z)
    result['median_mm'] = float(median)
    mad = np.median(abs(z-median))
    keep = abs(z-median) <= max(3*policy.tolerance_mm, 3.5*1.4826*mad)
    yy, xx = np.where(good)
    xx, yy = xx[keep], yy[keep]
    if len(xx) < max(30, policy.min_coverage*total):
        return reject('mixed_depth')
    points = camera.rays(xx, yy)*z[keep, None]
    model = fit_plane(points, policy.tolerance_mm)
    if model is None:
        return reject('degenerate')
    n, d = model
    error = abs(points @ n - d)
    inliers = error <= policy.tolerance_mm
    tilt = math.degrees(math.acos(np.clip(-n[2], 0, 1)))
    result.update(coverage=float(inliers.sum()/total), tilt_deg=tilt)
    if result['coverage'] < policy.min_coverage:
        return reject('nonplanar')
    if tilt > policy.max_tilt_deg:
        return reject('tilted')

    # A full disk must fit inside measured inliers. Never bridge missing pixels.
    support = np.zeros(mask.shape, 'uint8')
    support[yy[inliers], xx[inliers]] = 1
    dist = cv2.distanceTransform(support, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    v, u = np.unravel_index(dist.argmax(), dist.shape)
    radius = policy.radius_mm + policy.margin_mm
    ray = camera.rays(u, v)[0]
    denom = n @ ray
    if abs(denom) < 1e-8:
        return reject('projection')
    pos = ray*(d/denom)
    if not policy.near_mm <= pos[2] <= policy.far_mm or pos[2] <= radius:
        return reject('projection')
    # Perspective upper bound for a tilted disk, including off-axis points.
    required = radius*max(camera.fx, camera.fy)*np.linalg.norm(ray)/(pos[2]-radius)
    if dist[v, u] <= required + 0.71:
        return reject('insufficient_contact')
    return dict(result, valid=True, reason='candidate', uv=[int(u), int(v)],
                xyz_camera_mm=pos.tolist(), normal_camera=n.tolist(),
                footprint_px=math.ceil(required), clearance_px=float(dist[v, u]))

