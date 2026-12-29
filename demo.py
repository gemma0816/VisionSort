"""Run synthetic benchmark or replay an aligned .npz frame."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from vision import Camera, instances, evaluate

CAM = Camera(420, 420, 160, 120)
CASES = ['Clean', 'Center hole', 'Reflection', 'Occlusion', 'Cone', 'Tilt', 'Narrow', 'No depth']


def scene(name, seed=0):
    y, x = np.indices((240, 320))
    r = np.hypot(x-160, y-120)
    mask = (abs(x-160) <= 5) & (abs(y-120) < 38) if name == 'Narrow' else r <= 64
    rgb = np.full((240, 320, 3), (38, 31, 24), np.uint8)
    rgb[mask] = (180, 137, 21)
    z = np.full(mask.shape, 830., float)
    z[mask] = 600 + np.random.default_rng(seed).normal(0, .25, mask.sum())
    if name == 'Center hole':
        z[r < 13] = np.nan
    if name == 'Reflection':
        z[mask & (abs(x-y-40) < 13)] = 1050
    if name == 'Occlusion':
        z[mask & (x < 165)] = 450
    if name == 'Cone':
        z[mask] = 530+r[mask]
    if name == 'Tilt':
        z[mask] = 600/(1-.45*(x[mask]-160)/420)
    if name == 'No depth':
        z[mask] = 0
    return rgb, z, 'cone' if name == 'Cone' else 'unknown'


def benchmark(out):
    tiles, rows = [], {}
    for name in CASES:
        bgr, z, kind = scene(name)
        _, mask = next(instances(bgr))
        a = evaluate(z, mask, CAM, kind)
        rows[name] = a
        bgr[mask & (~np.isfinite(z) | (z <= 0))] = (53, 48, 44)
        bgr[mask & (abs(z-600) > 100) & (z > 0)] = (60, 93, 203)
        if name in ('Tilt', 'Cone'):
            bgr[mask, 0] = np.clip(z[mask]-400, 0, 255)
            bgr[mask, 1] = np.clip((z[mask]-500)*1.5, 0, 255)
        cv2.drawMarker(bgr, (160, 120), (245, 245, 245), cv2.MARKER_CROSS, 14, 2)
        if a['valid']:
            cv2.circle(bgr, tuple(a['uv']), a['footprint_px'], (115, 255, 160), 2)
        for msg, y, color in [(name, 29, (245, 245, 245)),
                              (a['reason'], 221, (115, 255, 160) if a['valid'] else (107, 156, 255))]:
            cv2.putText(bgr, msg, (15, y), cv2.FONT_HERSHEY_SIMPLEX, .61, color, 1, cv2.LINE_AA)
        tiles.append(bgr)
    board = np.vstack([np.hstack(tiles[i:i+4]) for i in (0, 4)])
    if not cv2.imwrite(str(out/'benchmark.png'), board):
        raise OSError('Cannot save benchmark')
    return rows


def replay(path):
    with np.load(path, allow_pickle=False) as f:
        bgr, z = f['bgr'], f['depth_mm']
        cam = Camera(*f['intrinsics'])
        if bgr.shape != (*z.shape, 3) or bgr.dtype != np.uint8 or z.ndim != 2:
            raise ValueError('Expected aligned uint8 BGR and H x W depth')
        if 'masks' not in f:
            return [dict(evaluate(z, m, cam), color=color) for color, m in instances(bgr)]
        masks, kinds = f['masks'], f['kinds']
        if masks.shape != (len(kinds), *z.shape):
            raise ValueError('One mask required per class')
        return [evaluate(z, m, cam, str(k)) for m, k in zip(masks, kinds)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frame', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = replay(args.frame) if args.frame else benchmark(args.out)
    report = json.dumps(data, indent=2, allow_nan=False)
    (args.out/'results.json').write_text(report, encoding='utf-8')
    print(report)


