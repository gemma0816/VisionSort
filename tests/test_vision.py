import unittest
import tempfile
from pathlib import Path
import numpy as np
from demo import CAM, scene, replay, CASES
from vision import evaluate, instances, Policy


class VisionTest(unittest.TestCase):
    def test_scenes(self):
        reasons = ['candidate']*3 + ['mixed_depth', 'cone_no_flat_top', 'tilted',
                                    'insufficient_contact', 'missing_depth']
        for seed in range(5):
            for name, reason in zip(CASES, reasons):
                with self.subTest(name=name, seed=seed):
                    bgr, z, kind = scene(name, seed)
                    _, mask = next(instances(bgr))
                    a = evaluate(z, mask, CAM, kind)
                    self.assertEqual(a['reason'], reason)
                    if a['valid']:
                        u, v = a['uv']
                        y, x = np.indices(z.shape)
                        disk = np.hypot(x-u, y-v) <= a['footprint_px']
                        self.assertTrue(np.all(abs(z[disk]-600) < 1.5))
                        self.assertAlmostEqual(a['xyz_camera_mm'][2], 600, delta=.1)
                    else:
                        self.assertNotIn('uv', a)

    def test_unknown_cone(self):
        bgr, z, _ = scene('Cone')
        self.assertFalse(evaluate(z, next(instances(bgr))[1], CAM)['valid'])

    def test_two_instances(self):
        bgr, z, _ = scene('Clean')
        bgr[:, 155:165] = 0
        self.assertEqual(len(list(instances(bgr))), 2)

    def test_camera(self):
        np.testing.assert_allclose(CAM.rays(202, 141)*600, [[60, 30, 600]])

    def test_external_mask(self):
        bgr, z, _ = scene('Clean')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'frame.npz'
            np.savez(path, bgr=bgr, depth_mm=z, intrinsics=[420,420,160,120],
                     masks=[z < 700], kinds=['cone'])
            self.assertEqual(replay(path)[0]['reason'], 'cone_no_flat_top')

    def test_limits(self):
        bgr, z, _ = scene('Clean')
        with self.assertRaises(ValueError):
            evaluate(z, z[:-1], CAM)
        with self.assertRaises(ValueError):
            Policy(radius_mm=-1)
        self.assertFalse(evaluate(z, z < 700, CAM, policy=Policy(radius_mm=100))['valid'])
