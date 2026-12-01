import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from predict_dtecma import main
from tools.dtecma import (
    Config, Ellipse, compression, contour_segments, contours, decompose_mask,
    generate_candidates, overlay_prune, select_ellipses,
)


def synthetic(shape, ellipses):
    mask = np.zeros(shape, np.uint8)
    for x, y, a, b, angle in ellipses:
        cv2.ellipse(mask, (x, y), (a, b), angle, 0, 360, 255, -1)
    return mask


class GeometryTests(unittest.TestCase):
    def test_directional_compression_and_round_trip(self):
        for degrees in (0, 30, 90, 170):
            phi = math.radians(degrees)
            u, v = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
            matrix = compression(2.5, phi)
            np.testing.assert_allclose(matrix @ (25*u), 10*u, atol=1e-10)
            np.testing.assert_allclose(matrix @ (10*v), 10*v, atol=1e-10)
            points = np.array([[17, 4], [-2, 13]])
            np.testing.assert_allclose(np.linalg.solve(matrix, matrix @ points), points, atol=1e-10)

    def test_isolated_ellipse_geometry_survives_generation_and_overlay(self):
        mask = synthetic((100, 110), [(50, 45, 28, 14, 40)])
        pool = generate_candidates(mask, Config())
        retained = overlay_prune(mask, pool)
        def good(e):
            return (math.hypot(e.cx-50, e.cy-45) < 2 and abs(e.a-28) < 2
                    and abs(e.b-14) < 2 and abs(e.phi-math.radians(40)) < 0.05)
        self.assertTrue(any(good(e) for e in pool))
        self.assertTrue(any(good(e) for e in retained))
        self.assertLess(len(retained), len(pool))

    def test_holes_and_concavities_preserve_every_boundary_pixel_once(self):
        mask = synthetic((130, 140), [(48, 60, 30, 22, 0), (85, 60, 30, 22, 0)])
        cv2.circle(mask, (66, 60), 5, 0, -1)
        loops = contours(mask)
        segments = contour_segments(mask, 1)
        self.assertEqual(len(loops), 2)
        self.assertGreater(len(segments), 2)
        original = sorted(tuple(p) for loop in loops for p in loop.tolist())
        partition = sorted(tuple(p) for segment in segments for p in segment.tolist())
        self.assertEqual(original, partition)

    def test_translation_restores_global_coordinates_and_border_flag(self):
        mask = synthetic((130, 160), [(83, 76, 24, 12, 20)])
        result = decompose_mask(mask)
        self.assertTrue(result.complete)
        self.assertEqual(len(result.ellipses), 1)
        ellipse = result.ellipses[0]
        self.assertLess(math.hypot(ellipse.cx-83, ellipse.cy-76), 2)
        self.assertFalse(result.components[0].border)
        border = decompose_mask(synthetic((80, 80), [(0, 35, 24, 12, 0)]))
        self.assertTrue(border.components[0].border)
        for prediction in border.predictions():
            points = np.asarray(prediction['polygon'])
            self.assertTrue(np.all(points >= 0))
            self.assertTrue(np.all(points < 80))

    def test_rotated_touching_pair_is_two_objects(self):
        result = decompose_mask(synthetic((125, 130), [(45, 55, 27, 14, 30), (77, 67, 27, 14, 130)]))
        self.assertTrue(result.complete)
        self.assertEqual(len(result.ellipses), 2)
        for point in [(45, 55), (77, 67)]:
            self.assertLess(min(math.hypot(e.cx-point[0], e.cy-point[1]) for e in result.ellipses), 3)

    def test_empty_invalid_and_candidate_limit(self):
        self.assertEqual(decompose_mask(np.zeros((30, 40), np.uint8)).ellipses, [])
        for mask in (np.zeros((0, 3)), np.zeros((2, 3, 4)), np.array([[0, 1, 2]]), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                decompose_mask(mask)
        result = decompose_mask(synthetic((80, 80), [(40, 40, 20, 10, 0)]), Config(max_candidates=1))
        self.assertFalse(result.complete)
        self.assertEqual(result.components[0].status, 'failed')
        self.assertIn('Candidate limit', result.components[0].message)


class OptimizationTests(unittest.TestCase):
    def test_matches_exhaustive_nonempty_subset_search(self):
        rng = np.random.default_rng(18)
        for m, n, penalty in [(1, 3, 20), (4, 5, 2.5), (6, 4, 0)]:
            costs = rng.integers(0, 25, size=(m, n)).astype(float)
            best = min(costs[:, subset].min(axis=1).sum() + penalty*len(subset)
                       for size in range(1, n+1) for subset in itertools.combinations(range(n), size))
            result = select_ellipses(costs, penalty, 10)
            self.assertEqual(result['status'], 'optimal')
            self.assertAlmostEqual(result['objective'], best)
            self.assertEqual(len(result['assignments']), m)
            self.assertTrue(set(result['assignments']).issubset(result['selected']))

    def test_nonempty_input_cannot_select_empty_solution(self):
        result = select_ellipses(np.array([[100.0, 200.0]]), 10000, 10)
        self.assertEqual(result['selected'], [0])
        self.assertEqual(result['objective'], 10100)

    def test_timeout_incumbent_must_be_feasible_and_is_marked_approximate(self):
        from types import SimpleNamespace
        for bits, expected in [([1, 0, 1, 0], 'approximate'), ([0, 0, 0, 0], 'failed'),
                               ([0.5, 0.5, 1, 1], 'failed'), (None, 'failed')]:
            with patch('tools.dtecma.milp', return_value=SimpleNamespace(
                    x=np.array(bits) if bits is not None else None, status=1, message='time limit', mip_gap=0.2)):
                result = select_ellipses(np.array([[3., 6.]]), 1, 0.01)
            self.assertEqual(result['status'], expected)


class BenchmarkTests(unittest.TestCase):
    def test_ari_uses_partitions_and_corrects_for_chance(self):
        from tools.benchmark_dtecma import adjusted_rand
        np.testing.assert_allclose(adjusted_rand(np.array([0, 0, 1, 1]), np.array([7, 7, 3, 3])), 1)
        np.testing.assert_allclose(adjusted_rand(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])), -.5)
        np.testing.assert_allclose(adjusted_rand(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])), 0)

    def test_generator_preserves_connectedness_and_overlap_limit(self):
        from tools.benchmark_dtecma import make_clump
        from tools.dtecma import _raster
        mask, truth = make_clump(np.random.default_rng(3), 5)
        self.assertEqual(cv2.connectedComponents((mask > 0).astype(np.uint8))[0], 2)
        layers = np.array([_raster(e, mask.shape, True) > 0 for e in truth])
        for layer in layers:
            self.assertLess(np.count_nonzero(layer & (layers.sum(axis=0) > 1))/layer.sum(), .6)


class CliTests(unittest.TestCase):
    def test_mask_mode_exports_aligned_polygons_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = synthetic((100, 120), [(65, 47, 24, 13, 20)])
            cv2.imwrite(str(root/'image.png'), mask)
            cv2.imwrite(str(root/'mask.png'), mask)
            status = main([str(root/'image.png'), str(root/'out.json'), '--mask', str(root/'mask.png')])
            self.assertEqual(status, 0)
            payload = json.loads((root/'out.json').read_text())
            self.assertEqual(len(payload['predictions']), 1)
            diagnostics = json.loads((root/'out.diagnostics.json').read_text())
            self.assertTrue(diagnostics['complete'])
            self.assertEqual(diagnostics['shape'], [100, 120])
            np.testing.assert_array_equal(cv2.imread(str(root/'out.mask.png'), 0), mask)
            self.assertTrue((root/'out.overlay.png').is_file())

    def test_rejects_input_overwrite_and_misaligned_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cv2.imwrite(str(root/'image.png'), np.zeros((30, 40), np.uint8))
            cv2.imwrite(str(root/'mask.png'), np.zeros((20, 20), np.uint8))
            with self.assertRaises(SystemExit):
                main([str(root/'image.png'), str(root/'image.png'), '--mask', str(root/'mask.png')])
            self.assertEqual(main([str(root/'image.png'), str(root/'out.json'), '--mask', str(root/'mask.png')]), 1)


if __name__ == '__main__':
    unittest.main()
