import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from predict import (
    DEFAULT_MODEL,
    PredictionError,
    masks_to_predictions,
    normalize_polygon,
    resolve_model,
    write_predictions,
    run_model,
)


class PredictTests(unittest.TestCase):
    def test_default_dispatch_still_runs_cellpose(self):
        with patch('predict.run_cellpose', return_value=[]) as cellpose:
            self.assertEqual(run_model(Path('image.tif'), 'cpsam_v2', False, 0, .4, 15), [])
        cellpose.assert_called_once_with(Path('image.tif'), 'cpsam_v2', False, 0, .4, 15)

    def test_dtecma_is_explicit_and_not_silently_applied_to_cellpose(self):
        with self.assertRaisesRegex(PredictionError, 'scratch .pt model'):
            run_model(Path('image.tif'), 'cpsam_v2', False, 0, .4, 15, splitter='dtecma')

    def test_scratch_dtecma_consumes_predicted_mask_and_writes_sidecar(self):
        from tests.test_dtecma import synthetic
        mask = synthetic((100, 120), [(45, 50, 25, 17, 0), (78, 50, 25, 17, 0)])
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)/'scratch.pt'
            model.touch()
            diagnostics = Path(directory)/'out.diagnostics.json'
            with patch('tools.simple_model.predict_binary_mask', return_value=mask), \
                    patch('tools.simple_model.binary_mask_to_outlines') as watershed:
                predictions = run_model(Path('image.png'), str(model), False, 0, .4, 15,
                                        splitter='dtecma', diagnostics_path=diagnostics)
            watershed.assert_not_called()
            self.assertEqual(len(predictions), 2)
            payload = json.loads(diagnostics.read_text())
            self.assertTrue(payload['complete'])
            self.assertEqual(payload['config']['min_area'], 15)

    def test_uses_builtin_model_when_no_trained_model_is_configured(self):
        self.assertEqual(resolve_model(None), DEFAULT_MODEL)

    def test_normalizes_points_and_removes_duplicate_closure(self):
        outline = np.array([[1, 2], [4, 2], [4, 8], [1, 2]])

        self.assertEqual(normalize_polygon(outline), [[1, 2], [4, 2], [4, 8]])

    def test_converts_outlines_to_java_json_contract(self):
        masks = np.array([[0, 1], [2, 2]], dtype=np.uint16)
        outlines = [
            np.array([[1, 2], [4, 2], [4, 8], [1, 8]]),
            np.array([[10, 11], [12, 11]]),
        ]

        predictions = masks_to_predictions(masks, lambda unused: outlines)

        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["label"], "Cell")
        self.assertEqual(predictions[0]["confidence"], 1.0)
        self.assertEqual(
            predictions[0]["polygon"], [[1, 2], [4, 2], [4, 8], [1, 8]]
        )

    def test_rejects_3d_masks(self):
        with self.assertRaisesRegex(PredictionError, "Only 2D images"):
            masks_to_predictions(np.zeros((2, 3, 4)), lambda unused: [])

    def test_writes_expected_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "predictions.json"
            predictions = [{
                "label": "Cell",
                "confidence": 1.0,
                "polygon": [[1, 2], [3, 4], [5, 6]],
            }]

            write_predictions(output, predictions)

            with output.open(encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"predictions": predictions})


if __name__ == "__main__":
    unittest.main()
