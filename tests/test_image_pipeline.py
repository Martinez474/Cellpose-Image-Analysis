import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from predict import PredictionError, run_model
from tools.dtecma import Config, Ellipse
from tools.image_pipeline import (
    FEATURE_NAMES, Proposal, apply_prominence, prepare_image,
    proposals_from_instances, run_image_pipeline,
)
from tools.train_image_pipeline import decisions, select_profile


def accepting_profile():
    return dict(version=1, kind="linear", feature_names=FEATURE_NAMES,
                center=[0.]*len(FEATURE_NAMES), scale=[1.]*len(FEATURE_NAMES),
                weights=[0.]*len(FEATURE_NAMES), intercept=10., threshold=.5)


class ImagePipelineTests(unittest.TestCase):
    def test_grayscale_preparation_suppresses_detected_scale_bar_and_preserves_input(self):
        image = np.full((160, 180, 3), 100, np.uint8)
        image[120:125, 30:150] = 255
        image[135:140, 40:45] = 255
        original = image.copy()
        bgr, prepared, mask, bars = prepare_image(image)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(prepared.shape, image.shape[:2])
        self.assertEqual(len(bars), 1)
        self.assertTrue(mask[122, 80])
        self.assertTrue(mask[137, 42])
        self.assertLess(int(prepared[122, 80]), 200)
        self.assertEqual(int(prepared[40, 40]), 100)

    def test_preparation_handles_high_bit_depth_without_inventing_scale_bars(self):
        image = np.full((35, 40), 4000, np.uint16)
        _, prepared, mask, bars = prepare_image(image)
        self.assertEqual(prepared.dtype, np.uint8)
        self.assertFalse(mask.any())
        self.assertEqual(bars, [])
        with self.assertRaises(ValueError):
            prepare_image(np.full((20, 30), np.nan))

    def test_raw_image_inference_never_loads_a_neighboring_annotation_mask(self):
        labels = np.zeros((90, 120), np.uint16)
        cv2.ellipse(labels, (32, 45), (20, 13), 20, 0, 360, 1, -1)
        cv2.ellipse(labels, (83, 45), (20, 13), 150, 0, 360, 2, -1)
        fake_model = Mock()
        fake_model.eval.return_value = (labels, [], None)
        cellpose = ModuleType("cellpose")
        constructor = Mock(return_value=fake_model)
        cellpose.models = SimpleNamespace(CellposeModel=constructor)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.full((90, 120, 3), 100, np.uint8)
            cv2.imwrite(str(root/"raw.png"), image)
            cv2.imwrite(str(root/"raw_mask.png"), np.full(labels.shape, 255, np.uint8))
            profile = root/"profile.json"
            profile.write_text(json.dumps(accepting_profile()))
            original_read = cv2.imread
            with patch.dict("sys.modules", {"cellpose": cellpose}), patch(
                    "tools.image_pipeline.cv2.imread", wraps=original_read) as reader:
                predictions, metadata, arrays = run_image_pipeline(root/"raw.png", "cpsam_v2", False,
                                                                    profile_path=profile)
            reader.assert_called_once_with(str(root/"raw.png"), cv2.IMREAD_UNCHANGED)
            self.assertEqual(len(predictions), 2)
            self.assertIsNone(metadata["annotation_input"])
            self.assertTrue(metadata["complete"])
            self.assertTrue(all(p["geometry"] == "cellpose_boundary" for p in metadata["proposals"]))
            self.assertEqual(fake_model.eval.call_args.args[0].ndim, 2)
            constructor.assert_called_once_with(gpu=False, pretrained_model="cpsam_v2")

    def test_unfiltered_bypasses_classifier_and_preserves_proposal_geometry(self):
        labels = np.zeros((90, 120), np.uint16)
        cv2.ellipse(labels, (32, 45), (20, 13), 20, 0, 360, 1, -1)
        cv2.ellipse(labels, (83, 45), (20, 13), 150, 0, 360, 2, -1)
        model = Mock()
        model.eval.return_value = (labels, [], None)
        cellpose = ModuleType("cellpose")
        cellpose.models = SimpleNamespace(CellposeModel=lambda **kwargs: model)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cv2.imwrite(str(root/"raw.png"), np.full((90, 120, 3), 100, np.uint8))
            profile = accepting_profile()
            profile["intercept"] = -10.
            (root/"reject.json").write_text(json.dumps(profile))
            with patch.dict("sys.modules", {"cellpose": cellpose}):
                filtered, reference, _ = run_image_pipeline(root/"raw.png", "cpsam_v2", False,
                                                           profile_path=root/"reject.json")
                with patch("tools.image_pipeline.apply_prominence", side_effect=AssertionError("Classifier called")):
                    predictions, metadata, _ = run_image_pipeline(root/"raw.png", "cpsam_v2", False,
                        profile_path=root/"nonexistent.json", filter_prominence=False)
                    dispatched = run_model(root/"raw.png", "cpsam_v2", False, 0, .4, 15, pipeline="unfiltered")
                with self.assertRaisesRegex(PredictionError, "Prominence options"):
                    run_model(root/"raw.png", "cpsam_v2", False, 0, .4, 15,
                              pipeline="unfiltered", prominence_threshold=.5)
            self.assertEqual(filtered, [])
            self.assertEqual(len(predictions), 2)
            self.assertEqual(predictions, dispatched)
            self.assertEqual([p["polygon"] for p in predictions], [p["polygon"] for p in reference["proposals"]])
            np.testing.assert_array_equal(model.eval.call_args_list[0].args[0], model.eval.call_args_list[1].args[0])
            self.assertFalse(metadata["prominence_filter"])
            self.assertIsNone(metadata["profile"])
            self.assertIsNone(metadata["prominence_threshold"])
            self.assertTrue(all(p["accepted"] and p["score"] is None for p in metadata["proposals"]))

    def test_incomplete_decomposition_reports_failure_with_diagnostics(self):
        labels = np.zeros((80, 80), np.uint16)
        cv2.ellipse(labels, (40, 40), (22, 13), 0, 0, 360, 1, -1)
        cellpose = ModuleType("cellpose")
        cellpose.models = SimpleNamespace(CellposeModel=lambda **unused: SimpleNamespace(eval=lambda *a, **k: (labels, [], None)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cv2.imwrite(str(root/"raw.png"), np.full((80, 80), 100, np.uint8))
            (root/"profile.json").write_text(json.dumps(accepting_profile()))
            (root/"config.json").write_text(json.dumps({"max_candidates": 1}))
            with patch.dict("sys.modules", {"cellpose": cellpose}):
                with self.assertRaisesRegex(PredictionError, "incomplete"):
                    run_model(root/"raw.png", "cpsam_v2", False, 0, .4, 15,
                              pipeline="prominent", prominence_profile=root/"profile.json",
                              dtecma_config=root/"config.json", diagnostics_path=root/"out.diagnostics.json")
            self.assertFalse(json.loads((root/"out.diagnostics.json").read_text())["complete"])

    def test_prominence_validation_and_threshold(self):
        proposal = Proposal(1, Ellipse(10, 10, 5, 4, 0), [0.]*len(FEATURE_NAMES),
                            [[5, 5], [15, 5], [15, 15]], "cellpose_boundary")
        profile = accepting_profile()
        profile["intercept"] = 0.
        apply_prominence([proposal], profile, .6)
        self.assertFalse(proposal.accepted)
        apply_prominence([proposal], profile, .4)
        self.assertTrue(proposal.accepted)
        with self.assertRaises(ValueError):
            apply_prominence([], profile, 1.1)
        profile["scale"][0] = 0
        with self.assertRaises(ValueError):
            apply_prominence([], profile)


class ProminenceTrainingTests(unittest.TestCase):
    def test_source_grouped_training_exports_replayable_rbf_model(self):
        records = []
        for group in range(3):
            for label in (0, 1):
                for variation in (-.05, .05):
                    records.append(dict(source_id=str(group), label=label,
                                        features=[(2*label-1)+variation+group*.01]*len(FEATURE_NAMES)))
        profile, trials = select_profile(records)
        self.assertEqual(len(trials[0]["folds"]), 3)
        self.assertEqual(trials[0]["f1"], 1.)
        values = decisions(profile, records)
        for row, value in zip(records, values):
            self.assertEqual(bool(value >= 0), bool(row["label"]))
        proposals = [Proposal(1, Ellipse(10, 10, 5, 4, 0), row["features"],
                              [[5, 5], [15, 5], [15, 15]], "cellpose_boundary") for row in records]
        apply_prominence(proposals, json.loads(json.dumps(profile)))
        self.assertEqual([p.accepted for p in proposals], [bool(row["label"]) for row in records])


if __name__ == "__main__":
    unittest.main()
