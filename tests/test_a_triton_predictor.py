import types
import os
import unittest
from unittest import mock

import numpy as np
import torch
from ultralytics.models.yolo.detect.predict import DetectionPredictor

from utils.TritonDetectionPredictor import TritonDetectionPredictor
from utils.TritonHTTPTransport import TritonHTTPTransport


class TritonDetectionPredictorTest(unittest.TestCase):
    def test_http_backend_receives_compression_without_changing_model(self):
        client = mock.Mock()
        self.predictor.model = types.SimpleNamespace(
            triton=True, model=types.SimpleNamespace(triton_client=client))
        with mock.patch.object(DetectionPredictor, 'setup_model'), \
                mock.patch.dict(os.environ, {'TRITON_HTTP_COMPRESSION': 'gzip'}):
            self.predictor.setup_model('http://triton:8000/detector', verbose=False)
        self.assertIsInstance(self.predictor.model.model.triton_client, TritonHTTPTransport)
        self.predictor.model.model.triton_client.infer('detector')
        self.assertEqual(client.infer.call_args.kwargs['request_compression_algorithm'], 'gzip')

    def setUp(self):
        self.predictor = object.__new__(TritonDetectionPredictor)
        self.predictor.args = types.SimpleNamespace(conf=0.5, classes=[0], max_det=300)
        self.predictor.batch = (['image.jpg'],)
        self.predictor.model = types.SimpleNamespace(names={0: 'person', 2: 'car'})
        self.image = torch.zeros((1, 3, 512, 512))
        self.orig_images = [np.zeros((512, 512, 3), dtype=np.uint8)]

    def test_filters_end_to_end_detections(self):
        predictions = torch.tensor([[
            [10, 20, 30, 40, 0.9, 0],
            [50, 60, 70, 80, 0.4, 0],
            [90, 100, 110, 120, 0.8, 2],
        ]])

        results = self.predictor.postprocess(predictions, self.image, self.orig_images)

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].boxes), 1)
        self.assertEqual(results[0].names[int(results[0].boxes[0].cls)], 'person')
        self.assertAlmostEqual(float(results[0].boxes[0].conf), 0.9)
        self.assertEqual(results[0].boxes[0].xyxy.tolist(), [[10.0, 20.0, 30.0, 40.0]])

    def test_uses_standard_postprocessing_for_raw_outputs(self):
        predictions = torch.zeros((1, 84, 100))

        with mock.patch.object(DetectionPredictor, 'postprocess', return_value=['raw']) as postprocess:
            results = self.predictor.postprocess(predictions, self.image, self.orig_images)

        self.assertEqual(results, ['raw'])
        postprocess.assert_called_once_with(predictions, self.image, self.orig_images)

    def test_detects_uint8_input_from_triton_model_config(self):
        for formats, expected in ((['TYPE_UINT8'], True), (['TYPE_FP32'], False), ([], False)):
            with self.subTest(formats=formats):
                predictor = object.__new__(TritonDetectionPredictor)
                predictor.model = types.SimpleNamespace(triton=True, model=types.SimpleNamespace(
                    triton_client=mock.Mock(), input_formats=formats))
                with mock.patch.object(DetectionPredictor, 'setup_model'):
                    predictor.setup_model('http://triton:8000/yolo26_u8', verbose=False)
                self.assertIs(predictor.uint8_input, expected)

    def test_uint8_input_preprocessing_keeps_exact_pixel_values(self):
        bgr = np.random.default_rng(0).integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        self.predictor.uint8_input = True
        self.predictor.device = torch.device('cpu')
        self.predictor.pre_transform = lambda images: images

        tensor = self.predictor.preprocess([bgr])

        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tuple(tensor.shape), (1, 3, 6, 8))
        # Ultralytics' Triton client casts this array to the model's UINT8 input.
        sent = tensor.numpy().astype(np.uint8)
        np.testing.assert_array_equal(sent, bgr[..., ::-1].transpose(2, 0, 1)[None])

    def test_fp32_models_keep_standard_preprocessing(self):
        self.predictor.uint8_input = False
        with mock.patch.object(DetectionPredictor, 'preprocess', return_value='scaled') as preprocess:
            self.assertEqual(self.predictor.preprocess(['frame']), 'scaled')
        preprocess.assert_called_once_with(['frame'])


if __name__ == '__main__':
    unittest.main()