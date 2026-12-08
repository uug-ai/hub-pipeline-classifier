from urllib.parse import urlparse

import numpy as np
import torch
from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import ops

from utils.TritonHTTPTransport import TritonHTTPTransport


class TritonDetectionPredictor(DetectionPredictor):
    """Post-process raw YOLO outputs and end-to-end Triton detections."""

    uint8_input = False

    def setup_model(self, model, verbose=True):
        super().setup_model(model, verbose=verbose)
        if not self.model.triton:
            return
        remote_model = self.model.model
        if urlparse(str(model)).scheme == 'http':
            remote_model.triton_client = TritonHTTPTransport(remote_model.triton_client)
        # Models such as yolo26_u8 take the raw 0..255 image as UINT8 (1.2 MB per
        # 640x640 frame instead of 4.9 MB as FP32) and scale it themselves.
        input_formats = getattr(remote_model, 'input_formats', None) or []
        self.uint8_input = bool(input_formats) and input_formats[0] == 'TYPE_UINT8'

    def preprocess(self, im):
        """Letterbox like Ultralytics, but keep 0..255 for UINT8-input models.

        Ultralytics' Triton client casts the input to the model's declared type
        and casts outputs back to the type it was given. Returning FP32 holding
        exact 0..255 integers makes the UINT8 cast lossless while the outputs
        stay FP32; dividing by 255 first would truncate every pixel to 0 or 1.
        """
        if not self.uint8_input or isinstance(im, torch.Tensor):
            return super().preprocess(im)
        im = np.stack(self.pre_transform(im))
        if im.shape[-1] == 3:
            im = im[..., ::-1]  # BGR to RGB
        im = np.ascontiguousarray(im.transpose((0, 3, 1, 2)))  # BHWC to BCHW
        return torch.from_numpy(im).to(self.device).float()

    def postprocess(self, preds, img, orig_imgs):
        prediction = preds[0] if isinstance(preds, (list, tuple)) else preds
        if prediction.ndim != 3 or prediction.shape[-1] != 6:
            return super().postprocess(preds, img, orig_imgs)

        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        class_filter = None
        if self.args.classes is not None:
            class_filter = torch.tensor(self.args.classes, device=prediction.device)

        results = []
        for index, detections in enumerate(prediction):
            detections = detections[detections[:, 4] >= self.args.conf]
            if class_filter is not None:
                detections = detections[(detections[:, 5:6] == class_filter).any(1)]
            detections = detections[:self.args.max_det].clone()

            orig_img = orig_imgs[index]
            detections[:, :4] = ops.scale_boxes(img.shape[2:], detections[:, :4], orig_img.shape)
            img_path = self.batch[0][index]
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=detections))

        return results