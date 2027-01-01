"""Processes a real video with the libraries of the image, without fakes for them.

The other tests replace OpenCV, so they can't see that a call is missing from
the OpenCV build in the image.
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = '''
import os, shutil, sys
sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
from ultralytics import YOLO

source, target = sys.argv[1:3]
writer = cv2.VideoWriter(source, cv2.VideoWriter.fourcc(*"mp4v"), 15, (320, 240))
assert writer.isOpened()
for index in range(30):
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(frame, (index * 5, 80), (index * 5 + 60, 200), (255, 255, 255), -1)
    writer.write(frame)
writer.release()

import object_classification_yolov8 as classifier
from utils.VariableClass import VariableClass


class Vault:
    def retrieve_media(self, **kwargs):
        shutil.copy(source, target)
        return None


class Broker:
    sent = []

    def process_data_events(self):
        pass

    def send_message(self, message):
        self.sent.append(message)


# Random weights: the run matters here, not what it detects.
model = YOLO("yolov8n.yaml")
message = {"payload": {"key": "video"}, "source": "vault"}
for _ in range(2):
    assert classifier.process_message(VariableClass(), model, Broker(), Vault(), dict(message)) is True
assert len(Broker.sent) == 2, Broker.sent
'''


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('cv2', 'torch', 'ultralytics')),
                     'needs the libraries of the image')
class RealVideoTest(unittest.TestCase):
    def test_a_recording_is_processed_without_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            target = os.path.join(directory, 'input.mp4')
            environment = dict(
                os.environ, MEDIA_SAVEPATH=target, TARGET_QUEUE_NAME='results', INFERENCE_BACKEND='local',
                VIDEO_DECODER='opencv', INFERENCE_IMAGE_SIZE='320', CLASSIFICATION_FPS='3', MAX_NUMBER_OF_PREDICTIONS='5',
                CLASSIFICATION_THRESHOLD='0.3', MIN_DETECTIONS='1', MIN_DISTANCE='0', MIN_STATIC_DISTANCE='0',
                ALLOWED_CLASSIFICATIONS='0, 2', TRACKER_CONFIG='bytetrack.yaml', TRACKER_REID_ENABLED='False',
                CREATE_RETURN_JSON='True', FIND_DOMINANT_COLORS='False', TIME_VERBOSE='True', LOGGING='True',
                PLOT='False', SAVE_VIDEO='False', YOLO_CONFIG_DIR=directory)
            result = subprocess.run(
                [sys.executable, '-c', SCRIPT, os.path.join(directory, 'source.mp4'), target],
                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
