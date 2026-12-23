import importlib
import os
import sys
import types
import unittest
from unittest import mock

import yaml


class FakeAMQPError(Exception):
    pass


class FakeConnectionClosed(FakeAMQPError):
    pass


class FakeChannelClosed(FakeAMQPError):
    pass


class FakePika(types.SimpleNamespace):
    pass


class FakeURLParameters:
    def __init__(self, url):
        self.url = url
        self.heartbeat = None
        self.blocked_connection_timeout = None


class FakeChannel:
    def __init__(self, body=None):
        self.is_closed = False
        self.body = body
        self.declared = False
        self.published = []
        self.get_calls = []
        self.acked = []
        self.nacked = []

    def queue_declare(self, *args, **kwargs):
        self.declared = True

    def basic_get(self, *args, **kwargs):
        self.get_calls.append(kwargs)
        if self.body is None:
            return None, None, None
        return types.SimpleNamespace(delivery_tag=len(self.get_calls)), None, self.body

    def basic_ack(self, delivery_tag):
        self.acked.append(delivery_tag)

    def basic_nack(self, delivery_tag, requeue):
        self.nacked.append((delivery_tag, requeue))

    def basic_publish(self, **kwargs):
        self.published.append(kwargs)


class FakeBlockingConnection:
    instances = []

    def __init__(self, parameters):
        self.parameters = parameters
        self.is_open = True
        self.is_closed = False
        self.channels = []
        self.process_data_events_calls = 0
        FakeBlockingConnection.instances.append(self)

    def channel(self):
        channel = FakeChannel()
        self.channels.append(channel)
        return channel

    def process_data_events(self, time_limit=0):
        self.process_data_events_calls += 1

    def close(self):
        self.is_open = False
        self.is_closed = True


def install_fake_broker_dependencies():
    fake_pika = FakePika(
        URLParameters=FakeURLParameters,
        BlockingConnection=FakeBlockingConnection,
        exceptions=types.SimpleNamespace(
            AMQPError=FakeAMQPError,
            AMQPHeartbeatTimeout=FakeAMQPError,
            AMQPConnectionError=FakeAMQPError,
            ConnectionClosed=FakeConnectionClosed,
            ConnectionClosedByBroker=FakeConnectionClosed,
            ChannelClosed=FakeChannelClosed,
        ),
    )
    sys.modules['pika'] = fake_pika
    sys.modules['boto3'] = types.SimpleNamespace()
    sys.modules['confluent_kafka'] = types.SimpleNamespace(Producer=object, Consumer=object)


def import_broker_module():
    install_fake_broker_dependencies()
    sys.modules.pop('utils.message_brokers', None)
    FakeBlockingConnection.instances = []
    return importlib.import_module('utils.message_brokers')


class RabbitMQHardeningTest(unittest.TestCase):
    def test_connect_percent_encodes_credentials(self):
        message_brokers = import_broker_module()
        broker = message_brokers.RabbitMQ(
            queue_name='source',
            target_queue_name='target',
            exchange='',
            host='rabbitmq:5672',
            username='user@example.com',
            password='p@$$:word/with?reserved#chars',
        )

        self.assertEqual(
            broker.connection.parameters.url,
            'amqp://user%40example.com:p%40%24%24%3Aword%2Fwith%3Freserved%23chars@rabbitmq:5672/',
        )

    def test_receive_services_heartbeat_while_idle(self):
        message_brokers = import_broker_module()
        broker = message_brokers.RabbitMQ(
            queue_name='source',
            target_queue_name='target',
            exchange='',
            host='rabbitmq:5672',
            username='user',
            password='pass',
        )

        with mock.patch.object(message_brokers.time, 'sleep'):
            self.assertEqual(broker.receive_message(), [])

        self.assertGreaterEqual(broker.connection.process_data_events_calls, 3)

    def test_ensure_connection_reconnects_and_recreates_channels(self):
        message_brokers = import_broker_module()
        broker = message_brokers.RabbitMQ(
            queue_name='source',
            target_queue_name='target',
            exchange='',
            host='rabbitmq:5672',
            username='user',
            password='pass',
        )
        broker.connection.is_open = False
        broker.connection.is_closed = True

        with mock.patch('builtins.print'):
            broker.ensure_connection()

        self.assertEqual(len(FakeBlockingConnection.instances), 2)
        self.assertIsNotNone(broker.readChannel)
        self.assertIsNotNone(broker.publishChannel)


def make_broker(message_brokers, body=None):
    broker = message_brokers.RabbitMQ(
        queue_name='source', target_queue_name='target', exchange='',
        host='rabbitmq:5672', username='user', password='pass')
    broker.readChannel.body = body
    return broker


class RabbitMQAcknowledgementTest(unittest.TestCase):
    def test_message_is_acknowledged_only_after_ack_message(self):
        message_brokers = import_broker_module()
        broker = make_broker(message_brokers, b'{"payload": {"key": "video"}}')
        channel = broker.readChannel

        self.assertEqual(broker.receive_message(), {'payload': {'key': 'video'}})
        self.assertFalse(channel.get_calls[0]['auto_ack'])
        self.assertEqual(channel.acked, [])

        broker.ack_message()
        self.assertEqual(channel.acked, [1])
        self.assertIsNone(broker.pending_delivery)

    def test_requeue_message_returns_it_to_the_queue(self):
        message_brokers = import_broker_module()
        broker = make_broker(message_brokers, b'{"payload": {}}')
        channel = broker.readChannel

        broker.receive_message()
        broker.requeue_message()

        self.assertEqual(channel.nacked, [(1, True)])
        self.assertEqual(channel.acked, [])

    def test_settling_skips_a_delivery_tag_from_a_replaced_channel(self):
        message_brokers = import_broker_module()
        broker = make_broker(message_brokers, b'{"payload": {}}')
        old_channel = broker.readChannel
        broker.receive_message()
        broker.readChannel = FakeChannel()

        with mock.patch('builtins.print'):
            broker.ack_message()

        self.assertEqual(old_channel.acked, [])
        self.assertEqual(broker.readChannel.acked, [])
        self.assertIsNone(broker.pending_delivery)

    def test_invalid_json_is_dropped_instead_of_requeued(self):
        message_brokers = import_broker_module()
        broker = make_broker(message_brokers, b'not json')
        channel = broker.readChannel

        with mock.patch('builtins.print'):
            self.assertEqual(broker.receive_message(), [])

        self.assertEqual(channel.acked, [1])
        self.assertEqual(channel.nacked, [])

    def test_unsettled_message_is_requeued_before_the_next_receive(self):
        message_brokers = import_broker_module()
        broker = make_broker(message_brokers, b'{"payload": {}}')
        channel = broker.readChannel

        broker.receive_message()
        with mock.patch('builtins.print'):
            broker.receive_message()

        self.assertEqual(channel.nacked, [(1, True)])
        self.assertEqual(broker.pending_delivery, (channel, 2))


class FakeFrame:
    def copy(self):
        return self


class FakeVideoCapture:
    def __init__(self, fps, frame_count):
        self.fps = fps
        self.frame_count = frame_count
        self.released = False
        self.grab_count = 0
        self.retrieve_count = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == 5:
            return self.fps
        if prop == 7:
            return self.frame_count
        if prop in (3, 4):
            return 640
        return 0

    def grab(self):
        if self.grab_count >= self.frame_count:
            return False
        self.grab_count += 1
        return True

    def retrieve(self):
        if self.grab_count == 0 or self.grab_count > self.frame_count:
            return False, None
        self.retrieve_count += 1
        return True, FakeFrame()

    def release(self):
        self.released = True


class FakeVideoWriter:
    instances = []

    def __init__(self, *args, **kwargs):
        self.released = False
        self.frames = []
        FakeVideoWriter.instances.append(self)

    @staticmethod
    def fourcc(*args):
        return 0

    def write(self, frame):
        self.frames.append(frame)

    def release(self):
        self.released = True


class FakeReturnJSON:
    def __init__(self):
        self.return_object = {'operation': 'classify', 'data': {}}

    def add_detected_object(self, classification_object):
        pass

    def save_returnjson(self, path):
        pass


class FakeRabbitMQ:
    def __init__(self):
        self.process_data_events_calls = 0
        self.sent = []
        self.acked = 0
        self.requeued = 0

    def ack_message(self):
        self.acked += 1

    def requeue_message(self):
        self.requeued += 1

    def process_data_events(self):
        self.process_data_events_calls += 1

    def receive_message(self):
        return {'payload': {'key': 'video'}, 'source': 'vault'}

    def send_message(self, message):
        self.sent.append(message)


class FakeVault:
    def retrieve_media(self, **kwargs):
        return None


class FakeVar:
    LOGGING = False
    TIME_VERBOSE = False
    MODEL_NAME = 'fake.pt'
    INFERENCE_BACKEND = 'local'
    TRITON_MODEL_URL = 'http://triton:8000/fake_model'
    TRITON_MODEL_TASK = 'detect'
    TRITON_DATA_CONFIG = 'coco.yaml'
    INFERENCE_IMAGE_SIZE = 512
    TRACKER_CONFIG = 'bytetrack.yaml'
    TRACKER_REID_ENABLED = False
    TRACKER_REID_BACKEND = 'local'
    TRACKER_REID_MODEL = 'yolo11n-cls.pt'
    TRACKER_PROXIMITY_THRESH = 0.5
    TRACKER_APPEARANCE_THRESH = 0.8
    TRACKER_BUFFER = 30
    TRACKER_GMC_METHOD = 'none'
    VIDEO_DECODER = 'opencv'
    CPU_THREADS = 1
    QUEUE_NAME = 'source'
    QUEUE_EXCHANGE = ''
    QUEUE_HOST = 'rabbitmq:5672'
    QUEUE_USERNAME = 'user'
    QUEUE_PASSWORD = 'pass'
    STORAGE_URI = 'storage-uri'
    STORAGE_ACCESS_KEY = 'access-key'
    STORAGE_SECRET_KEY = 'secret-key'
    SIGNED_URLS = 'external'
    MEDIA_SAVEPATH = '/tmp/input.mp4'
    SAVE_VIDEO = False
    OUTPUT_MEDIA_SAVEPATH = '/tmp/output.mp4'
    CLASSIFICATION_FPS = 3
    FIND_DOMINANT_COLORS = False
    MIN_CLUSTERS = 3
    MAX_CLUSTERS = 3
    CREATE_BBOX_FRAME = False
    PLOT = False
    MAX_NUMBER_OF_PREDICTIONS = 1
    CLASSIFICATION_THRESHOLD = 0.3
    ALLOWED_CLASSIFICATIONS = []
    MIN_DISTANCE = 0
    MIN_DETECTIONS = 1
    CREATE_RETURN_JSON = True
    SAVE_RETURN_JSON = False
    RETURN_JSON_SAVEPATH = '/tmp/output.json'
    SAVE_BBOX_FRAME = False
    BBOX_FRAME_SAVEPATH = '/tmp/output.jpg'
    TARGET_QUEUE_NAME = ''


class FakeModel:
    def __init__(self):
        self.track_calls = []
        self.predictor = types.SimpleNamespace(
            trackers=[FakeTracker()],
            vid_path=['/tmp/previous.mp4'],
        )

    def track(self, **kwargs):
        self.track_calls.append(kwargs)
        return [types.SimpleNamespace(boxes=[], masks=None, names={})]


class FakeTracker:
    def __init__(self):
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


class FailingTrackModel(FakeModel):
    def track(self, **kwargs):
        self.predictor.model = None
        raise ConnectionError('Triton unavailable')


class FakeYOLO:
    instances = []

    def __init__(self, source, task=None):
        self.source = source
        self.task = task
        self.to_calls = []
        self.predict_calls = []
        self.predictor = None
        self.callbacks = {}
        self.__class__.instances.append(self)

    def to(self, device):
        self.to_calls.append(device)
        return self

    def predict(self, **kwargs):
        self.predict_calls.append(kwargs)
        self.predictor = kwargs.get('predictor', self.predictor)
        return []


class UnavailableTritonYOLO(FakeYOLO):
    def predict(self, **kwargs):
        raise ConnectionError('Triton unavailable')


class FakeTritonDetectionPredictor:
    def __init__(self, **kwargs):
        self.options = kwargs


def import_classifier_with_fakes(capture):
    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_COUNT=7,
        VideoCapture=lambda path: capture,
        VideoWriter=FakeVideoWriter,
        imshow=lambda *args, **kwargs: None,
        waitKey=lambda *args, **kwargs: None,
        imwrite=lambda *args, **kwargs: None,
        setNumThreads=mock.Mock(),
        destroyAllWindows=mock.Mock(),
    )
    sys.modules['cv2'] = fake_cv2
    sys.modules['torch'] = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        set_num_threads=mock.Mock(),
    )
    sys.modules['numpy'] = types.SimpleNamespace(
        int32=lambda value: value,
        uint8='uint8',
        zeros=lambda shape, dtype: (shape, dtype),
    )
    sys.modules['ultralytics'] = types.SimpleNamespace(YOLO=object)
    sys.modules['utils.ReturnObject'] = types.SimpleNamespace(ReturnJSON=FakeReturnJSON)
    sys.modules['utils.TranslateObject'] = types.SimpleNamespace(translate=lambda value: value)
    sys.modules['utils.VariableClass'] = types.SimpleNamespace(VariableClass=object)
    sys.modules['utils.ColorDetector'] = types.SimpleNamespace(FindObjectColors=object)
    sys.modules['utils.TritonDetectionPredictor'] = types.SimpleNamespace(
        TritonDetectionPredictor=FakeTritonDetectionPredictor
    )
    sys.modules['utils.ClassificationObject'] = types.SimpleNamespace(ClassificationObject=object)
    sys.modules['utils.AnnotateFrame'] = types.SimpleNamespace(
        annotate_frame=lambda **kwargs: kwargs['frame'],
        annotate_bbox_frame=lambda **kwargs: kwargs['bbox_frame'],
    )
    sys.modules['utils.ClassificationObjectFunctions'] = types.SimpleNamespace(
        create_classification_object=lambda **kwargs: object(),
        edit_classification_object=lambda **kwargs: None,
        find_classification_object=lambda *args, **kwargs: object(),
    )
    sys.modules['utils.kerberos_vault'] = types.SimpleNamespace(KerberosVault=object)
    sys.modules['utils.message_brokers'] = types.SimpleNamespace(RabbitMQ=object)
    sys.modules.pop('utils.VideoFrameReader', None)
    sys.modules.pop('object_classification_yolov8', None)
    module = importlib.import_module('object_classification_yolov8')
    return module, fake_cv2


class ModelLoadingBackendTest(unittest.TestCase):
    def setUp(self):
        self.classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
        FakeYOLO.instances = []
        self.classifier.YOLO = FakeYOLO

    def test_cpu_threads_configures_native_environment(self):
        with mock.patch.dict(os.environ, {'CPU_THREADS': '2'}):
            import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))

            for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
                self.assertEqual(os.environ[variable], '2')

    def test_configures_native_cpu_thread_pools(self):
        self.classifier.configure_cpu_threads(FakeVar())

        self.classifier.torch.set_num_threads.assert_called_once_with(1)
        self.classifier.cv2.setNumThreads.assert_called_once_with(1)

    def test_loads_local_model_on_worker_device(self):
        model = self.classifier.load_model(FakeVar())

        self.assertEqual(model.source, 'fake.pt')
        self.assertIsNone(model.task)
        self.assertEqual(model.to_calls, ['cpu'])
        self.assertEqual(model.predict_calls, [])

    def test_loads_triton_model_without_using_worker_device(self):
        var = FakeVar()
        var.INFERENCE_BACKEND = 'triton'

        model = self.classifier.load_model(var)

        self.assertEqual(model.source, 'http://triton:8000/fake_model')
        self.assertEqual(model.task, 'detect')
        self.assertEqual(model.to_calls, [])
        self.assertEqual(model.predict_calls[0]['data'], 'coco.yaml')
        self.assertEqual(model.predict_calls[0]['imgsz'], 512)
        self.assertFalse(model.predict_calls[0]['save'])
        self.assertIs(model.predict_calls[0]['predictor'], FakeTritonDetectionPredictor)

    def test_unavailable_triton_fails_model_loading_after_retries(self):
        var = FakeVar()
        var.INFERENCE_BACKEND = 'triton'
        self.classifier.YOLO = UnavailableTritonYOLO
        UnavailableTritonYOLO.instances = []

        with mock.patch.object(self.classifier.time, 'sleep') as sleep_mock:
            with self.assertRaisesRegex(RuntimeError, 'Unable to load YOLO model'):
                self.classifier.load_model(var)

        self.assertEqual(len(UnavailableTritonYOLO.instances), 3)
        self.assertEqual(sleep_mock.call_count, 2)


class ClassifierCleanupTest(unittest.TestCase):
    def test_verbose_timing_separates_detector_and_reid_requests(self):
        classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
        var = FakeVar()
        var.TIME_VERBOSE = True
        var.INFERENCE_BACKEND = 'triton'
        var.TRACKER_REID_ENABLED = True
        var.TRACKER_REID_BACKEND = 'triton'
        model = FakeModel()
        model.predictor.trackers[0].encoder = types.SimpleNamespace(request_seconds=0.02, request_count=1)
        remote_track = mock.Mock(return_value=[types.SimpleNamespace(
            boxes=[], masks=None, names={}, speed={'inference': 25.0})])
        with mock.patch.dict(sys.modules, {
                'utils.TritonReIDTracking': types.SimpleNamespace(track_with_triton_reid=remote_track)}), \
                mock.patch.object(classifier.os.path, 'getsize', return_value=0), \
                mock.patch('builtins.print') as output:
            self.assertTrue(classifier.process_message(var, model, FakeRabbitMQ(), FakeVault(), {}))
        messages = '\n'.join(str(call.args[0]) for call in output.call_args_list)
        self.assertIn('Processed 1 sampled frames', messages)
        self.assertIn('detection + ReID + tracking (including network)', messages)
        self.assertIn('0.03s for detector client calls', messages)
        self.assertIn('0.02s for 1 ReID HTTP requests', messages)

    def test_verbose_timing_breaks_down_detector_tracking_and_decoding(self):
        classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
        var = FakeVar()
        var.TIME_VERBOSE = True
        var.INFERENCE_BACKEND = 'triton'
        model = FakeModel()
        speed = {'preprocess': 20.0, 'inference': 40.0, 'postprocess': 30.0}
        with mock.patch.object(model, 'track', return_value=[types.SimpleNamespace(
                    boxes=[], masks=None, names={}, speed=speed)]), \
                mock.patch.object(classifier.os.path, 'getsize', return_value=0), \
                mock.patch('builtins.print') as output:
            self.assertTrue(classifier.process_message(var, model, FakeRabbitMQ(), FakeVault(), {}))
        messages = '\n'.join(str(call.args[0]) for call in output.call_args_list)
        self.assertIn('0.02s for detector preprocessing (resize + tensor, 20 ms/frame)', messages)
        self.assertIn('0.04s for detector client calls (transfer + server, not GPU-only, 40 ms/frame)', messages)
        self.assertIn('0.03s for detector postprocessing (NMS + box scaling, 30 ms/frame)', messages)
        self.assertIn('for tracking and framework overhead (tracker update incl. ReID,', messages)
        self.assertIn('for video decoding (reading and skipping frames,', messages)
        self.assertIn('for other processing', messages)

    def test_triton_reid_route_preserves_detector_options_and_handles_failure(self):
        for should_fail in (False, True):
            with self.subTest(should_fail=should_fail):
                capture = FakeVideoCapture(fps=30, frame_count=1)
                classifier, _ = import_classifier_with_fakes(capture)
                var = FakeVar()
                var.INFERENCE_BACKEND = 'triton'
                var.TRACKER_REID_ENABLED = True
                var.TRACKER_REID_BACKEND = 'triton'
                model = FakeModel()
                remote_track = mock.Mock(return_value=[types.SimpleNamespace(boxes=[], masks=None, names={})])
                if should_fail:
                    remote_track.side_effect = ConnectionError('ReID unavailable')
                with mock.patch.dict(sys.modules, {
                        'utils.TritonReIDTracking': types.SimpleNamespace(track_with_triton_reid=remote_track)}):
                    if should_fail:
                        with self.assertRaisesRegex(ConnectionError, 'ReID unavailable'):
                            classifier.process_message(var, model, FakeRabbitMQ(), FakeVault(), {})
                        self.assertIsNone(model.predictor)
                    else:
                        self.assertTrue(classifier.process_message(var, model, FakeRabbitMQ(), FakeVault(), {}))
                        self.assertEqual(model.predictor.trackers[0].reset_calls, 1)
                self.assertEqual(model.track_calls, [])
                self.assertTrue(capture.released)
                remote_track.assert_called_once()
                self.assertEqual(remote_track.call_args.args, (var, model))
                self.assertEqual(remote_track.call_args.kwargs['conf'], var.CLASSIFICATION_THRESHOLD)
                self.assertEqual(remote_track.call_args.kwargs['imgsz'], var.INFERENCE_IMAGE_SIZE)
                self.assertEqual(remote_track.call_args.kwargs['data'], var.TRITON_DATA_CONFIG)

    def test_appearance_tracking_config_reaches_local_and_triton_models(self):
        for backend in ('local', 'triton'):
            with self.subTest(backend=backend):
                classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
                var = FakeVar()
                var.INFERENCE_BACKEND = backend
                var.TRACKER_REID_ENABLED = True
                model = FakeModel()
                configs = []

                def track(model=model, configs=configs, **kwargs):
                    with open(kwargs['tracker'], encoding='utf-8') as config_file:
                        configs.append(yaml.safe_load(config_file))
                    return FakeModel.track(model, **kwargs)

                with mock.patch.object(model, 'track', side_effect=track):
                    processed = classifier.process_message(var, model, FakeRabbitMQ(), FakeVault(), {})

                self.assertTrue(processed)
                self.assertTrue(configs[0]['with_reid'])
                self.assertEqual(configs[0]['tracker_type'], 'botsort')
                self.assertEqual(configs[0]['model'], 'yolo11n-cls.pt')
                self.assertEqual(model.track_calls[0]['conf'], var.CLASSIFICATION_THRESHOLD)
                self.assertEqual(model.track_calls[0]['imgsz'], var.INFERENCE_IMAGE_SIZE)
                self.assertFalse(os.path.exists(model.track_calls[0]['tracker']))
                self.assertEqual(model.predictor.trackers[0].reset_calls, 1)

    def test_worker_paths_are_isolated_by_process_id(self):
        classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
        first_worker = FakeVar()
        second_worker = FakeVar()

        classifier.configure_worker_paths(first_worker, process_id=101)
        classifier.configure_worker_paths(second_worker, process_id=202)

        path_attributes = (
            'MEDIA_SAVEPATH',
            'OUTPUT_MEDIA_SAVEPATH',
            'BBOX_FRAME_SAVEPATH',
            'RETURN_JSON_SAVEPATH',
        )
        for attribute in path_attributes:
            self.assertNotEqual(getattr(first_worker, attribute), getattr(second_worker, attribute))
        self.assertEqual(first_worker.MEDIA_SAVEPATH, '/tmp/input.101.mp4')
        self.assertEqual(second_worker.OUTPUT_MEDIA_SAVEPATH, '/tmp/output.202.mp4')

    def test_triton_failure_discards_partial_predictor(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        var = FakeVar()
        var.INFERENCE_BACKEND = 'triton'
        model = FailingTrackModel()

        with self.assertRaisesRegex(ConnectionError, 'Triton unavailable'):
            classifier.process_message(
                var, model, FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
            )

        self.assertIsNone(model.predictor)

    def test_triton_inference_uses_configured_class_names(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        var = FakeVar()
        var.INFERENCE_BACKEND = 'triton'
        model = FakeModel()

        processed = classifier.process_message(
            var, model, FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        self.assertEqual(model.track_calls[0]['data'], 'coco.yaml')
        self.assertEqual(model.track_calls[0]['imgsz'], 512)
        self.assertTrue(model.track_calls[0]['tracker'].endswith('/trackers/bytetrack.yaml'))
        self.assertNotIn('predictor', model.track_calls[0])

    def test_skipped_frames_are_not_retrieved(self):
        # Two samples (frames 0 and 10) stop before the end of the 30 frames,
        # so the last frame is not added and nothing after frame 10 is read.
        capture = FakeVideoCapture(fps=30, frame_count=30)
        classifier, _ = import_classifier_with_fakes(capture)
        var = FakeVar()
        var.MAX_NUMBER_OF_PREDICTIONS = 2

        processed = classifier.process_message(
            var, FakeModel(), FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        self.assertEqual(capture.grab_count, 11)
        self.assertEqual(capture.retrieve_count, 2)

    def test_last_frame_is_classified_when_it_falls_between_samples(self):
        # Samples at 0 and 10 reach the end of 20 frames, so frame 19 is added.
        # Only the frames after the last sample are converted to images.
        capture = FakeVideoCapture(fps=30, frame_count=20)
        classifier, _ = import_classifier_with_fakes(capture)
        var = FakeVar()
        var.MAX_NUMBER_OF_PREDICTIONS = 2
        model = FakeModel()

        processed = classifier.process_message(
            var, model, FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        self.assertEqual(len(model.track_calls), 3)
        self.assertEqual(capture.grab_count, 20)
        self.assertEqual(capture.retrieve_count, 2 + 9)

    def test_triton_recreates_missing_detection_predictor(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        var = FakeVar()
        var.INFERENCE_BACKEND = 'triton'
        model = FakeModel()
        model.predictor = None
        model.callbacks = {}

        processed = classifier.process_message(
            var, model, FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        self.assertIs(model.track_calls[0]['predictor'], FakeTritonDetectionPredictor)
        self.assertFalse(model.track_calls[0]['save'])

    def test_low_fps_message_releases_capture(self):
        capture = FakeVideoCapture(fps=1, frame_count=1)
        classifier, cv2 = import_classifier_with_fakes(capture)

        processed = classifier.process_message(
            FakeVar(), FakeModel(), FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertFalse(processed)
        self.assertTrue(capture.released)
        cv2.destroyAllWindows.assert_called_once()

    def test_successful_message_releases_capture_and_writer(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, cv2 = import_classifier_with_fakes(capture)
        var = FakeVar()
        var.SAVE_VIDEO = True
        FakeVideoWriter.instances = []

        processed = classifier.process_message(
            var, FakeModel(), FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        self.assertTrue(capture.released)
        self.assertTrue(FakeVideoWriter.instances[0].released)
        cv2.destroyAllWindows.assert_called_once()

    def test_process_message_resets_tracker_state_between_messages(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        model = FakeModel()

        processed = classifier.process_message(
            FakeVar(), model, FakeRabbitMQ(), FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        self.assertEqual(model.predictor.trackers[0].reset_calls, 1)
        self.assertEqual(model.predictor.vid_path, [None])

    def test_process_message_resets_tracker_state_on_sequential_messages(self):
        capture = FakeVideoCapture(fps=30, frame_count=2)
        classifier, _ = import_classifier_with_fakes(capture)
        model = FakeModel()
        rabbitmq = FakeRabbitMQ()

        processed_first = classifier.process_message(
            FakeVar(), model, rabbitmq, FakeVault(), {'payload': {'key': 'video-a'}, 'source': 'vault'}
        )

        second_capture = FakeVideoCapture(fps=30, frame_count=2)
        classifier.cv2.VideoCapture = lambda path: second_capture
        processed_second = classifier.process_message(
            FakeVar(), model, rabbitmq, FakeVault(), {'payload': {'key': 'video-b'}, 'source': 'vault'}
        )

        self.assertTrue(processed_first)
        self.assertTrue(processed_second)
        self.assertEqual(model.predictor.trackers[0].reset_calls, 2)
        self.assertEqual(model.predictor.vid_path, [None])


class HeartbeatDuringProcessingTest(unittest.TestCase):
    def test_pacer_services_heartbeats_at_most_once_per_interval(self):
        classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
        rabbitmq = FakeRabbitMQ()
        now = [100.0]
        pacer = classifier.HeartbeatPacer(rabbitmq, interval=10, clock=lambda: now[0])

        for timestamp in (101.0, 109.9, 110.0, 115.0, 121.0):
            now[0] = timestamp
            pacer()

        # Serviced at 110.0 and 121.0 only.
        self.assertEqual(rabbitmq.process_data_events_calls, 2)

    def _heartbeats_for_long_recording(self, interval):
        capture = FakeVideoCapture(fps=30, frame_count=60)
        classifier, _ = import_classifier_with_fakes(capture)
        classifier.HEARTBEAT_INTERVAL_SECONDS = interval
        var = FakeVar()
        var.MAX_NUMBER_OF_PREDICTIONS = 5
        rabbitmq = FakeRabbitMQ()

        processed = classifier.process_message(
            var, FakeModel(), rabbitmq, FakeVault(), {'payload': {'key': 'video'}, 'source': 'vault'}
        )

        self.assertTrue(processed)
        return rabbitmq.process_data_events_calls

    def test_long_recording_services_heartbeats_while_classifying_frames(self):
        outside_frame_loop = self._heartbeats_for_long_recording(interval=10 ** 9)
        every_frame = self._heartbeats_for_long_recording(interval=0)

        # One extra heartbeat per classified frame once the interval has passed.
        self.assertEqual(every_frame - outside_frame_loop, 5)


class MainLoopHardeningTest(unittest.TestCase):
    def test_main_retries_model_load_without_exiting_worker(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        fake_rabbitmq = FakeRabbitMQ()

        classifier.VariableClass = FakeVar
        classifier.RabbitMQ = lambda **kwargs: fake_rabbitmq
        classifier.KerberosVault = lambda **kwargs: FakeVault()

        load_model = mock.Mock(side_effect=[RuntimeError('load failed'), FakeModel()])
        process_message = mock.Mock(side_effect=KeyboardInterrupt)

        with mock.patch.object(classifier, 'load_model', load_model), \
                mock.patch.object(classifier, 'process_message', process_message), \
                mock.patch.object(classifier.time, 'sleep') as sleep_mock:
            with self.assertRaises(KeyboardInterrupt):
                classifier.main()

        self.assertEqual(load_model.call_count, 2)
        sleep_mock.assert_called_once_with(5)
        self.assertGreaterEqual(fake_rabbitmq.process_data_events_calls, 2)
        process_message.assert_called_once()

    def test_main_continues_after_process_message_exception(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        fake_rabbitmq = FakeRabbitMQ()

        classifier.VariableClass = FakeVar
        classifier.RabbitMQ = lambda **kwargs: fake_rabbitmq
        classifier.KerberosVault = lambda **kwargs: FakeVault()

        process_message = mock.Mock(side_effect=[RuntimeError('boom'), KeyboardInterrupt])

        with mock.patch.object(classifier, 'load_model', return_value=FakeModel()), \
                mock.patch.object(classifier, 'process_message', process_message), \
                mock.patch.object(classifier.time, 'sleep') as sleep_mock:
            with self.assertRaises(KeyboardInterrupt):
                classifier.main()

        self.assertEqual(process_message.call_count, 2)
        self.assertGreaterEqual(fake_rabbitmq.process_data_events_calls, 3)
        # The failed message goes back to the queue, then the worker backs off.
        self.assertEqual(fake_rabbitmq.requeued, 1)
        self.assertEqual(fake_rabbitmq.acked, 0)
        self.assertEqual(sleep_mock.call_count, 2)

    def test_main_acknowledges_processed_and_unprocessable_messages(self):
        capture = FakeVideoCapture(fps=30, frame_count=1)
        classifier, _ = import_classifier_with_fakes(capture)
        fake_rabbitmq = FakeRabbitMQ()

        classifier.VariableClass = FakeVar
        classifier.RabbitMQ = lambda **kwargs: fake_rabbitmq
        classifier.KerberosVault = lambda **kwargs: FakeVault()

        process_message = mock.Mock(side_effect=[True, False, KeyboardInterrupt])

        with mock.patch.object(classifier, 'load_model', return_value=FakeModel()), \
                mock.patch.object(classifier, 'process_message', process_message):
            with self.assertRaises(KeyboardInterrupt):
                classifier.main()

        self.assertEqual(fake_rabbitmq.acked, 2)
        self.assertEqual(fake_rabbitmq.requeued, 0)

    def test_failure_backoff_grows_and_is_capped(self):
        classifier, _ = import_classifier_with_fakes(FakeVideoCapture(fps=30, frame_count=1))
        self.assertEqual([classifier.failure_backoff(n) for n in (1, 2, 3, 6, 20)], [2, 4, 8, 60, 60])


if __name__ == '__main__':
    unittest.main()
