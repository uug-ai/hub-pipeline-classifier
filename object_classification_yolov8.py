# This script is used to classify objects in a video using the YOLOv8 model.
# The script reads a video from a message queue, classifies the objects in the video, and writes the annotated video to a message queue.
# It saves the detected objects in a json file and the annotated video locally.
# For this it uses the ultralytics package to perform object detection and tracking.

import os
from dotenv import load_dotenv


load_dotenv()
cpu_threads = os.getenv('CPU_THREADS', '1')
for thread_variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[thread_variable] = cpu_threads

# Local imports
from utils.ReturnObject import ReturnJSON
from utils.TranslateObject import translate
from utils.VariableClass import VariableClass
from utils.ColorDetector import FindObjectColors
from utils.ClassificationObject import ClassificationObject
from utils.AnnotateFrame import annotate_frame, annotate_bbox_frame
from utils.ClassificationObjectFunctions import create_classification_object, edit_classification_object, find_classification_object
from utils.kerberos_vault import KerberosVault
from utils.message_brokers import RabbitMQ
from utils.VideoFrameReader import VideoReaderError, create_sampled_video_reader
from utils.TrackingConfig import tracking_config

# External imports
import cv2
import time
import json
import torch
import numpy as np
from ultralytics import YOLO


# Following error is thrown: [W NNPACK.cpp:64] Could not initialize NNPACK! Reason: Unsupported hardware.
# https://stackoverflow.com/questions/69711410/could-not-initialize-nnpack
# torch.backends.nnpack.enabled = False


def configure_cpu_threads(var):
    """Limit native CPU pools so multiple workers do not oversubscribe the host."""

    if var.CPU_THREADS < 1:
        raise ValueError('CPU_THREADS must be at least 1')
    torch.set_num_threads(var.CPU_THREADS)
    cv2.setNumThreads(var.CPU_THREADS)


def configure_worker_paths(var, process_id=None):
    """Give each worker its own local files when multiple processes run."""

    worker_id = os.getpid() if process_id is None else process_id
    for attribute in (
            'MEDIA_SAVEPATH',
            'OUTPUT_MEDIA_SAVEPATH',
            'BBOX_FRAME_SAVEPATH',
            'RETURN_JSON_SAVEPATH'):
        path = getattr(var, attribute, None)
        if path:
            path_without_extension, extension = os.path.splitext(path)
            setattr(var, attribute, f'{path_without_extension}.{worker_id}{extension}')


def load_model(var):
    """Load the YOLO model once for the worker process."""

    inference_backend = var.INFERENCE_BACKEND.lower()
    if inference_backend not in {'local', 'triton'}:
        raise ValueError(f'Unsupported inference backend: {var.INFERENCE_BACKEND}')

    model_source = var.TRITON_MODEL_URL if inference_backend == 'triton' else var.MODEL_NAME
    if not model_source:
        raise ValueError(f'Model source is required for the {inference_backend} inference backend')

    device = 'remote' if inference_backend == 'triton' else ('cuda' if torch.cuda.is_available() else 'cpu')
    max_model_load_attempts = 3
    model_load_delay_seconds = 5
    model = None

    for attempt in range(1, max_model_load_attempts + 1):
        try:
            if inference_backend == 'triton':
                model = YOLO(model_source, task=var.TRITON_MODEL_TASK)
                predict_options = dict(
                    source=np.zeros((32, 32, 3), dtype=np.uint8),
                    data=var.TRITON_DATA_CONFIG,
                    imgsz=var.INFERENCE_IMAGE_SIZE,
                    device='cpu',
                    mode='predict',
                    save=False,
                    verbose=False)
                if var.TRITON_MODEL_TASK == 'detect':
                    from utils.TritonDetectionPredictor import TritonDetectionPredictor
                    predict_options['predictor'] = TritonDetectionPredictor
                model.predict(**predict_options)
            else:
                model = YOLO(model_source)
                model = model.to(device)
            break
        except Exception as exc:
            model = None
            if var.LOGGING:
                print(f'Error loading YOLO model (attempt {attempt}/{max_model_load_attempts}): {exc}')
            if attempt < max_model_load_attempts:
                time.sleep(model_load_delay_seconds)

    if model is None:
        raise RuntimeError('Unable to load YOLO model')

    if var.LOGGING:
        print(f'c) YOLO model loaded on device: {device}')

    return model


def retrieve_media_with_retries(var, kerberos_vault, message):
    max_download_attempts = 3
    download_delay_seconds = 5
    err = None

    for attempt in range(1, max_download_attempts + 1):
        err = kerberos_vault.retrieve_media(
            message=message,
            media_type='video',
            media_savepath=var.MEDIA_SAVEPATH)
        if err is None:
            if var.LOGGING:
                print('Media retrieved from Kerberos Vault')
            return True

        if var.LOGGING:
            print(err)
            print(f'Error retrieving media from Kerberos Vault (attempt {attempt}/{max_download_attempts})')
        if attempt < max_download_attempts:
            time.sleep(download_delay_seconds)

    if var.LOGGING:
        print('Skipping message and waiting for next one')
    return False


def reset_tracking_state(var, model):
    """Reset persisted YOLO tracker state so each message starts as a new video."""

    predictor = getattr(model, 'predictor', None)
    trackers = getattr(predictor, 'trackers', None) if predictor is not None else None
    if not trackers:
        return

    for tracker in trackers:
        reset = getattr(tracker, 'reset', None)
        if callable(reset):
            reset()
        reset_stats = getattr(getattr(tracker, 'encoder', None), 'reset_stats', None)
        if callable(reset_stats):
            reset_stats()

    vid_path = getattr(predictor, 'vid_path', None)
    if isinstance(vid_path, list):
        predictor.vid_path = [None] * len(vid_path)

    if var.LOGGING:
        print('Reset YOLO tracker state for new message')


# Service RabbitMQ heartbeats at least this often while a recording is being
# processed. The connection negotiates a 120 s heartbeat, so 10 s leaves ample
# margin even when a single frame is slow.
HEARTBEAT_INTERVAL_SECONDS = 10


class HeartbeatPacer:
    """Keep the RabbitMQ connection alive during long-running work.

    pika's BlockingConnection only sends heartbeats from process_data_events.
    Without it, processing a long recording lets the broker close the
    connection on a heartbeat timeout; the unacknowledged message is then
    requeued and processed again (issue #6). Calling the pacer once per frame
    services the connection at most every `interval` seconds, so it costs
    nothing on short clips.
    """

    def __init__(self, rabbitmq, interval=None, clock=time.monotonic):
        self.rabbitmq = rabbitmq
        self.interval = HEARTBEAT_INTERVAL_SECONDS if interval is None else interval
        self.clock = clock
        self.last = clock()

    def __call__(self):
        now = self.clock()
        if now - self.last >= self.interval:
            self.rabbitmq.process_data_events()
            self.last = now


def process_message(var, model, rabbitmq, kerberos_vault, message):
    with tracking_config(var) as tracker_path:
        return _process_video_message(var, model, rabbitmq, kerberos_vault, message, tracker_path)


def _process_video_message(var, model, rabbitmq, kerberos_vault, message, tracker_path):
    video_reader = None
    video_out = None
    bbox_frame = None

    try:
        if var.LOGGING:
            print('2) Retrieving media from Kerberos Vault')
            print(message)

        if not retrieve_media_with_retries(var, kerberos_vault, message):
            return False
        rabbitmq.process_data_events()
        reset_tracking_state(var, model)

        if var.TIME_VERBOSE:
            start_time = time.time()
            total_time_preprocessing = 0
            total_time_class_prediction = 0
            total_time_detector_preprocess = 0
            total_time_detector_request = 0
            total_time_detector_postprocess = 0
            total_time_decoding = 0
            total_time_color_prediction = 0
            total_time_processing = 0
            total_time_postprocessing = 0
            start_time_preprocessing = time.time()

        if var.LOGGING:
            print(f'3) Opening video file: {var.MEDIA_SAVEPATH}')
        try:
            video_reader = create_sampled_video_reader(
                path=var.MEDIA_SAVEPATH,
                classification_fps=var.CLASSIFICATION_FPS,
                max_predictions=var.MAX_NUMBER_OF_PREDICTIONS,
                decoder=var.VIDEO_DECODER,
                logging=var.LOGGING)
        except VideoReaderError as exc:
            if var.LOGGING:
                print(exc)
            return False
        if var.LOGGING:
            print(f'Video decoder: {video_reader.backend}')

        if var.SAVE_VIDEO:
            fourcc = cv2.VideoWriter.fourcc(*'mp4v')
            video_out = cv2.VideoWriter(
                filename=var.OUTPUT_MEDIA_SAVEPATH,
                fourcc=fourcc,
                fps=var.CLASSIFICATION_FPS,
                frameSize=(video_reader.width, video_reader.height)
            )

        if var.FIND_DOMINANT_COLORS:
            color_detector = FindObjectColors(
                downsample_factor=0.7,
                min_clusters=var.MIN_CLUSTERS,
                max_clusters=var.MAX_CLUSTERS,
            )

        classification_object_list: list[ClassificationObject] = []
        classification_object_ids: list[int] = []

        if var.LOGGING:
            print('4) Classifying frames')
        if var.TIME_VERBOSE:
            total_time_preprocessing += time.time() - start_time_preprocessing
            start_time_processing = time.time()
            # Time spent waiting on the reader (decoding and skipping frames).
            start_time_decoding = time.time()

        predicted_frames = 0
        heartbeat = HeartbeatPacer(rabbitmq)
        for frame_number, frame in video_reader:
            heartbeat()
            if var.TIME_VERBOSE:
                total_time_decoding += time.time() - start_time_decoding
            if var.CREATE_BBOX_FRAME and frame_number == 0:
                bbox_frame = frame.copy()

            if var.TIME_VERBOSE:
                start_time_class_prediction = time.time()
            track_options = dict(
                source=frame,
                persist=True,
                verbose=False,
                conf=var.CLASSIFICATION_THRESHOLD,
                imgsz=var.INFERENCE_IMAGE_SIZE,
                classes=var.ALLOWED_CLASSIFICATIONS,
                tracker=tracker_path)
            if var.INFERENCE_BACKEND == 'triton':
                track_options['data'] = var.TRITON_DATA_CONFIG
                if var.TRITON_MODEL_TASK == 'detect' and model.predictor is None:
                    from utils.TritonDetectionPredictor import TritonDetectionPredictor
                    track_options['predictor'] = TritonDetectionPredictor
                    track_options['save'] = False
            try:
                if var.TRACKER_REID_ENABLED and var.TRACKER_REID_BACKEND == 'triton':
                    from utils.TritonReIDTracking import track_with_triton_reid
                    results = track_with_triton_reid(var, model, **track_options)
                else:
                    results = model.track(**track_options)
            except Exception:
                if var.INFERENCE_BACKEND == 'triton':
                    model.predictor = None
                raise
            if var.TIME_VERBOSE:
                total_time_class_prediction += time.time() - start_time_class_prediction
                if results:
                    # Ultralytics times preprocess, inference and postprocess
                    # (NMS); the tracker runs afterwards, outside these timers.
                    speed = getattr(results[0], 'speed', None) or {}
                    total_time_detector_preprocess += (speed.get('preprocess') or 0) / 1000
                    total_time_detector_request += (speed.get('inference') or 0) / 1000
                    total_time_detector_postprocess += (speed.get('postprocess') or 0) / 1000

            if results is not None:
                for box, mask in zip(results[0].boxes, results[0].masks or [None] * len(results[0].boxes)):
                    if box.id is None:
                        break

                    object_id = int(box.id)
                    object_name = translate(results[0].names[int(box.cls)])
                    object_conf = float(box.conf)
                    object_trajectory = box.xyxy.tolist()[0]
                    object_mask = np.int32(
                        mask.xy[0].tolist()) if mask is not None else None

                    if object_id in classification_object_ids:
                        classification_object = find_classification_object(
                            classification_object_list, object_id)

                        if var.FIND_DOMINANT_COLORS and classification_object.occurences % var.COLOR_PREDICTION_INTERVAL == 0:
                            if var.TIME_VERBOSE:
                                start_time_color_prediction = time.time()
                            main_colors_bgr, main_colors_hls, main_colors_str = color_detector.crop_and_detect(
                                frame=frame,
                                trajectory=object_trajectory,
                                mask_polygon=object_mask)
                            if var.TIME_VERBOSE:
                                total_time_color_prediction += time.time() - start_time_color_prediction
                        else:
                            main_colors_bgr, main_colors_hls, main_colors_str = None, None, None

                        edit_classification_object(
                            id=object_id,
                            object_name=object_name,
                            object_conf=object_conf,
                            trajectory=object_trajectory,
                            frame_number=frame_number,
                            classification_object_list=classification_object_list,
                            colors_bgr=main_colors_bgr,
                            colors_hls=main_colors_hls,
                            colors_str=main_colors_str)

                    else:
                        if var.FIND_DOMINANT_COLORS:
                            if var.TIME_VERBOSE:
                                start_time_color_prediction = time.time()
                            main_colors_bgr, main_colors_hls, main_colors_str = color_detector.crop_and_detect(
                                frame=frame,
                                trajectory=object_trajectory,
                                mask_polygon=object_mask)
                            if var.TIME_VERBOSE:
                                total_time_color_prediction += time.time() - start_time_color_prediction
                        else:
                            main_colors_bgr, main_colors_hls, main_colors_str = None, None, None

                        classification_object = create_classification_object(
                            id=object_id,
                            first_object_name=object_name,
                            first_object_conf=object_conf,
                            first_trajectory=object_trajectory,
                            first_frame=frame_number,
                            frame_width=video_reader.width,
                            frame_height=video_reader.height,
                            first_colors_bgr=main_colors_bgr,
                            first_colors_hls=main_colors_hls,
                            first_colors_str=main_colors_str)

                        classification_object_ids.append(object_id)
                        classification_object_list.append(
                            classification_object)

            if var.SAVE_VIDEO or var.PLOT:
                annotated_frame = annotate_frame(
                    frame=frame,
                    frame_number=frame_number,
                    classification_object_list=classification_object_list,
                    min_distance=var.MIN_DISTANCE,
                    min_detections=var.MIN_DETECTIONS)

                cv2.imshow("YOLOv8 Tracking",
                           annotated_frame) if var.PLOT else None
                cv2.waitKey(1) if var.PLOT else None

                video_out.write(annotated_frame) if var.SAVE_VIDEO else None

            predicted_frames += 1
            if var.TIME_VERBOSE:
                start_time_decoding = time.time()

        if var.TIME_VERBOSE:
            # Reading past the last sampled frame until the stream ends.
            total_time_decoding += time.time() - start_time_decoding
            total_time_processing += time.time() - start_time_processing
            start_time_postprocessing = time.time()

        if var.CREATE_BBOX_FRAME and bbox_frame is not None:
            if var.LOGGING:
                print('5) Annotating bbox frame')
            bbox_frame = annotate_bbox_frame(
                bbox_frame=bbox_frame,
                classification_object_list=classification_object_list)

        return_json = ReturnJSON()
        if var.CREATE_RETURN_JSON:
            if var.LOGGING:
                print('6) Creating ReturnJSON object')

            filtered_classification_object_list = []
            for classification_object in classification_object_list:
                if classification_object.occurences >= var.MIN_DETECTIONS:
                    filtered_classification_object_list.append(
                        classification_object)
                    return_json.add_detected_object(classification_object)
            if var.LOGGING:
                print(f"\t - {len(classification_object_list)} objects where detected. Of which {len(filtered_classification_object_list)} objects where detected more than {var.MIN_DETECTIONS} times.")

        return_json.save_returnjson(
            var.RETURN_JSON_SAVEPATH) if var.SAVE_RETURN_JSON else None

        cv2.imwrite(var.BBOX_FRAME_SAVEPATH,
                    bbox_frame) if var.SAVE_BBOX_FRAME and bbox_frame is not None else None

        if var.TIME_VERBOSE:
            total_time_postprocessing += time.time() - start_time_postprocessing

        rabbitmq.process_data_events()
        if var.TARGET_QUEUE_NAME != "":
            message['operation'] = return_json.return_object['operation']
            if 'data' in message:
                message['data'].update(return_json.return_object['data'])
            else:
                message['data'] = return_json.return_object['data']

            return_message = json.dumps(message)
            if var.LOGGING:
                print('7) Publishing classification result to RabbitMQ')
            rabbitmq.send_message(return_message)
            if var.LOGGING:
                print('Published classification result to RabbitMQ')

        if var.TIME_VERBOSE:
            fps = video_reader.fps
            print(
                f'\t - Classification took: {round(time.time() - start_time, 1)} seconds, @ {var.CLASSIFICATION_FPS} fps.')
            print(f'\t\t - Processed {predicted_frames} sampled frames')
            print(
                f'\t\t - {round(total_time_preprocessing, 2)}s for preprocessing and initialisation')
            print(
                f'\t\t - {round(total_time_processing, 2)}s for processing of which:')
            def per_frame(seconds):
                return f'{seconds * 1000 / predicted_frames:.0f} ms/frame' if predicted_frames else 'n/a'

            total_time_tracking = max(0.0, total_time_class_prediction - total_time_detector_preprocess
                                      - total_time_detector_request - total_time_detector_postprocess)
            print(
                f'\t\t\t - {round(total_time_class_prediction, 2)}s for detection + ReID + tracking (including network)')
            print(f'\t\t\t   - {round(total_time_detector_preprocess, 2)}s for detector preprocessing '
                  f'(resize + tensor, {per_frame(total_time_detector_preprocess)})')
            if var.INFERENCE_BACKEND == 'triton':
                print(f'\t\t\t   - {round(total_time_detector_request, 2)}s for detector client calls (transfer + server, not GPU-only, '
                      f'{per_frame(total_time_detector_request)})')
            else:
                print(f'\t\t\t   - {round(total_time_detector_request, 2)}s for detector inference '
                      f'({per_frame(total_time_detector_request)})')
            print(f'\t\t\t   - {round(total_time_detector_postprocess, 2)}s for detector postprocessing '
                  f'(NMS + box scaling, {per_frame(total_time_detector_postprocess)})')
            print(f'\t\t\t   - {round(total_time_tracking, 2)}s for tracking and framework overhead '
                  f'(tracker update incl. ReID, {per_frame(total_time_tracking)})')
            if var.TRACKER_REID_ENABLED and var.TRACKER_REID_BACKEND == 'triton':
                predictor = getattr(model, 'predictor', None)
                for tracker in getattr(predictor, 'trackers', []):
                    encoder = getattr(tracker, 'encoder', None)
                    if encoder is not None:
                        print(f'\t\t\t     - {encoder.request_seconds:.2f}s for {encoder.request_count} ReID HTTP requests (included above)')
            print(
                f'\t\t\t - {round(total_time_decoding, 2)}s for video decoding (reading and skipping frames, '
                f'{per_frame(total_time_decoding)})')
            print(
                f'\t\t\t - {round(total_time_color_prediction, 2)}s for color prediction')
            print(
                f'\t\t\t - {round(total_time_processing - total_time_class_prediction - total_time_decoding - total_time_color_prediction, 2)}s for other processing')
            print(
                f'\t\t - {round(total_time_postprocessing, 2)}s for postprocessing')
            duration_seconds = video_reader.frame_count / fps if fps else 0
            print(f'\t - Original video: {round(duration_seconds, 1)} seconds, @ {round(fps, 1)} fps @ {video_reader.width}x{video_reader.height}. File size of {round(os.path.getsize(var.MEDIA_SAVEPATH)/1024**2, 1)} MB')

        if var.LOGGING:
            print('Finished processing message')
        return True
    finally:
        if var.LOGGING:
            print('8) Releasing video writer and closing video capture')
        if video_out is not None:
            video_out.release()
        if video_reader is not None:
            video_reader.close()
        if var.PLOT:
            # The image has the headless OpenCV, whose window functions raise.
            cv2.destroyAllWindows()
        rabbitmq.process_data_events()
        if var.LOGGING:
            print('Cleanup complete\n\n')


def ensure_model_loaded(var, rabbitmq, model):
    """Keep the worker alive while retrying transient model initialization failures."""

    if model is not None:
        return model

    try:
        return load_model(var)
    except RuntimeError as exc:
        if var.LOGGING:
            print(f'Unable to load YOLO model, retrying: {exc}')
        rabbitmq.process_data_events()
        time.sleep(5)
        return None


# Backoff after a failed message, so a worker does not burn through the queue
# (and the messages' delivery limit) while Triton or Kerberos Vault is down.
FAILURE_BACKOFF_SECONDS = (2, 4, 8, 16, 32, 60)


def failure_backoff(consecutive_failures):
    index = min(consecutive_failures, len(FAILURE_BACKOFF_SECONDS)) - 1
    return FAILURE_BACKOFF_SECONDS[max(index, 0)]


def wait_servicing_heartbeats(rabbitmq, seconds):
    for _ in range(seconds):
        time.sleep(1)
        rabbitmq.process_data_events()


def main():
    var = VariableClass()
    configure_cpu_threads(var)
    configure_worker_paths(var)

    if var.LOGGING:
        print('a) Initializing RabbitMQ')
    rabbitmq = RabbitMQ(
        queue_name=var.QUEUE_NAME,
        target_queue_name=var.TARGET_QUEUE_NAME,
        exchange=var.QUEUE_EXCHANGE,
        host=var.QUEUE_HOST,
        username=var.QUEUE_USERNAME,
        password=var.QUEUE_PASSWORD)

    if var.LOGGING:
        print('b) Initializing Kerberos Vault')
    kerberos_vault = KerberosVault(
        storage_uri=var.STORAGE_URI,
        storage_access_key=var.STORAGE_ACCESS_KEY,
        storage_secret_key=var.STORAGE_SECRET_KEY,
        signed_urls=var.SIGNED_URLS)

    model = None
    consecutive_failures = 0

    while True:
        rabbitmq.process_data_events()
        model = ensure_model_loaded(var, rabbitmq, model)
        if model is None:
            continue

        if var.LOGGING:
            print('1) Receiving message from RabbitMQ')
        message = rabbitmq.receive_message()
        if message == []:
            if var.LOGGING:
                print('No message received, waiting for 3 seconds')
            time.sleep(3)
            rabbitmq.process_data_events()
            continue

        if var.LOGGING:
            print('Received message from RabbitMQ')
        try:
            # True on success; False when the message cannot be processed at
            # all (media missing, unreadable video), which a retry won't fix.
            process_message(var, model, rabbitmq, kerberos_vault, message)
        except Exception as exc:
            # Probably transient (Triton or Kerberos Vault unreachable): put
            # the message back instead of losing it, then back off.
            consecutive_failures += 1
            backoff = failure_backoff(consecutive_failures)
            if var.LOGGING:
                print(f'Error processing message: {exc}')
                print(f'Returned the message to the queue; waiting {backoff}s '
                      f'({consecutive_failures} failure(s) in a row)')
            rabbitmq.requeue_message()
            wait_servicing_heartbeats(rabbitmq, backoff)
            continue

        rabbitmq.ack_message()
        consecutive_failures = 0


if __name__ == '__main__':
    main()
