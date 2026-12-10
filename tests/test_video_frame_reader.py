import json
import unittest
from unittest import mock

from utils import VideoFrameReader


class FakeCapture:
    def __init__(self, frame_count=30, fps=30, decodable_frames=None):
        self.frame_count = frame_count
        self.decodable_frames = frame_count if decodable_frames is None else decodable_frames
        self.fps = fps
        self.position = 0
        self.retrieve_count = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        values = {
            VideoFrameReader.cv2.CAP_PROP_FPS: self.fps,
            VideoFrameReader.cv2.CAP_PROP_FRAME_WIDTH: 640,
            VideoFrameReader.cv2.CAP_PROP_FRAME_HEIGHT: 360,
            VideoFrameReader.cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
        }
        return values.get(prop, 0)

    def grab(self):
        if self.position >= self.decodable_frames:
            return False
        self.position += 1
        return True

    def retrieve(self):
        self.retrieve_count += 1
        return True, f'frame-{self.position - 1}'

    def release(self):
        self.released = True


class VideoFrameReaderTest(unittest.TestCase):
    def test_opencv_retrieves_only_sampled_frames(self):
        capture = FakeCapture(frame_count=30, fps=30)
        with mock.patch.object(VideoFrameReader.cv2, 'VideoCapture', return_value=capture):
            reader = VideoFrameReader.OpenCVSampledReader('video.mp4', 3, 2)
            frames = list(reader)
            reader.close()

        self.assertEqual(frames, [(0, 'frame-0'), (10, 'frame-10')])
        self.assertEqual(capture.retrieve_count, 2)
        self.assertTrue(capture.released)

    def read_opencv(self, capture, classification_fps, max_predictions):
        with mock.patch.object(VideoFrameReader.cv2, 'VideoCapture', return_value=capture):
            reader = VideoFrameReader.OpenCVSampledReader('video.mp4', classification_fps, max_predictions)
            frames = [frame_number for frame_number, _ in reader]
            reader.close()
        return frames

    def test_opencv_adds_the_last_frame_when_it_falls_between_samples(self):
        # 30 s at 15 fps sampled every 3rd frame: 447 is the last sample.
        capture = FakeCapture(frame_count=450, fps=15)
        frames = self.read_opencv(capture, 5, 150)

        self.assertEqual(frames, list(range(0, 448, 3)) + [449])
        # The two frames after the last sample are decoded, not just the last.
        self.assertEqual(capture.retrieve_count, 150 + 2)

    def test_opencv_adds_nothing_when_the_last_frame_is_sampled(self):
        capture = FakeCapture(frame_count=451, fps=15)
        frames = self.read_opencv(capture, 5, 151)

        self.assertEqual(frames, list(range(0, 451, 3)))
        self.assertEqual(capture.retrieve_count, 151)

    def test_opencv_adds_the_last_frame_beyond_a_cap_the_samples_fit_in(self):
        capture = FakeCapture(frame_count=450, fps=15)
        frames = self.read_opencv(capture, 5, 150)

        self.assertEqual(len(frames), 151)
        self.assertEqual(frames[-2:], [447, 449])

    def test_opencv_skips_the_last_frame_when_the_cap_stops_early(self):
        # 14.98 fps at CLASSIFICATION_FPS 3 samples every 4th frame, so 100
        # samples end at frame 396: frame 449 would be too far to track.
        capture = FakeCapture(frame_count=450, fps=14.98)
        frames = self.read_opencv(capture, 3, 100)

        self.assertEqual(frames, list(range(0, 397, 4)))
        self.assertEqual(capture.retrieve_count, 100)

    def test_opencv_ends_on_the_last_decoded_frame_when_the_count_is_high(self):
        capture = FakeCapture(frame_count=450, fps=15, decodable_frames=449)
        frames = self.read_opencv(capture, 5, 150)

        self.assertEqual(frames[-2:], [447, 448])

    def test_extra_last_frame(self):
        extra = VideoFrameReader.extra_last_frame
        self.assertEqual(extra(450, 3, 150), 449)
        self.assertIsNone(extra(451, 3, 151))
        self.assertIsNone(extra(450, 4, 100))
        self.assertEqual(extra(450, 4, 113), 449)
        self.assertIsNone(extra(450, 1, 1000))
        self.assertIsNone(extra(1, 3, 100))
        self.assertIsNone(extra(0, 3, 100))

    def nvdec_reader(self, nb_frames, avg_frame_rate, classification_fps, max_predictions):
        probe_payload = json.dumps({
            'streams': [{
                'width': 640,
                'height': 360,
                'avg_frame_rate': avg_frame_rate,
                'nb_frames': str(nb_frames),
            }],
            'format': {'duration': '30.04'},
        })
        probe_result = mock.Mock(stdout=probe_payload)
        with mock.patch.object(VideoFrameReader.shutil, 'which', side_effect=['/usr/bin/ffmpeg', '/usr/bin/ffprobe']), \
                mock.patch.object(VideoFrameReader.subprocess, 'run', side_effect=[probe_result, mock.Mock()]):
            return VideoFrameReader.FFmpegNvdecSampledReader('video.mp4', classification_fps, max_predictions)

    def test_nvdec_selects_the_last_frame_when_it_falls_between_samples(self):
        reader = self.nvdec_reader(450, '15/1', 5, 150)

        command = reader._command()
        video_filter = command[command.index('-vf') + 1]
        self.assertIn('select=not(mod(n\\,3))+eq(n\\,449),hwdownload', video_filter)
        self.assertEqual(command[command.index('-frames:v') + 1], '151')
        numbers = [reader._frame_number(index) for index in range(151)]
        self.assertEqual(numbers, list(range(0, 448, 3)) + [449])

    def test_nvdec_numbers_samples_after_the_extra_frame(self):
        # ffprobe's count was two frames low: sample 450 follows frame 449.
        reader = self.nvdec_reader(450, '15/1', 5, 200)

        self.assertEqual(reader._frame_number(149), 447)
        self.assertEqual(reader._frame_number(150), 449)
        self.assertEqual(reader._frame_number(151), 450)

    def test_nvdec_skips_the_last_frame_when_the_cap_stops_early(self):
        reader = self.nvdec_reader(450, '14.98', 3, 100)

        command = reader._command()
        video_filter = command[command.index('-vf') + 1]
        self.assertIn('select=not(mod(n\\,4)),hwdownload', video_filter)
        self.assertEqual(command[command.index('-frames:v') + 1], '100')
        self.assertEqual(reader._frame_number(99), 396)

    def test_nvdec_selects_frames_before_gpu_download(self):
        probe_payload = json.dumps({
            'streams': [{
                'width': 2560,
                'height': 1440,
                'avg_frame_rate': '240/7',
                'nb_frames': '1034',
            }],
            'format': {'duration': '30.145'},
        })
        probe_result = mock.Mock(stdout=probe_payload)

        with mock.patch.object(VideoFrameReader.shutil, 'which', side_effect=['/usr/bin/ffmpeg', '/usr/bin/ffprobe']), \
                mock.patch.object(VideoFrameReader.subprocess, 'run', side_effect=[probe_result, mock.Mock()]):
            reader = VideoFrameReader.FFmpegNvdecSampledReader('video.mp4', 2, 100)

        command = reader._command()
        video_filter = command[command.index('-vf') + 1]
        self.assertEqual(reader.frame_skip_factor, 17)
        self.assertEqual(command[command.index('-c:v') + 1], 'h264_cuvid')
        self.assertEqual(command[command.index('-hwaccel_output_format') + 1], 'cuda')
        # 61 samples reach frame 1020, so the last frame 1033 is added.
        self.assertIn('select=not(mod(n\\,17))+eq(n\\,1033)', video_filter)
        self.assertIn('hwdownload', video_filter)
        self.assertEqual(command[command.index('-frames:v') + 1], '101')

    def test_auto_falls_back_to_opencv(self):
        fallback_reader = object()
        with mock.patch.object(
                VideoFrameReader,
                'FFmpegNvdecSampledReader',
                side_effect=VideoFrameReader.VideoReaderError('no CUDA device')), \
                mock.patch.object(
                    VideoFrameReader,
                    'OpenCVSampledReader',
                    return_value=fallback_reader):
            reader = VideoFrameReader.create_sampled_video_reader(
                'video.mp4', 2, 100, decoder='auto')

        self.assertIs(reader, fallback_reader)

    def test_explicit_nvdec_does_not_fall_back(self):
        with mock.patch.object(
                VideoFrameReader,
                'FFmpegNvdecSampledReader',
                side_effect=VideoFrameReader.VideoReaderError('no CUDA device')):
            with self.assertRaisesRegex(VideoFrameReader.VideoReaderError, 'no CUDA device'):
                VideoFrameReader.create_sampled_video_reader(
                    'video.mp4', 2, 100, decoder='nvdec')


if __name__ == '__main__':
    unittest.main()