"""Package B: bounded-memory analysis, run ownership, ranges and atomic exports."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
import scipy.io.wavfile as wavfile

import app


def pipeline_args(**overrides):
    args = dict(
        video_file=None, local_path_input="source.mp4", juicy_threshold=75,
        target_length=40, margin_v=420, max_clips=0, range_start_input="",
        range_end_input="", clip_format="9:16", crop_offset="Центр",
        layout_mode="Обычный кроп", webcam_pos="Верхний левый угол",
        webcam_height_pct=30, webcam_zoom=1.35, webcam_offset_x=0,
        webcam_offset_y=0, webcam_face_center=False,
        subtitle_style=app.DEFAULT_SUBTITLE_STYLE, subtitle_font_size=68,
        use_llm=False, progress=lambda *a, **k: None)
    args.update(overrides)
    return args


def clip(start=10., end=50.):
    return dict(start=start, end=end, duration=end - start, score=90)


class IntervalTests(unittest.TestCase):
    def test_missing_end_means_eof(self):
        self.assertEqual(app.processing_interval("60", ""), (60., None, None, True))
        self.assertEqual(app.processing_interval("60", "", 100), (60., 100., 40., True))

    def test_missing_start_means_zero(self):
        self.assertEqual(app.processing_interval("", "60", 100), (0., 60., 60., True))

    def test_whole_file_has_no_artificial_end(self):
        self.assertEqual(app.processing_interval("", "", 100), (0., None, None, False))

    def test_end_is_clamped_to_file(self):
        self.assertEqual(app.processing_interval("20", "200", 100), (20., 100., 80., True))

    def test_invalid_and_reversed_ranges_are_rejected(self):
        for start, end in (("inf", ""), ("nan", "100"), ("0", "inf"),
                           ("-1", "100"), ("10", "10"), ("", "0")):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                app.processing_interval(start, end)

    def test_start_at_or_after_eof_is_rejected(self):
        for start in (100, 101):
            with self.assertRaises(ValueError):
                app.processing_interval(start, "", 100)

    def test_nonfinite_numeric_values_are_rejected(self):
        for value in (float("inf"), float("nan"), float("-inf")):
            self.assertIsNone(app.parse_time_value(value))

    def test_open_ended_cache_is_distinct_and_keeps_offset(self):
        paths = [app.analysis_cache_path("fp", start, duration)
                 for start, duration in ((0, None), (60, None), (120, None), (60, 40))]
        self.assertEqual(len(set(paths)), 4)
        self.assertIn("60.000_eof", paths[1])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(app, "CURRENT_DIR", self.temp))
        app.STOP_EVENT.clear()
        self.mocks = {}
        patches = {
            "resolve_video_source": dict(return_value=("source.mp4", "")),
            "prepare_working_video": dict(return_value="source.mp4"),
            "probe_video_duration": dict(return_value=100.),
            "source_fingerprint": dict(return_value="test"),
            "load_analysis_cache": dict(return_value=None),
            "save_analysis_cache": dict(return_value=None),
            "extract_audio": dict(return_value=True),
            "compute_visual_motion_per_second": dict(return_value=np.ones(100)),
            "compute_rms_per_second": dict(return_value=np.full(100, .1)),
            "transcribe_audio": dict(return_value=([], [], 100.)),
            "find_juicy_clips": dict(return_value=[clip()]),
            "find_action_peaks": dict(return_value=[]),
            "create_ass_subtitles": dict(return_value=None),
            "render_clip_ffmpeg": dict(return_value=None),
        }
        for name, kwargs in patches.items():
            self.mocks[name] = self.enterContext(mock.patch.object(app, name, **kwargs))
        self.addCleanup(app.STOP_EVENT.clear)

    def run_pipeline(self, **overrides):
        with contextlib.redirect_stdout(io.StringIO()):
            return list(app.process_video(**pipeline_args(**overrides)))

    def test_invalid_range_does_not_copy_or_analyse(self):
        messages = self.run_pipeline(range_start_input="inf")
        self.assertIn("Не удалось разобрать", messages[-1][0])
        self.mocks["prepare_working_video"].assert_not_called()
        self.mocks["extract_audio"].assert_not_called()

    def test_start_beyond_eof_does_not_copy(self):
        messages = self.run_pipeline(range_start_input="150")
        self.assertIn("за концом видео", messages[-1][0])
        self.mocks["prepare_working_video"].assert_not_called()

    def test_start_only_is_passed_to_extraction(self):
        self.mocks["transcribe_audio"].return_value = ([], [], 40.)
        self.mocks["find_juicy_clips"].return_value = [clip(65., 95.)]
        self.run_pipeline(range_start_input="60")
        self.assertEqual(self.mocks["extract_audio"].call_args.kwargs,
                         dict(start_time=60., duration=40.))
        args = self.mocks["find_action_peaks"].call_args.kwargs
        self.assertEqual((args["time_offset"], args["range_max"]), (60., 100.))
        self.assertEqual(self.mocks["render_clip_ffmpeg"].call_args.kwargs["start_t"], 65.)

    def test_start_only_without_known_duration_keeps_offset(self):
        self.mocks["probe_video_duration"].return_value = None
        self.mocks["transcribe_audio"].return_value = ([], [], 40.)
        self.run_pipeline(range_start_input="60")
        self.assertEqual(self.mocks["extract_audio"].call_args.kwargs,
                         dict(start_time=60., duration=None))
        args = self.mocks["find_action_peaks"].call_args.kwargs
        self.assertEqual((args["range_min"], args["range_max"]), (60., 100.))

    def test_end_only_and_oversized_end(self):
        self.run_pipeline(range_end_input="200")
        self.assertEqual(self.mocks["extract_audio"].call_args.kwargs,
                         dict(start_time=0., duration=100.))

    def test_no_audio_skips_rms_and_whisper_but_runs_motion(self):
        self.mocks["extract_audio"].return_value = False
        messages = self.run_pipeline()
        self.mocks["compute_rms_per_second"].assert_not_called()
        self.mocks["transcribe_audio"].assert_not_called()
        self.mocks["compute_visual_motion_per_second"].assert_called_once()
        self.mocks["render_clip_ffmpeg"].assert_called_once()
        self.assertTrue(any("Аудиодорожка отсутствует" in message for message, _ in messages))
        self.assertEqual(self.mocks["save_analysis_cache"].call_args.args[7], 100.)

    def test_silence_skips_whisper_and_uses_actual_wav_duration(self):
        def extract(video, path, **kwargs):
            wavfile.write(path, 16000, np.zeros(16000, dtype=np.int16))
            return True
        self.mocks["extract_audio"].side_effect = extract
        self.mocks["compute_rms_per_second"].return_value = np.zeros(1)
        self.mocks["find_juicy_clips"].return_value = []
        messages = self.run_pipeline()
        self.mocks["transcribe_audio"].assert_not_called()
        self.assertTrue(any("содержит тишину" in message for message, _ in messages))
        self.assertEqual(self.mocks["save_analysis_cache"].call_args.args[7], 1.)

    def test_one_failed_clip_does_not_abort_remaining_exports(self):
        self.mocks["find_juicy_clips"].return_value = [clip(), clip(60., 90.)]
        self.mocks["render_clip_ffmpeg"].side_effect = [RuntimeError("encoder failed"), None]
        messages = self.run_pipeline()
        self.assertEqual(self.mocks["render_clip_ffmpeg"].call_count, 2)
        self.assertIn("Экспортировано: 1; ошибок: 1", messages[-1][0])
        self.assertEqual(len(messages[-1][1]), 1)

    def test_stop_does_not_continue_to_next_clip(self):
        self.mocks["find_juicy_clips"].return_value = [clip(), clip(60., 90.)]
        def stop(**kwargs):
            app.stop_processing()
            raise RuntimeError("Бурмалда остановлена пользователем.")
        self.mocks["render_clip_ffmpeg"].side_effect = stop
        messages = self.run_pipeline()
        self.assertEqual(self.mocks["render_clip_ffmpeg"].call_count, 1)
        self.assertIn("остановлена пользователем", messages[-1][0])


class AudioTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)

    def test_extract_without_audio_returns_false_without_ffmpeg(self):
        with mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "run_subprocess_cancellable") as runner:
            self.assertIs(app.extract_audio("v.mp4", "a.wav"), False)
        runner.assert_not_called()

    def test_extract_explicitly_selects_first_audio(self):
        with mock.patch.object(app, "probe_has_audio", return_value=True), \
                mock.patch.object(app, "run_subprocess_cancellable") as runner:
            app.extract_audio("v.mp4", "a.wav")
        self.assertIn("0:a:0", runner.call_args.args[0])

    def test_rms_uses_mapping_and_matches_original_int16_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "audio.wav")
            samples = np.arange(40000, dtype=np.int16)
            wavfile.write(path, 16000, samples)
            raw_read = wavfile.read
            mapped = []
            def read(*args, **kwargs):
                self.assertTrue(kwargs["mmap"])
                rate, data = raw_read(*args, **kwargs)
                mapped.append(data)
                return rate, data
            with mock.patch.object(app.wavfile, "read", side_effect=read):
                result = app.compute_rms_per_second(path)
            converted = samples.astype(np.float32) / 32768.
            expected = [np.sqrt(np.mean(converted[i:i+16000] ** 2))
                        for i in range(0, len(samples), 16000)]
            np.testing.assert_allclose(result, expected)
            self.assertTrue(mapped[0]._mmap.closed)
            os.remove(path)

    def test_silence_and_invalid_measurements_use_finite_fallback(self):
        valid = dict(i=-20., tp=-3., lra=4., thresh=-30., offset=.1)
        for field in valid:
            for value in (float("inf"), float("nan"), -1000., 1000.):
                with self.subTest(field=field, value=value):
                    self.assertEqual(app.build_loudnorm_filter(dict(valid, **{field: value})),
                                     app.AUDIO_LOUDNORM)
        self.assertIn("measured_I=-20.0", app.build_loudnorm_filter(valid))
        self.assertEqual(app.build_loudnorm_filter({}), app.AUDIO_LOUDNORM)

    def test_measurement_is_audio_only_and_uses_identical_targets(self):
        payload = dict(input_i="-20", input_tp="-3", input_lra="4",
                       input_thresh="-30", target_offset="0.1")
        with mock.patch.object(app, "run_subprocess_cancellable",
                               return_value=json.dumps(payload)) as runner:
            measured = app.measure_loudness("v.mp4", 10., 20.)
        command = runner.call_args.args[0]
        self.assertIn("-vn", command)
        self.assertIn("-sn", command)
        self.assertIn("-dn", command)
        self.assertIn("0:a:0", command)
        self.assertIn(app.AUDIO_LOUDNORM + ":print_format=json", command)
        self.assertEqual(runner.call_args.kwargs["log_level"], "info")
        self.assertIsNotNone(measured)

    def test_cancelled_measurement_is_not_swallowed(self):
        def cancelled(*args, **kwargs):
            app.STOP_EVENT.set()
            raise RuntimeError("cancelled")
        with mock.patch.object(app, "run_subprocess_cancellable", side_effect=cancelled):
            with self.assertRaisesRegex(RuntimeError, "остановлена"):
                app.measure_loudness("v.mp4", 0., 1.)


class StreamingTests(unittest.TestCase):
    def test_motion_consumes_one_frame_at_a_time(self):
        consumed = []
        @contextlib.contextmanager
        def frames(*args, **kwargs):
            def iterate():
                for value in (0, 10, 30):
                    consumed.append(value)
                    yield bytearray([value]) * (160 * 90)
            yield iterate()
        with mock.patch.object(app, "_ffmpeg_frames", side_effect=frames), \
                mock.patch.object(app, "MOTION_KEYFRAMES_ONLY", False):
            result = app.compute_visual_motion_per_second("v.mp4")
        self.assertEqual(consumed, [0, 10, 30])
        np.testing.assert_allclose(result, [50., 50., 100.])

    def test_detector_runs_before_next_frame_is_requested(self):
        detector = mock.Mock()
        detector.detect.return_value = (None, None)
        @contextlib.contextmanager
        def frames(*args, **kwargs):
            yield iter_frames()
        def iter_frames():
            for index in range(3):
                self.assertEqual(detector.detect.call_count, index)
                yield bytearray(app.FACE_TRACK_WIDTH * app.FACE_TRACK_HEIGHT * 3)
        with mock.patch.object(app, "face_detection_available", return_value=True), \
                mock.patch.object(app, "_get_face_detector", return_value=detector), \
                mock.patch.object(app, "_ffmpeg_frames", side_effect=frames):
            self.assertEqual(app.face_center_track("v.mp4", 0., 2.), [])
        self.assertEqual(detector.detect.call_count, 3)


class RunOwnershipTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)

    def wait_idle(self):
        deadline = time.monotonic() + 3
        while app._ACTIVE_RUN is not None and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertIsNone(app._ACTIVE_RUN)

    def test_close_defers_cleanup_and_blocks_restart_until_worker_finishes(self):
        release = threading.Event()
        worker_started = threading.Event()
        contexts = []
        observed = {}
        directory = tempfile.mkdtemp(prefix="run_owner_test_")
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        @app._processing_run
        def task():
            run = app._RUN_CONTEXT.get()
            run.temp_dirs.append(directory)
            def worker():
                contexts.append(app._RUN_CONTEXT.get())
                worker_started.set()
                release.wait(5)
                observed["directory_exists"] = os.path.isdir(directory)
                observed["cancelled"] = app.STOP_EVENT.is_set()
            yield from app.run_with_heartbeat(worker, lambda elapsed: ("working", []), interval=.01)
        generator = task()
        try:
            self.assertEqual(next(generator), ("working", []))
            self.assertTrue(worker_started.is_set())
            generator.close()
            self.assertTrue(os.path.isdir(directory))
            self.assertTrue(contexts[0].cancelled.is_set())
            self.assertIn("Предыдущая обработка", next(task())[0])
        finally:
            release.set()
            generator.close()
            self.wait_idle()
        self.assertFalse(os.path.exists(directory))
        self.assertEqual(observed, dict(directory_exists=True, cancelled=True))

    def test_stop_followed_by_new_run_does_not_share_event(self):
        runs = []
        @app._processing_run
        def task():
            run = app._RUN_CONTEXT.get()
            runs.append(run)
            self.assertFalse(app.STOP_EVENT.is_set())
            yield "ready", []
        first = task()
        next(first)
        app.stop_processing()
        first.close()
        second = task()
        next(second)
        self.assertIsNot(runs[0], runs[1])
        self.assertTrue(runs[0].cancelled.is_set())
        self.assertFalse(runs[1].cancelled.is_set())
        second.close()
        self.wait_idle()

    def test_stalled_pipe_is_unblocked_on_timeout_and_cancel(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                timer = threading.Timer(.2, app.STOP_EVENT.set) if cancel else None
                try:
                    if timer:
                        timer.start()
                    started = time.monotonic()
                    with mock.patch.object(app, "_popen_ffmpeg", return_value=child):
                        with self.assertRaises(RuntimeError):
                            with app._ffmpeg_frames(["ignored"], 100, timeout_seconds=.3) as frames:
                                list(frames)
                    self.assertLess(time.monotonic() - started, 4.)
                    self.assertIsNotNone(child.poll())
                    self.assertTrue(child.stdout.closed)
                    self.assertTrue(child.stderr.closed)
                finally:
                    if timer:
                        timer.cancel()
                        timer.join()
                    if child.poll() is None:
                        child.kill()
                        child.wait()
                    child.stdout.close()
                    child.stderr.close()
                    app.STOP_EVENT.clear()


@unittest.skipUnless(os.path.isfile(app.FFMPEG_BIN) or shutil.which(app.FFMPEG_BIN), "FFmpeg unavailable")
class FFmpegIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)

    def command(self, *args):
        result = subprocess.run([app.FFMPEG_BIN, "-hide_banner", "-nostdin", "-loglevel", "error",
                                 "-y", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        return result

    def test_silent_audio_measurement_and_actual_second_pass(self):
        audio = os.path.join(self.temp, "silent.wav")
        wavfile.write(audio, 16000, np.zeros(16000, dtype=np.int16))
        measured = app.measure_loudness(audio, 0., 1.)
        self.assertEqual(measured, {"silent": True})
        self.assertEqual(app.build_loudnorm_filter(measured), "anull")
        self.command("-i", audio, "-af", app.build_loudnorm_filter(measured), "-f", "null", "-")

    def test_no_audio_source_does_not_create_wav(self):
        video = os.path.join(self.temp, "silent_video.mp4")
        self.command("-f", "lavfi", "-i", "color=s=64x64:r=5:d=0.4",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", video)
        output = os.path.join(self.temp, "audio.wav")
        self.assertIs(app.extract_audio(video, output), False)
        self.assertFalse(os.path.exists(output))
        self.assertGreater(app.probe_video_duration(video), 0)
        subtitles = os.path.join(self.temp, "silent.ass")
        app.create_ass_subtitles([], 0., .4, subtitles)
        rendered = os.path.join(self.temp, "rendered.mp4")
        app.render_clip_ffmpeg(video, 0., .4, subtitles, rendered, crop_offset="Центр")
        self.assertGreater(os.path.getsize(rendered), 0)
        self.assertFalse(app.probe_has_audio(rendered))

    def test_actual_render_both_layouts_with_silent_audio(self):
        video = os.path.join(self.temp, "source.mp4")
        self.command("-f", "lavfi", "-i", "color=s=320x180:r=5:d=0.4",
                     "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                     "-t", "0.4", "-c:v", "libx264", "-c:a", "aac", video)
        subtitles = os.path.join(self.temp, "subs.ass")
        app.create_ass_subtitles([], 0., .4, subtitles)
        for index, layout in enumerate(("Обычный кроп", "Вебка сверху")):
            output = os.path.join(self.temp, "layout%d.mp4" % index)
            app.render_clip_ffmpeg(video, 0., .4, subtitles, output,
                                   crop_offset="Центр", layout_mode=layout)
            self.assertEqual(app.probe_video_size(output), (1080, 1920))
            self.assertTrue(app.probe_has_audio(output))

    def test_motion_decoder_and_face_decoder_cleanup(self):
        video = os.path.join(self.temp, "motion.mp4")
        self.command("-f", "lavfi", "-i", "testsrc2=s=160x90:r=5:d=0.6",
                     "-c:v", "libx264", "-g", "1", video)
        motion = app.compute_visual_motion_per_second(video, duration=.6)
        self.assertGreater(motion.size, 0)
        detector = mock.Mock()
        detector.detect.side_effect = RuntimeError("detector failed")
        with mock.patch.object(app, "face_detection_available", return_value=True), \
                mock.patch.object(app, "_get_face_detector", return_value=detector):
            self.assertEqual(app.face_center_track(video, 0., .6), [])
        # Decoder handles are closed even when the consumer fails.
        os.remove(video)

    def test_cancel_during_encode_removes_partial_and_does_not_publish(self):
        output = os.path.join(self.temp, "stopped.mp4")
        command = [app.FFMPEG_BIN, "-y", "-re", "-f", "lavfi", "-i",
                   "color=s=64x64:r=5:d=10", "-c:v", "libx264", output]
        timer = threading.Timer(.3, app.STOP_EVENT.set)
        timer.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "остановлена"):
                app.run_ffmpeg_with_progress(command, 10.)
        finally:
            timer.cancel()
            timer.join()
        self.assertEqual(os.listdir(self.temp), [])

    def test_atomic_export_success_failure_and_stop(self):
        output = os.path.join(self.temp, "clip.mp4")
        command = [app.FFMPEG_BIN, "-y", "-f", "lavfi", "-i", "color=s=64x64:r=5:d=0.4",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", output]
        app.run_ffmpeg_with_progress(command, .4)
        self.assertGreater(os.path.getsize(output), 0)
        with open(output, "rb") as handle:
            before = handle.read()
        bad = command[:-1] + ["-invalid-option", output]
        with self.assertRaises(RuntimeError):
            app.run_ffmpeg_with_progress(bad, .4)
        with open(output, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertEqual(os.listdir(self.temp), ["clip.mp4"])
        app.STOP_EVENT.set()
        with self.assertRaisesRegex(RuntimeError, "остановлена"):
            app.run_ffmpeg_with_progress(command, .4)
        self.assertEqual(os.listdir(self.temp), ["clip.mp4"])


if __name__ == "__main__":
    unittest.main()
