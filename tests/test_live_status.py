"""Тесты живого стриминга статуса и настроек Whisper/launch для длинных видео."""

import os
import tempfile
import time
import types
import unittest
from unittest import mock

import app


def arg_values():
    return dict(
        video_file=None,
        local_path_input=r"C:\videos\long.mp4",
        juicy_threshold=6.0,
        target_length=8,
        margin_v=420,
        max_clips=2,
        range_start_input="",
        range_end_input="",
        clip_format="9:16",
        crop_offset="Авто-трекинг",
        layout_mode="Обычный кроп",
        webcam_pos="Верхний левый угол",
        webcam_height_pct=30,
        webcam_zoom=1.35,
        webcam_offset_x=0,
        webcam_offset_y=0,
        webcam_face_center=False,
        subtitle_style=app.DEFAULT_SUBTITLE_STYLE,
        subtitle_font_size=68,
        show_hook_title=True,
        whisper_language="Русский (ru)",
        jump_cuts=False,
        use_llm=False,
    )


class FakeProgress:
    def __call__(self, *args, **kwargs):
        return None


class StepBannerTests(unittest.TestCase):
    def test_banner_shows_step_number_title_and_detail(self):
        plate = app.render_step_status(2, 4, "🎙", "Транскрибация речи (Whisper)",
                                       "Модель small", 25)
        self.assertIn("Шаг 2/4", plate)
        self.assertIn("Транскрибация речи", plate)
        self.assertIn("Модель small", plate)
        self.assertIn("width:25.0%", plate)

    def test_banner_escapes_user_text(self):
        plate = app.render_step_status(1, 4, "⏳", "<script>x</script>")
        self.assertNotIn("<script>", plate)
        self.assertIn("&lt;script&gt;", plate)

    def test_step_number_is_clamped(self):
        self.assertIn("Шаг 4/4", app.render_step_status(9, 4, "🎬", "рендер"))


class StreamingTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.log = []
        self.clips = [{"start": 1.0, "end": 9.0, "score": 9.0, "duration": 8.0}]

    def tearDown(self):
        self.tmp.cleanup()

    def patches(self):
        def prepare(path, local_input, temp_dir):
            self.log.append("prepare")
            return os.path.join(self.tmp.name, "work.mp4")

        def extract(video, wav, start_time=0.0, duration=None):
            self.log.append("extract_audio")

        def motion(*args, **kwargs):
            self.log.append("motion")
            return [5.0] * 20

        def rms(*args, **kwargs):
            self.log.append("rms")
            return [0.4] * 20

        def transcribe(*args, **kwargs):
            self.log.append("transcribe")
            return [{"word": "клатч", "start": 1.0, "end": 1.4}], \
                   [{"start": 1.0, "end": 6.0, "text": "клатч"}], 20.0

        def render(video_path, start_t, end_t, ass_path, output_mp4, **kwargs):
            self.log.append("render")
            with open(output_mp4, "wb") as handle:
                handle.write(b"\0")

        return [
            mock.patch.object(app, "resolve_video_source",
                              return_value=(r"C:\videos\long.mp4", None)),
            mock.patch.object(app, "prepare_working_video", side_effect=prepare),
            mock.patch.object(app, "source_fingerprint", return_value="fp"),
            mock.patch.object(app, "load_analysis_cache", return_value=None),
            mock.patch.object(app, "save_analysis_cache", lambda *a, **k: None),
            mock.patch.object(app, "extract_audio", side_effect=extract),
            mock.patch.object(app, "compute_visual_motion_per_second", side_effect=motion),
            mock.patch.object(app, "compute_rms_per_second", side_effect=rms),
            mock.patch.object(app, "transcribe_audio", side_effect=transcribe),
            mock.patch.object(app, "find_action_peaks", return_value=[]),
            mock.patch.object(app, "find_juicy_clips", return_value=list(self.clips)),
            mock.patch.object(app, "render_clip_ffmpeg", side_effect=render),
            mock.patch.object(app, "get_unique_output_path",
                              side_effect=lambda directory, prefix, extension:
                              os.path.join(self.tmp.name, prefix + extension)),
            mock.patch.object(app, "create_ass_subtitles", lambda **kwargs: None),
            mock.patch.object(app, "create_clips_feed_html",
                              side_effect=lambda clips, clip_format="9:16", status="":
                              "FEED(%d)" % len(clips)),
        ]

    def stream(self):
        banners = []
        patchers = self.patches()
        for patcher in patchers:
            patcher.start()
        try:
            generator = app.process_video(**arg_values(), progress=FakeProgress())
            for html, files in generator:
                banners.append(html)
                self.log.append("yield")
        finally:
            for patcher in patchers:
                patcher.stop()
        return banners

    def test_first_answer_arrives_before_the_long_work(self):
        patchers = self.patches()
        for patcher in patchers:
            patcher.start()
        try:
            generator = app.process_video(**arg_values(), progress=FakeProgress())
            html, files = next(generator)
            generator.close()
        finally:
            for patcher in patchers:
                patcher.stop()

        self.assertIn("Шаг 1/4", html)
        self.assertIn("Подготовка исходника", html)
        self.assertEqual(files, [])
        # ничего тяжёлого к этому моменту ещё не запускалось
        self.assertNotIn("extract_audio", self.log)
        self.assertNotIn("prepare", self.log)

    def test_all_four_steps_are_streamed(self):
        banners = self.stream()
        joined = "\n".join(banners)
        for step in ("Шаг 1/4", "Шаг 2/4", "Шаг 3/4", "Шаг 4/4"):
            self.assertIn(step, joined)
        self.assertIn("Извлечение аудио и анализ движения", joined)
        self.assertIn("Транскрибация речи (Whisper)", joined)
        self.assertIn("Рендер клипа 1/1", joined)
        self.assertGreaterEqual(len(banners), 7)

    def test_extraction_is_announced_before_it_runs(self):
        self.stream()
        announced = next(index for index, value in enumerate(self.log)
                         if value == "yield")  # первый yield уже показал шаг 1
        self.assertEqual(announced, 0)
        extract_at = self.log.index("extract_audio")
        self.assertGreater(extract_at, 0, "аудио извлекается после первого статуса")

    def test_render_starts_after_the_plate_is_shown(self):
        self.stream()
        render_at = self.log.index("render")
        self.assertIn("yield", self.log[:render_at])
        self.assertGreaterEqual(self.log.count("yield"), 5)


class WhisperSpeedTests(unittest.TestCase):
    def setUp(self):
        self.previous = app._WHISPER_MODEL
        app._WHISPER_MODEL = None

    def tearDown(self):
        app._WHISPER_MODEL = self.previous

    def test_model_gets_cpu_threads(self):
        with mock.patch.object(app, "WhisperModel") as model_cls:
            app.get_whisper_model()
        threads = model_cls.call_args.kwargs["cpu_threads"]
        self.assertGreaterEqual(threads, 4)
        self.assertEqual(threads, app.whisper_cpu_threads())

    def test_vad_filter_is_enabled(self):
        class FakeModel:
            kwargs = None

            def transcribe(self, path, **kwargs):
                FakeModel.kwargs = kwargs
                return iter([]), types.SimpleNamespace(duration=1.0)

        with mock.patch.object(app, "get_whisper_model", return_value=FakeModel()):
            app.transcribe_audio("a.wav")

        self.assertTrue(FakeModel.kwargs["vad_filter"])
        self.assertEqual(FakeModel.kwargs["vad_parameters"]["min_silence_duration_ms"], 500)
        self.assertTrue(FakeModel.kwargs["word_timestamps"])


class HeartbeatTests(unittest.TestCase):
    def test_silent_long_task_keeps_streaming(self):
        def slow():
            time.sleep(1.0)
            return "готово"

        plates = []
        generator = app.run_with_heartbeat(slow, lambda elapsed: "плашка %.1f" % elapsed,
                                           interval=0.2)
        while True:
            try:
                value = next(generator)
            except StopIteration as stop:
                self.assertEqual(stop.value, "готово")
                break
            plates.append(value)

        self.assertGreaterEqual(len(plates), 2, "задача длиной 1 с должна дать heartbeat-и")
        self.assertTrue(all(plate.startswith("плашка ") for plate in plates))

    def test_task_error_is_re_raised(self):
        def boom():
            raise RuntimeError("сломалось")

        generator = app.run_with_heartbeat(boom, lambda elapsed: "плашка", interval=0.05)
        with self.assertRaises(RuntimeError):
            while True:
                next(generator)


class LaunchConfigTests(unittest.TestCase):
    def test_big_files_are_not_capped_and_reload_is_off(self):
        directory = os.path.join("C:\\", "repo", "output")
        kwargs = app.build_launch_kwargs(directory)
        self.assertIsNone(kwargs["max_file_size"])
        # в Gradio 6.32 у launch() нет флага reload: автоперезагрузка живёт только в CLI --watch
        self.assertFalse(kwargs.get("reload", False))
        self.assertEqual(kwargs["server_port"], 7860)
        self.assertEqual(kwargs["allowed_paths"], [directory])
        self.assertFalse(kwargs["share"])


if __name__ == "__main__":
    unittest.main()
