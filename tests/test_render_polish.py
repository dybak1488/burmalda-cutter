"""Тесты визуального и производительного полиша рендера.

FFmpeg здесь не запускается: команда собирается и проверяется через подмену
run_ffmpeg_with_progress, поэтому тесты остаются быстрыми и работают без бинарника.
"""

import types
import unittest
from unittest import mock

import numpy as np

import app


class TrackFacesTests(unittest.TestCase):
    def setUp(self):
        self.src = (1920, 1080)
        self.box = app.webcam_base_box(self.src, "Верхний левый угол", 1080, 576)

    def face(self, x, y, w=200, h=200):
        return [float(x), float(y), float(w), float(h), 0.9]

    def test_face_inside_the_webcam_zone_is_ignored(self):
        # tracking frames are 640x360, so source pixels are x3
        overlay = self.face(10, 10)          # centre (330, 330) -> inside the corner box
        gameplay = self.face(400, 10)        # centre (1500, 330) -> outside
        kept = app._track_faces([overlay, gameplay], src_size=self.src, exclude_box=self.box)
        self.assertEqual(kept, [gameplay])

    def test_tiny_faces_are_ignored(self):
        tiny = self.face(400, 10, w=20, h=20)
        self.assertEqual(app._track_faces([tiny], src_size=self.src, exclude_box=self.box), [])

    def test_without_exclude_box_every_big_face_counts(self):
        faces = [self.face(10, 10), self.face(400, 10)]
        self.assertEqual(len(app._track_faces(faces, src_size=self.src)), 2)

    def test_box_is_the_selected_webcam_position(self):
        left = app.webcam_base_box(self.src, "Верхний левый угол", 1080, 576)
        right = app.webcam_base_box(self.src, "Верхний правый угол", 1080, 576)
        self.assertEqual(left[0], 0)
        self.assertGreater(right[0], 0)

    def test_centre_mapping_uses_the_source_size(self):
        centre = app._face_centre_in_source(self.face(10, 10), self.src)
        self.assertAlmostEqual(centre[0], 330.0)
        self.assertAlmostEqual(centre[1], 330.0)


class TrackingExpressionTests(unittest.TestCase):
    def test_overlay_zone_is_passed_to_the_tracker(self):
        with mock.patch.object(app, "face_center_track", return_value=[]) as tracker, \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)):
            expr = app.compute_horizontal_tracking_expression(
                "v.mp4", 0.0, 10.0, webcam_pos="Верхний левый угол",
                target_w=1080, webcam_h=576)

        self.assertEqual(expr, "(iw-ow)/2")     # no samples -> centred crop
        kwargs = tracker.call_args.kwargs
        self.assertEqual(kwargs["exclude_box"],
                         app.webcam_base_box((1920, 1080), "Верхний левый угол", 1080, 576))
        self.assertEqual(kwargs["src_size"], (1920, 1080))

    def test_without_webcam_position_nothing_is_excluded(self):
        with mock.patch.object(app, "face_center_track", return_value=[]) as tracker, \
                mock.patch.object(app, "probe_video_size") as prober:
            app.compute_horizontal_tracking_expression("v.mp4", 0.0, 10.0)

        self.assertIsNone(tracker.call_args.kwargs["exclude_box"])
        prober.assert_not_called()


class RenderCommandTests(unittest.TestCase):
    def render(self, **overrides):
        settings = dict(
            clip_format="9:16",
            crop_offset="Авто-трекинг",
            layout_mode="Вебка сверху",
            webcam_pos="Верхний левый угол",
            webcam_height_pct=30,
        )
        settings.update(overrides)
        with mock.patch.object(app, "run_ffmpeg_with_progress") as runner, \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "webcam_crop_box", return_value=(0, 0, 672, 358)), \
                mock.patch.object(app, "compute_horizontal_tracking_expression",
                                  return_value="TRACK_EXPR") as tracker:
            app.render_clip_ffmpeg(
                "v.mp4", 0.0, 10.0, "s.ass", "out.mp4",
                clip_format=settings["clip_format"],
                crop_offset=settings["crop_offset"],
                layout_mode=settings["layout_mode"],
                webcam_pos=settings["webcam_pos"],
                webcam_height_pct=settings["webcam_height_pct"],
                webcam_zoom=1.35, webcam_offset_x=0.0, webcam_offset_y=0.0,
                webcam_face_center=False)
        return runner.call_args[0][0], tracker

    def test_webcam_layout_keeps_the_main_picture_centred(self):
        cmd, tracker = self.render()
        tracker.assert_not_called()
        filters = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("x='(iw-ow)/2'", filters)
        self.assertNotIn("clip(", filters)

    def test_separator_band_keeps_the_exact_target_height(self):
        cmd, _tracker = self.render()
        filters = cmd[cmd.index("-filter_complex") + 1]
        webcam_h = 1920 * 30 // 100
        main_h = 1920 - webcam_h - app.SEPARATOR_HEIGHT
        self.assertIn("pad=%d:%d:0:%d:color=%s" % (1080, main_h + app.SEPARATOR_HEIGHT,
                                                   app.SEPARATOR_HEIGHT, app.SEPARATOR_COLOR),
                      filters)
        self.assertIn("[webcam][main]vstack=inputs=2", filters)
        self.assertEqual(webcam_h + main_h + app.SEPARATOR_HEIGHT, 1920)

    def test_normal_layout_tracks_and_has_no_separator(self):
        cmd, tracker = self.render(layout_mode="Обычный кроп")
        tracker.assert_called_once()
        self.assertEqual(tracker.call_args.kwargs["webcam_pos"], "Верхний левый угол")
        vf = cmd[cmd.index("-vf") + 1]
        self.assertIn("x='TRACK_EXPR'", vf)
        self.assertNotIn("pad=", vf)

    def test_render_uses_veryfast_preset(self):
        for layout in ("Вебка сверху", "Обычный кроп"):
            cmd, _tracker = self.render(layout_mode=layout)
            self.assertEqual(cmd[cmd.index("-preset") + 1], "veryfast", layout)

    def test_separator_is_four_pixels_of_dark_navy(self):
        self.assertEqual(app.SEPARATOR_HEIGHT, 4)
        self.assertEqual(app.SEPARATOR_COLOR, "0x0f172a")


class WhisperPromptTests(unittest.TestCase):
    class FakeModel:
        def __init__(self):
            self.kwargs = None
            self.calls = 0

        def transcribe(self, wav_path, **kwargs):
            self.calls += 1
            self.kwargs = kwargs
            return iter([]), types.SimpleNamespace(duration=1.5)

    def setUp(self):
        app.STOP_EVENT.clear()
        self.model = self.FakeModel()

    def test_initial_prompt_is_sent_to_whisper(self):
        with mock.patch.object(app, "get_whisper_model", return_value=self.model):
            words, segments, duration = app.transcribe_audio("a.wav")

        self.assertEqual(words, [])
        self.assertEqual(segments, [])
        self.assertEqual(duration, 1.5)
        self.assertEqual(self.model.kwargs["initial_prompt"], app.WHISPER_INITIAL_PROMPT)
        self.assertIn("клатч", self.model.kwargs["initial_prompt"])
        self.assertTrue(self.model.kwargs["word_timestamps"])

    def test_language_still_wins_over_the_default(self):
        with mock.patch.object(app, "get_whisper_model", return_value=self.model):
            app.transcribe_audio("a.wav", language="en")
        self.assertEqual(self.model.kwargs["language"], "en")

    def test_auto_language_passes_none(self):
        with mock.patch.object(app, "get_whisper_model", return_value=self.model):
            app.transcribe_audio("a.wav", language=None)
        self.assertIsNone(self.model.kwargs["language"])

    def test_prompt_is_part_of_the_analysis_signature(self):
        self.assertIn("prompt=%s" % app._prompt_key(), app.analysis_signature())


if __name__ == "__main__":
    unittest.main()
