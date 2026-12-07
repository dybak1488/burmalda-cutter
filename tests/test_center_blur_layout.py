"""Tests for the «16:9 по центру (блюр)» layout: FFmpeg graph and preview."""

import unittest
from unittest import mock

import numpy as np

import app

CENTER = app.LAYOUT_CENTER_16_9_BLUR


class CenterBlurRenderTests(unittest.TestCase):
    def render(self, **overrides):
        settings = dict(clip_format="9:16", crop_offset="Авто-трекинг",
                        layout_mode=CENTER)
        settings.update(overrides)
        with mock.patch.object(app, "run_ffmpeg_with_progress") as runner, \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "webcam_crop_box") as crop, \
                mock.patch.object(app, "compute_horizontal_tracking_expression") as tracker:
            app.render_clip_ffmpeg(
                "v.mp4", 0.0, 10.0, "s.ass", "out.mp4",
                clip_format=settings["clip_format"],
                crop_offset=settings["crop_offset"],
                layout_mode=settings["layout_mode"])
        return runner.call_args[0][0], tracker, crop

    def filters(self, **overrides):
        cmd, _tracker, _crop = self.render(**overrides)
        self.assertIn("-filter_complex", cmd)
        self.assertNotIn("-vf", cmd)
        return cmd[cmd.index("-filter_complex") + 1]

    def test_backdrop_is_a_blurred_darkened_full_canvas(self):
        filters = self.filters()
        self.assertIn("[0:v]scale=1080:1920:force_original_aspect_ratio=increase", filters)
        self.assertIn("crop=1080:1920", filters)
        self.assertIn("gblur=sigma=25", filters)
        self.assertIn("eq=brightness=-0.08", filters)
        self.assertIn("[bg]", filters)

    def test_game_picture_is_a_centred_sixteen_by_nine_band(self):
        filters = self.filters()
        main_h = int(round(1080 / app.LAYOUT_CENTER_ASPECT))
        main_h -= main_h % 2
        self.assertEqual(main_h, 608)
        self.assertIn("[0:v]scale=1080:%d:force_original_aspect_ratio=decrease" % main_h,
                      filters)
        self.assertIn("[bg][main]overlay=0:(H-h)/2", filters)
        self.assertIn("[main]", filters)
        self.assertNotIn("[webcam]", filters)

    def test_subtitles_are_burned_over_the_final_composition(self):
        filters = self.filters()
        self.assertIn("[comp]subtitles=", filters)
        self.assertIn("s.ass", filters)
        self.assertTrue(filters.endswith("[v]"))

    def test_four_by_five_also_gets_the_centred_band(self):
        filters = self.filters(clip_format="4:5")
        self.assertIn("scale=1080:608", filters)
        self.assertIn("[comp]subtitles=", filters)

    def test_tracking_and_webcam_detection_are_not_used(self):
        _cmd, tracker, crop = self.render()
        tracker.assert_not_called()
        crop.assert_not_called()

    def test_wide_formats_fall_back_to_a_plain_crop(self):
        for clip_format in ("1:1", "16:9"):
            with self.subTest(clip_format=clip_format):
                cmd, _tracker, _crop = self.render(clip_format=clip_format)
                self.assertNotIn("-filter_complex", cmd)
                self.assertIn("-vf", cmd)


class CenterBlurPreviewTests(unittest.TestCase):
    SRC = (1920, 1080)

    def cache(self):
        """Red source frame with a green horizontal stripe across the middle."""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :, 0] = 255
        frame[510:570, :] = (0, 220, 0)
        return dict(frame=frame, source_size=self.SRC, second=5.0, faces={},
                    faces_size=None)

    def test_preview_shows_the_centred_band_over_a_darkened_backdrop(self):
        with mock.patch.object(app, "face_detection_available", return_value=False):
            _canvas, composition, status, _cache = app.redraw_preview(
                self.cache(), "9:16", CENTER)
        self.assertEqual(composition.shape, (480, 270, 3))
        # the 16:9 band occupies the middle of the canvas with untouched colours
        band = composition[240, 135]
        self.assertGreater(int(band[1]), 200)
        self.assertLess(int(band[0]), 40)
        # the backdrop above and below is the same picture, blurred and darkened
        for row in (10, 470):
            backdrop = composition[row, 135]
            self.assertLess(int(backdrop[0]), 250)
            self.assertGreater(int(backdrop[0]), 220)
        self.assertIn("16:9", status)
        self.assertIn("по центру", status)

    def test_wide_format_falls_back_to_a_plain_preview(self):
        with mock.patch.object(app, "face_detection_available", return_value=False):
            _canvas, composition, status, _cache = app.redraw_preview(
                self.cache(), "1:1", CENTER)
        self.assertEqual(composition.shape, (480, 480, 3))
        self.assertIn("отключена", status)


class CenterBlurContractTests(unittest.TestCase):
    def test_presets_accept_the_new_layout(self):
        preset = app._normalise_preset({"layout_mode": CENTER})
        self.assertEqual(preset["layout_mode"], CENTER)

    def test_unknown_layout_still_falls_back(self):
        self.assertEqual(app._normalise_preset({"layout_mode": "Хаос"})["layout_mode"],
                         app.LAYOUT_PLAIN)

    def test_ui_dropdown_lists_the_new_mode(self):
        labels = [choice[0] if isinstance(choice, (tuple, list)) else choice
                  for choice in app.layout_mode.choices]
        self.assertIn(CENTER, labels)
        self.assertFalse(app.layout_mode.filterable)


if __name__ == "__main__":
    unittest.main()
