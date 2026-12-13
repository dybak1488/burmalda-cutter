"""Tests for the «Вебка сверху + 1:1 (блюр)» layout: FFmpeg graph and preview."""

import unittest
from unittest import mock

import numpy as np

import app

BLUR = app.LAYOUT_WEBCAM_SQUARE_BLUR


class BlurRenderCommandTests(unittest.TestCase):
    def render(self, **overrides):
        settings = dict(clip_format="9:16", crop_offset="Авто-трекинг",
                        layout_mode=BLUR, webcam_pos="Верхний левый угол",
                        webcam_height_pct=30)
        settings.update(overrides)
        with mock.patch.object(app, "run_ffmpeg_with_progress") as runner, \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "webcam_crop_box", return_value=(0, 0, 672, 358)), \
                mock.patch.object(app, "compute_horizontal_tracking_expression") as tracker:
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

    def filters(self, **overrides):
        cmd, _tracker = self.render(**overrides)
        self.assertIn("-filter_complex", cmd)
        self.assertNotIn("-vf", cmd)
        return cmd[cmd.index("-filter_complex") + 1]

    def test_backdrop_is_blurred_darkened_full_height_cover(self):
        filters = self.filters()
        self.assertIn("force_original_aspect_ratio=increase", filters)
        self.assertIn("crop=1080:1920", filters)
        self.assertIn("gblur=sigma=25", filters)
        self.assertIn("eq=brightness=-0.08", filters)
        self.assertIn("[bg]", filters)

    def test_webcam_sits_on_top_and_square_starts_under_it(self):
        filters = self.filters()
        webcam_h = app.webcam_block_height(1920, 30)
        self.assertEqual(webcam_h, 576)
        self.assertIn("[bg][webcam]overlay=0:0", filters)
        self.assertIn("[withcam][main]overlay=0:%d" % (webcam_h + app.SEPARATOR_HEIGHT),
                      filters)
        self.assertIn("[webcam]", filters)

    def test_game_picture_is_a_centred_one_to_one_square(self):
        filters = self.filters()
        self.assertIn("crop=w='min(iw,ih)':h='min(iw,ih)'", filters)
        self.assertIn("x='(iw-ow)/2':y='(ih-oh)/2'", filters)
        self.assertIn("scale=1080:1080", filters)
        self.assertNotIn("vstack", filters)

    def test_subtitles_are_burned_over_the_final_composition(self):
        filters = self.filters()
        self.assertIn("[comp]subtitles=", filters)
        self.assertIn("s.ass", filters)
        self.assertTrue(filters.endswith("[v]"))

    def test_tracking_is_not_used_for_the_blur_layout(self):
        _filters, tracker = self.render()
        tracker.assert_not_called()

    def test_wide_formats_ignore_the_blur_layout(self):
        cmd, _tracker = self.render(clip_format="1:1")
        self.assertNotIn("-filter_complex", cmd)
        self.assertIn("-vf", cmd)

    def test_vertical_stacked_layout_stays_unchanged(self):
        filters = self.filters(layout_mode=app.LAYOUT_WEBCAM_TOP)
        self.assertIn("[webcam][main]vstack=inputs=2", filters)
        self.assertNotIn("gblur=sigma=25", filters)


class BlurPreviewTests(unittest.TestCase):
    def cache(self, frame):
        return dict(frame=frame, source_size=(1920, 1080), second=5.0, faces={},
                    faces_size=None)

    def frame_with_webcam(self):
        """Blue 16:9 frame with the webcam zone painted red."""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        _zone, box = app.webcam_preview_geometry((1920, 1080), "9:16",
                                                 "Верхний левый угол", 30.0, 1.35)
        x, y, w, h = box
        frame[y:y + h, x:x + w] = (255, 0, 0)
        return frame, box

    def test_composition_has_webcam_square_and_blurred_bottom(self):
        frame, _box = self.frame_with_webcam()
        with mock.patch.object(app, "face_detection_available", return_value=False):
            _canvas, composition, status, _cache = app.redraw_preview(
                self.cache(frame), "9:16", BLUR, webcam_height_pct=30)
        self.assertEqual(composition.shape, (480, 270, 3))
        cam_h = round(480 * app.webcam_block_height(1920, 30) / 1920)
        seam = max(1, round(480 * app.SEPARATOR_HEIGHT / 1920))
        main_size = min(270, 480 - cam_h - seam)
        # webcam block on top (red)
        self.assertGreater(int(composition[cam_h // 2, 135, 0]), 200)
        self.assertLess(int(composition[cam_h // 2, 135, 2]), 60)
        # 1:1 game square under it (blue)
        middle = cam_h + seam + main_size // 2
        self.assertGreater(int(composition[middle, 135, 2]), 200)
        # bottom strip is the same picture, blurred and slightly darker
        bottom = composition[479, 135]
        self.assertLess(int(bottom[2]), 250)
        self.assertGreater(int(bottom[2]), 180)
        self.assertIn("1:1 (блюр)", status)

    def test_wide_format_falls_back_to_a_plain_preview(self):
        frame, _box = self.frame_with_webcam()
        with mock.patch.object(app, "face_detection_available", return_value=False):
            _canvas, composition, status, _cache = app.redraw_preview(
                self.cache(frame), "1:1", BLUR)
        self.assertEqual(composition.shape, (480, 480, 3))
        self.assertIn("отключена", status)


class BlurLayoutContractTests(unittest.TestCase):
    def test_presets_accept_the_new_layout(self):
        preset = app._normalise_preset({"layout_mode": BLUR})
        self.assertEqual(preset["layout_mode"], BLUR)

    def test_unknown_layout_still_falls_back(self):
        self.assertEqual(app._normalise_preset({"layout_mode": "Хаос"})["layout_mode"],
                         app.LAYOUT_PLAIN)

    def test_ui_dropdown_lists_the_new_mode(self):
        labels = [choice[0] if isinstance(choice, (tuple, list)) else choice
                  for choice in app.layout_mode.choices]
        self.assertEqual(labels, [app.LAYOUT_PLAIN, app.LAYOUT_WEBCAM_TOP, BLUR,
                                  app.LAYOUT_CENTER_16_9_BLUR,
                                  app.LAYOUT_RETENTION_RINGS,
                                  app.LAYOUT_WEBCAM_RETENTION_RINGS])
        self.assertFalse(app.layout_mode.filterable)


if __name__ == "__main__":
    unittest.main()
