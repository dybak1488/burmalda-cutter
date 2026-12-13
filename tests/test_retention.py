"""Процедурная «залипалка» (шарик в кольцах) и её режим компоновки."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import app
from moments.retention import render_rings_retention, render_rings_still


class RingsRenderTests(unittest.TestCase):
    def test_short_animation_is_a_valid_mp4(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        path = os.path.join(temp, "rings.mp4")
        render_rings_retention(path, 180, 320, 0.5, fps=15, seed=7,
                               ffmpeg_bin=app.FFMPEG_BIN)
        self.assertTrue(os.path.isfile(path))
        self.assertGreater(os.path.getsize(path), 2048)
        self.assertAlmostEqual(app.probe_video_duration(path), 0.5, delta=0.15)
        self.assertEqual(app.probe_video_size(path), (180, 320))

    def test_still_preview_is_dark_and_sized(self):
        frame = render_rings_still(180, 320, seed=3)
        self.assertEqual(frame.shape, (320, 180, 3))
        self.assertGreater(int(frame.max()), 60)          # neon arcs, not an empty fill
        self.assertLess(int(frame[0, 0].max()), 40)       # dark background


class RetentionLayoutTests(unittest.TestCase):
    def render(self, layout_mode=app.LAYOUT_RETENTION_RINGS, clip_format="9:16"):
        captured = {}

        def fake_rings(output_path, width, height, duration, **kwargs):
            captured["rings"] = (output_path, width, height, duration, kwargs)
            with open(output_path, "wb") as handle:
                handle.write(b"fake")

        def fake_run(cmd, duration, progress_cb=None):
            captured["cmd"] = cmd
            if cmd.count("-i") > 1:
                second_input = cmd.index("-i", cmd.index("-i") + 1) + 1
                captured["exists_during_run"] = os.path.isfile(cmd[second_input])

        with mock.patch.object(app, "render_rings_retention", side_effect=fake_rings), \
                mock.patch.object(app, "run_ffmpeg_with_progress", side_effect=fake_run), \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "measure_loudness", return_value=None):
            app.render_clip_ffmpeg("v.mp4", 0.0, 10.0, "s.ass", "out.mp4",
                                   clip_format=clip_format, layout_mode=layout_mode,
                                   crop_offset="Центр")
        return captured

    def test_retention_layout_gets_its_own_ffmpeg_branch(self):
        captured = self.render()
        path, width, height, duration, kwargs = captured["rings"]
        self.assertTrue(path.endswith(".mp4"))
        self.assertEqual((width, duration), (1080, 10.0))
        self.assertEqual(height, app.retention_split_height(1920)[1])

        cmd = captured["cmd"]
        self.assertEqual(cmd.count("-i"), 2)
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("[1:v]", graph)
        self.assertIn("vstack=inputs=2", graph)
        self.assertIn("subtitles=", graph)
        self.assertLess(graph.index("subtitles="), graph.index("vstack"))
        self.assertTrue(captured["exists_during_run"])
        self.assertFalse(os.path.exists(path), "временный ret_mp4 должен удаляться")

    def test_ret_mp4_is_removed_even_when_render_fails(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        created = []

        def fake_rings(output_path, *args, **kwargs):
            created.append(output_path)
            with open(output_path, "wb") as handle:
                handle.write(b"fake")

        with mock.patch.object(app, "render_rings_retention", side_effect=fake_rings), \
                mock.patch.object(app, "run_ffmpeg_with_progress",
                                  side_effect=RuntimeError("boom")), \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "measure_loudness", return_value=None):
            with self.assertRaises(RuntimeError):
                app.render_clip_ffmpeg("v.mp4", 0.0, 3.0, "s.ass", "out.mp4",
                                       layout_mode=app.LAYOUT_RETENTION_RINGS,
                                       crop_offset="Центр")
        self.assertTrue(created)
        self.assertFalse(os.path.exists(created[0]))

    def test_split_is_even_and_fills_the_canvas(self):
        for target_h in (1920, 1350):
            main_h, ret_h = app.retention_split_height(target_h)
            self.assertEqual(main_h % 2, 0)
            self.assertEqual(ret_h % 2, 0)
            self.assertEqual(main_h + ret_h + app.SEPARATOR_HEIGHT, target_h)

    def test_wide_formats_ignore_the_retention_layout(self):
        captured = self.render(clip_format="1:1")
        self.assertNotIn("rings", captured)
        self.assertNotIn("-filter_complex", captured["cmd"])

    def test_preview_draws_the_rings_zone(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :] = (40, 80, 120)
        cache = dict(frame=frame, source_size=(1920, 1080), second=0, faces={})
        _, composition, status, _ = app.redraw_preview(
            cache, "9:16", app.LAYOUT_RETENTION_RINGS, "Центр")
        self.assertEqual(composition.shape[:2], (480, 270))
        self.assertIn("залипалка", status)
        self.assertGreater(int(composition[380:].max()), 60)   # neon arcs in the panel

    def test_layout_is_available_in_ui_and_presets(self):
        labels = [choice[0] if isinstance(choice, (tuple, list)) else choice
                  for choice in app.layout_mode.choices]
        self.assertIn(app.LAYOUT_RETENTION_RINGS, labels)
        self.assertEqual(app._normalise_preset(
            {"layout_mode": app.LAYOUT_RETENTION_RINGS})["layout_mode"],
            app.LAYOUT_RETENTION_RINGS)


if __name__ == "__main__":
    unittest.main()
