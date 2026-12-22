"""Процедурная «залипалка» (шарик в кольцах) и её режим компоновки."""

import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import app
from moments.retention import RETENTION_STYLES, render_rings_retention, render_rings_still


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


class WebcamRetentionLayoutTests(unittest.TestCase):
    def render(self, clip_format="9:16", face_center=False, face_point=None,
               detector=True):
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
                mock.patch.object(app, "measure_loudness", return_value=None), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "webcam_crop_box", return_value=(0, 0, 672, 358)), \
                mock.patch.object(app, "find_webcam_face", return_value=face_point) as finder, \
                mock.patch.object(app, "face_detection_available", return_value=detector):
            app.render_clip_ffmpeg(
                "v.mp4", 0.0, 10.0, "s.ass", "out.mp4",
                clip_format=clip_format, crop_offset="Центр",
                layout_mode=app.LAYOUT_WEBCAM_RETENTION_RINGS,
                webcam_pos="Верхний левый угол", webcam_height_pct=30,
                webcam_zoom=1.35, webcam_offset_x=0.0, webcam_offset_y=0.0,
                webcam_face_center=face_center)
        return captured, finder

    def test_webcam_is_stacked_over_the_rings(self):
        captured, _finder = self.render()
        path, width, height, duration, _kwargs = captured["rings"]
        main_h, ret_h = app.retention_split_height(1920)
        self.assertEqual((width, duration), (1080, 10.0))
        self.assertEqual(height, ret_h)

        cmd = captured["cmd"]
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("[0:v]crop=672:358:0:0,scale=1080:%d,setsar=1[webcam]" % main_h,
                      graph)
        self.assertIn("[webcam]pad=1080:%d:0:0:color=%s,subtitles="
                      % (main_h + app.SEPARATOR_HEIGHT, app.SEPARATOR_COLOR), graph)
        self.assertIn("[1:v]", graph)
        self.assertIn("vstack=inputs=2", graph)
        self.assertLess(graph.index("subtitles="), graph.index("vstack"))
        self.assertTrue(captured["exists_during_run"])
        self.assertFalse(os.path.exists(path), "временный ret_mp4 должен удаляться")

    def test_face_search_uses_the_whole_top_zone(self):
        captured, finder = self.render(face_center=True, face_point=(600, 300))
        args = finder.call_args[0]
        self.assertEqual(args[3], 1080)
        self.assertEqual(args[4], app.retention_split_height(1920)[0])
        graph = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
        self.assertIn("[webcam]", graph)

    def test_missing_face_falls_back_to_the_plain_retention_layout(self):
        captured, _finder = self.render(face_center=True, face_point=None,
                                        detector=True)
        graph = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
        self.assertNotIn("[webcam]", graph)
        self.assertIn("crop=w='min(iw", graph)
        self.assertIn("vstack=inputs=2", graph)

    def test_wide_formats_ignore_the_hybrid_layout(self):
        captured, _finder = self.render(clip_format="1:1")
        self.assertNotIn("rings", captured)
        self.assertNotIn("-filter_complex", captured["cmd"])

    def test_preview_draws_the_webcam_box_and_the_rings_panel(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :] = (40, 80, 120)
        box = app.webcam_crop_box((1920, 1080), "Верхний левый угол", 1080,
                                  app.retention_split_height(1920)[0], 1.35)
        x, y, w, h = box
        frame[y:y + h, x:x + w] = (255, 0, 0)
        cache = dict(frame=frame, source_size=(1920, 1080), second=0, faces={})
        with mock.patch.object(app, "face_detection_available", return_value=False):
            canvas, composition, status, _cache = app.redraw_preview(
                cache, "9:16", app.LAYOUT_WEBCAM_RETENTION_RINGS,
                webcam_pos="Верхний левый угол", webcam_height_pct=30,
                webcam_zoom=1.35)

        yellow = np.array(app.PREVIEW_BOX_COLOR, dtype=np.uint8)
        self.assertTrue((canvas == yellow).all(axis=2).any(), "жёлтая рамка захвата")
        self.assertEqual(composition.shape[:2], (480, 270))
        self.assertIn("вебка + залипалка", status)
        # cropped webcam (red) fills the top zone
        self.assertGreater(int(composition[40, 135, 0]), 200)
        self.assertLess(int(composition[40, 135, 2]), 60)
        # neon rings below the separator
        self.assertGreater(int(composition[380:].max()), 60)

    def test_hybrid_layout_is_available_in_ui_and_presets(self):
        labels = [choice[0] if isinstance(choice, (tuple, list)) else choice
                  for choice in app.layout_mode.choices]
        self.assertIn(app.LAYOUT_WEBCAM_RETENTION_RINGS, labels)
        self.assertEqual(app._normalise_preset(
            {"layout_mode": app.LAYOUT_WEBCAM_RETENTION_RINGS})["layout_mode"],
            app.LAYOUT_WEBCAM_RETENTION_RINGS)


class RetentionStyleTests(unittest.TestCase):
    STYLES = ("rings", "tunnel", "countdown", "multiplier")

    def test_registry_has_four_friendly_names(self):
        self.assertEqual(set(RETENTION_STYLES), set(self.STYLES))
        self.assertEqual(app.retention_style_key(RETENTION_STYLES["tunnel"]), "tunnel")
        self.assertEqual(app.retention_style_key("хаос"), "rings")
        self.assertIn(app.PRESET_FALLBACKS["retention_style"], RETENTION_STYLES.values())

    def test_every_style_renders_a_still_frame(self):
        for style in self.STYLES:
            with self.subTest(style=style):
                frame = render_rings_still(180, 320, phase=0.4, seed=5, style=style)
                self.assertEqual(frame.shape, (320, 180, 3))
                self.assertGreater(int(frame.max()), 60)      # something neon is drawn
                self.assertLess(int(frame[0, 0].max()), 60)  # dark background corner

    def test_every_style_encodes_a_short_mp4(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        for style in self.STYLES:
            with self.subTest(style=style):
                path = os.path.join(temp, style + ".mp4")
                render_rings_retention(path, 180, 320, 0.4, fps=10, seed=4,
                                       ffmpeg_bin=app.FFMPEG_BIN, style=style)
                self.assertGreater(os.path.getsize(path), 1024)
                self.assertEqual(app.probe_video_size(path), (180, 320))

    def test_multiplier_glass_is_a_stained_glass_sheet(self):
        from moments import retention as retention_module
        _arcs, _chips, glass = retention_module._make_multiplier_world(
            np.random.default_rng(3), 360, 640)
        self.assertGreaterEqual(len(glass), 30)
        self.assertLessEqual(len(glass), 35)
        for fragment in glass:
            self.assertEqual(fragment["state"], "intact")
            self.assertEqual(fragment["cracks"], [])
            self.assertGreaterEqual(fragment["alpha"], 0.34)
            self.assertLessEqual(fragment["alpha"], 0.36)
            self.assertGreater(fragment["area"], 0.0)
            for x, _y in fragment["points"]:
                self.assertGreaterEqual(x, 180.0 - 1e-6)   # only the right half

    def test_intact_glass_has_no_grid_or_edge_lines(self):
        """The hidden shard grid must not show until a ball cracks the sheet."""
        from moments import retention as retention_module
        _arcs, _chips, glass = retention_module._make_multiplier_world(
            np.random.default_rng(3), 360, 640)
        for fragment in glass:
            self.assertEqual(retention_module._glass_edge_alpha(fragment), 0)
        frame = np.zeros((640, 360, 3), dtype=np.uint8)
        frame = retention_module._draw_glass(frame, glass, 1.0, 360, 640)
        right = frame[:, 183:]          # skip the bright centre seam at x == 180
        inside = right[np.any(right > 0, axis=2)]
        self.assertGreater(inside.size, 0)
        self.assertLess(int(inside.max()), 150,
                        "на целом стекле видны белые линии сетки")

    def test_multiplier_glass_cracks_then_falls(self):
        from moments import retention as retention_module
        rng = np.random.default_rng(1)
        _arcs, _chips, glass = retention_module._make_multiplier_world(rng, 360, 640)
        fragment = glass[0]
        ball = {"vx": 30.0, "vy": 120.0,
                "x": fragment["origin"][0], "y": fragment["origin"][1]}
        self.assertEqual(retention_module._hit_glass_fragment(fragment, ball, rng, 640.0, 1.0),
                         "cracked")
        self.assertTrue(fragment["cracks"])
        self.assertEqual(retention_module._hit_glass_fragment(fragment, ball, rng, 640.0, 2.0),
                         "falling")
        self.assertGreater(fragment["vy"], 0.0)
        self.assertNotEqual(fragment["spin"], 0.0)
        self.assertEqual(retention_module._hit_glass_fragment(fragment, ball, rng, 640.0, 3.0),
                         None)

    def test_multiplier_glass_restores_after_breaking(self):
        from moments import retention as retention_module
        states = list(retention_module._simulate_multiplier(
            540, 360, 400, 30, np.random.default_rng(9)))
        ratios = [retention_module._glass_broken_ratio(state["glass"]) for state in states]
        first_broken = next(index for index, ratio in enumerate(ratios) if ratio > 0.8)
        first_reset = next(index for index, state in enumerate(states)
                           if state["glass_fade"] < 0.5)
        self.assertGreaterEqual(first_reset, first_broken + 50)   # ~2 seconds pause
        self.assertLessEqual(first_reset, first_broken + 70)
        reset_state = states[first_reset]
        self.assertGreaterEqual(len(reset_state["glass"]), 30)
        self.assertLessEqual(len(reset_state["glass"]), 35)
        self.assertTrue(any(all(fragment["state"] == "intact"
                                for fragment in state["glass"])
                            for state in states[first_broken:first_reset + 5]))

    def test_multiplier_bowl_chips_and_left_start_trajectory(self):
        from moments import retention as retention_module
        width, height = 360, 640
        cx, cy = width / 2.0, height / 2.0
        r_max = min(width, height) * 0.45
        arcs, chips, _glass = retention_module._make_multiplier_world(
            np.random.default_rng(4), width, height)
        self.assertEqual(len(arcs), 6)
        radii = [arc["radius"] for arc in arcs]
        self.assertEqual(radii, sorted(radii))
        for arc in arcs:
            self.assertEqual(arc["span"], 195.0, "чаша должна быть почти полукольцом")
            self.assertEqual(arc["start"], 352.5)
            self.assertEqual(arc["speed"], 0.0, "чаша должна быть неподвижной")
        self.assertAlmostEqual(radii[0], r_max * 0.24, delta=1.0)
        self.assertAlmostEqual(radii[-1], r_max * 0.82, delta=1.0)
        corridor = (radii[-1] - radii[0]) / 5.0
        self.assertAlmostEqual(corridor, r_max * 0.116, delta=1.0)

        self.assertEqual(len(chips), 5)
        first = chips[0]
        self.assertEqual(first["label"], "x3")
        self.assertFalse(first["hidden"], "первый x3 должен быть открыт")
        self.assertTrue(first["revealed"])
        self.assertAlmostEqual(first["x"], cx + r_max * 0.08, delta=1.0)
        self.assertAlmostEqual(first["y"], cy + r_max * 0.65, delta=1.0)
        ladder = chips[1:]
        self.assertEqual([chip["label"] for chip in ladder],
                         ["x3", "x4", "x5", "x6"])
        for chip in ladder:
            self.assertTrue(chip["hidden"], "лестница множителей живёт за стеклом")
            self.assertFalse(chip["revealed"])
            self.assertGreater(chip["x"], cx, "бонусы должны быть в правой половине")
        self.assertTrue(all(a["x"] <= b["x"] and a["y"] >= b["y"]
                            for a, b in zip(ladder, ladder[1:])),
                        "лестница должна подниматься вправо-вверх")

        ball = retention_module._multiplier_ball(
            np.random.default_rng(3), width, height, float(min(width, height)))
        self.assertAlmostEqual(ball["x"], cx - r_max * 0.76, places=5)
        self.assertAlmostEqual(ball["y"], cy - r_max * 0.42, places=5)
        self.assertGreater(ball["vx"], 0.0, "стартовый бросок идёт вправо")
        self.assertGreater(ball["vy"], 0.0, "стартовый бросок идёт вниз")
        self.assertGreater(ball["vy"], ball["vx"],
                           "шарик должен катиться вниз по внешнему каналу")

        states = list(retention_module._simulate_multiplier(
            540, 360, 400, 30, np.random.default_rng(9)))
        first_state = states[0]
        self.assertEqual(len(first_state["balls"]), 1,
                         "в арене должен стартовать ровно один шар")
        start = first_state["balls"][0]
        self.assertGreater(start["vx"], 0.0)
        self.assertGreater(start["vy"], 0.0)
        early = states[8]
        later_ball = early["balls"][0]
        self.assertGreater(later_ball["x"], start["x"],
                           "шар должен уходить вправо")
        self.assertGreater(later_ball["y"], start["y"],
                           "шар должен прокатиться вниз к шести часам")

        split_frame = next((index for index, state in enumerate(states)
                            if len(state["balls"]) > 1), None)
        self.assertIsNotNone(split_frame, "первый x3 не сработал")
        self.assertLess(split_frame, 90,
                        "первый x3 должен сработать на нижней дуге")
        split_state = states[split_frame]
        self.assertTrue(any(ball["vx"] < 0.0 and ball["vy"] < 0.0
                            for ball in split_state["balls"]),
                        "после множителя шар должен уйти вверх-влево")
        self.assertLess(states[-1]["multipliers"][0]["charges"], 6,
                        "нижний x3 должен быть израсходован")

        reveal_frame = next(
            (index for index, state in enumerate(states)
             if any(chip["hidden"] and chip["revealed"]
                    for chip in state["multipliers"])), None)
        self.assertIsNotNone(reveal_frame, "стекло не открыло бонусные множители")
        self.assertTrue(any(retention_module._glass_broken_ratio(state["glass"]) > 0.8
                            for state in states),
                        "умножившиеся шары не пробили витраж")

    def test_multiplier_balls_never_escape_the_arena(self):
        from moments import retention as retention_module
        width, height = 180, 320
        arena = retention_module._max_radius(width, height)
        states = retention_module._simulate_multiplier(
            width, height, 240, 30, np.random.default_rng(11))
        checked = 0
        for state in states:
            self.assertLessEqual(len(state["balls"]),
                                 retention_module.MAX_MULTIPLIER_BALLS)
            self.assertLessEqual(len(state["balls"]), 30)
            for ball in state["balls"]:
                checked += 1
                distance = math.hypot(ball["x"] - width / 2.0,
                                      ball["y"] - height / 2.0)
                self.assertTrue(math.isfinite(distance))
                self.assertLessEqual(distance, arena + 1e-6,
                                     "шарик вылетел за пределы R_max")
        self.assertGreater(checked, 0)

    def test_default_fps_is_thirty(self):
        import inspect
        from moments import retention as retention_module
        self.assertEqual(retention_module.RETENTION_FPS, 30)
        signature = inspect.signature(retention_module.render_rings_retention)
        self.assertEqual(signature.parameters["fps"].default, 30)

    def test_countdown_erodes_its_donut_mask(self):
        from moments import retention as retention_module
        states = list(retention_module._simulate_countdown(
            360, 640, 180, 60, np.random.default_rng(5)))
        first, last = states[0], states[-1]
        self.assertEqual(first["count"], retention_module.COUNTDOWN_START)
        self.assertEqual(first["ring"]["outer"],
                         retention_module._max_radius(360, 640))
        self.assertAlmostEqual(first["ring"]["inner"],
                               first["ring"]["outer"] * 0.48, delta=1e-6)
        self.assertGreater(last["mask_true"], 0)
        self.assertLess(last["mask_true"], first["mask_true"],
                        "стенка не стирается при ударах")
        self.assertLess(last["ring_coverage"], first["ring_coverage"])
        self.assertLess(last["count"], retention_module.COUNTDOWN_START)
        initial = np.count_nonzero(retention_module._countdown_mask(
            360, 640, first["ring"]))
        self.assertGreater(initial, 40000)
        self.assertLess(np.count_nonzero(last["mask"]), initial)
        self.assertTrue(any(state["erased_new"] for state in states))

    def test_countdown_ball_stays_inside_r_max(self):
        from moments import retention as retention_module
        width, height = 180, 320
        arena = retention_module._max_radius(width, height)
        states = list(retention_module._simulate_countdown(
            width, height, 180, 60, np.random.default_rng(6)))
        for state in states:
            ball = state["ball"]
            distance = math.hypot(ball["x"] - width / 2.0,
                                  ball["y"] - height / 2.0)
            self.assertLessEqual(distance, arena + 1e-6)

    def test_tunnel_has_42_degree_spiral_rings_and_gets_eaten(self):
        from moments import retention as retention_module
        rng = np.random.default_rng(7)
        rings = retention_module._make_tunnel(rng, 640.0)
        self.assertGreaterEqual(len(rings), 26)
        self.assertLessEqual(len(rings), 28)
        for ring in rings:
            self.assertAlmostEqual(ring["gap_width"], 42.0,
                                   msg="вырез кольца должен быть 42°")
        radii = [ring["radius"] for ring in rings]
        self.assertEqual(radii, sorted(radii))
        self.assertAlmostEqual(radii[0], 640.0 * 0.45 * 0.24, delta=1.0)
        self.assertAlmostEqual(radii[-1], 640.0 * 0.45, delta=1.0)
        offsets = [(rings[index + 1]["gap_base"] - rings[index]["gap_base"]) % 360.0
                   for index in range(len(rings) - 1)]
        self.assertTrue(all(abs(offset - 12.0) < 1e-6 for offset in offsets),
                        "кольца должны сдвигаться ровно на 12°, образуя спираль")
        speeds = [ring["speed"] for ring in rings]
        self.assertTrue(all(speed > 0.0 for speed in speeds)
                        or all(speed < 0.0 for speed in speeds))
        self.assertAlmostEqual(abs(speeds[0]), 32.0, delta=0.5)
        self.assertAlmostEqual(abs(speeds[-1]), 18.0, delta=0.5)
        self.assertTrue(all(abs(a) >= abs(b) for a, b in zip(speeds, speeds[1:])),
                        "внутренние кольца должны вращаться быстрее внешних")
        inner, outer = rings[0]["color"], rings[-1]["color"]
        self.assertGreater(min(inner), 200)         # inner rings are white/cyan
        self.assertGreater(outer[0], outer[1])      # outer rings burn red/coral

        states = list(retention_module._simulate_loop(
            360, 640, 120, 60, np.random.default_rng(5),
            retention_module._make_tunnel, "tunnel"))
        destroyed = len(states[0]["rings"]) - len(states[-1]["rings"])
        self.assertGreaterEqual(destroyed, 2,
                                "за 2 секунды шарик должен пробить минимум два кольца")
        flips = sum(1 for previous, state in zip(states, states[1:])
                    if len(state["rings"]) < len(previous["rings"]))
        self.assertGreaterEqual(flips, 2)
        for previous, state in zip(states, states[1:]):
            if len(state["rings"]) < len(previous["rings"]):
                self.assertNotEqual(state["spin_dir"], previous["spin_dir"],
                                    "после пробития кольца вращение должно "
                                    "разворачиваться")
        base_speed = retention_module._tunnel_base_speed(360.0)
        self.assertAlmostEqual(base_speed, 360.0 * 0.45 * 1.1, delta=1e-9)
        launched = {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0}
        retention_module._launch_tunnel_ball(
            launched, np.random.default_rng(1), 180.0, 320.0, rings, 360.0)
        self.assertAlmostEqual(math.hypot(launched["vx"], launched["vy"]),
                               base_speed, delta=1e-9,
                               msg="стартовая скорость должна быть 1.1 R_max/с")
        travelled = max(math.hypot(state["ball"]["x"] - 180,
                                   state["ball"]["y"] - 320)
                        for state in states)
        self.assertGreater(travelled, 25.0,
                           "шарик не должен висеть в центре без движения")
        for state in states:
            ball = state["ball"]
            distance = math.hypot(ball["x"] - 180, ball["y"] - 320)
            self.assertLessEqual(distance,
                                 retention_module._max_radius(360, 640) + 1e-6)

    def test_counter_and_multiplier_labels_ignore_system_fonts(self):
        from moments import retention as retention_module
        for text in ("437", "500", "x2", "x3", "x4"):
            label = retention_module._label_rgba(text, 48, (255, 255, 255))
            self.assertGreater(int(label[..., 3].max()), 0, "текст %r не нарисовался" % text)
        counter = render_rings_still(360, 640, seed=9, style="countdown")
        self.assertGreater(int(counter[240:400, 100:260].max()), 80)
        chips = render_rings_still(360, 640, seed=2, style="multiplier")
        self.assertGreater(int(chips.max()), 100)

    def test_preview_redraws_when_the_style_changes(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :] = (40, 80, 120)
        cache = dict(frame=frame, source_size=(1920, 1080), second=0, faces={})
        compositions = {}
        for style in self.STYLES:
            _canvas, composition, status, _cache = app.redraw_preview(
                cache, "9:16", app.LAYOUT_RETENTION_RINGS, retention_style=style)
            self.assertEqual(composition.shape[:2], (480, 270))
            self.assertIn("залипалка", status)
            compositions[style] = composition
        self.assertFalse(np.array_equal(compositions["rings"], compositions["tunnel"]))
        self.assertFalse(np.array_equal(compositions["rings"], compositions["countdown"]))
        self.assertFalse(np.array_equal(compositions["rings"], compositions["multiplier"]))

    def test_render_forwards_the_ui_label_as_a_style_key(self):
        captured = {}

        def fake_rings(path, width, height, duration, **kwargs):
            captured.update(kwargs)
            captured["path"] = path
            with open(path, "wb") as handle:
                handle.write(b"x")

        with mock.patch.object(app, "render_rings_retention", side_effect=fake_rings), \
                mock.patch.object(app, "run_ffmpeg_with_progress"), \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "measure_loudness", return_value=None):
            app.render_clip_ffmpeg("v.mp4", 0.0, 5.0, "s.ass", "out.mp4",
                                   layout_mode=app.LAYOUT_RETENTION_RINGS,
                                   crop_offset="Центр",
                                   retention_style=RETENTION_STYLES["countdown"])
        self.assertEqual(captured["style"], "countdown")
        self.assertFalse(os.path.exists(captured["path"]), "временный ret_mp4 должен удаляться")

    def test_style_is_validated_in_presets(self):
        label = RETENTION_STYLES["tunnel"]
        self.assertEqual(app._normalise_preset(
            {"retention_style": label})["retention_style"], label)
        self.assertEqual(app._normalise_preset(
            {"retention_style": "хаос"})["retention_style"],
            app.PRESET_FALLBACKS["retention_style"])


class RetentionBgPlaylistTests(unittest.TestCase):
    def make_folder(self, specs):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        durations = {}
        for rel, duration in specs.items():
            path = os.path.join(temp, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(b"fake")
            durations[os.path.normpath(path)] = duration
        return temp, durations

    def patch_folder(self, temp, durations):
        def lookup(path):
            return durations.get(os.path.normpath(path))

        return (mock.patch.object(app, "RETENTION_BG_DIR", temp),
                mock.patch.object(app, "probe_video_duration", side_effect=lookup))

    def test_empty_folder_builds_an_empty_playlist(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        with mock.patch.object(app, "RETENTION_BG_DIR", temp):
            self.assertEqual(app._build_retention_playlist(45.0), [])

    def test_playlist_stitches_different_clips_without_looping_one(self):
        temp, durations = self.make_folder({
            "a.mp4": 10.0, "b.mkv": 10.0, "sub/c.webm": 10.0, "d.mov": 10.0,
            "ignore.txt": 10.0,
        })
        folder_patch, probe_patch = self.patch_folder(temp, durations)
        with folder_patch, probe_patch:
            self.assertEqual(len(app._retention_bg_files()), 4)
            playlist = app._build_retention_playlist(45.0)

        # 4 clips of 10s give 40s: the first pass uses every file once, then the
        # second pass adds at least one more clip from the start.
        self.assertGreaterEqual(len(playlist), 5)
        video_files = {path for path in durations if not path.endswith(".txt")}
        self.assertEqual(set(playlist[:4]), video_files)
        for previous, following in zip(playlist, playlist[1:]):
            self.assertNotEqual(previous, following,
                                "один ролик не должен идти дважды подряд")
        self.assertTrue(all(os.path.isabs(path) for path in playlist))
        self.assertTrue(all(not path.endswith(".txt") for path in playlist))

    def test_playlist_keeps_taking_clips_until_the_clip_is_covered(self):
        temp, durations = self.make_folder({"a.mp4": 5.0, "b.mp4": 5.0})
        folder_patch, probe_patch = self.patch_folder(temp, durations)
        with folder_patch, probe_patch:
            playlist = app._build_retention_playlist(12.0)
        self.assertEqual(len(playlist), 3)
        self.assertEqual(len(set(playlist[:2])), 2)
        for previous, following in zip(playlist, playlist[1:]):
            self.assertNotEqual(previous, following)

    def test_footage_style_renders_concatenated_playlist(self):
        temp, durations = self.make_folder({
            "a.mp4": 10.0, "b.mp4": 10.0, "c.mp4": 10.0,
        })
        folder_patch, probe_patch = self.patch_folder(temp, durations)
        captured = {}

        def fake_run(cmd, duration, progress_cb=None):
            captured["cmd"] = cmd

        with folder_patch, probe_patch, \
                mock.patch.object(app, "run_ffmpeg_with_progress", side_effect=fake_run), \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "measure_loudness", return_value=None):
            app.render_clip_ffmpeg("v.mp4", 0.0, 25.0, "s.ass", "out.mp4",
                                   layout_mode=app.LAYOUT_RETENTION_RINGS,
                                   retention_style=app.RETENTION_BG_STYLE,
                                   crop_offset="Центр")

        cmd = captured["cmd"]
        self.assertNotIn("-stream_loop", cmd)
        self.assertEqual(cmd.count("-i"), 4, "основной ролик + три футажа")
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("[1:v]scale=", graph)
        self.assertIn("[2:v]scale=", graph)
        self.assertIn("[3:v]scale=", graph)
        self.assertIn("concat=n=3:v=1:a=0", graph)
        self.assertIn("trim=duration=25.000,setpts=PTS-STARTPTS[bot]", graph)
        self.assertNotIn("stream_loop", graph)
        # no random -ss offset is applied to footage inputs
        self.assertEqual(cmd.count("-ss"), 1)
        self.assertEqual(cmd.count("-to"), 1)


if __name__ == "__main__":
    unittest.main()
