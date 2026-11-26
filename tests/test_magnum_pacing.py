"""Тесты режиссуры темпа: AI-подрезка краёв и jump-cuts.

FFmpeg не запускается: фильтр-граф собирается и проверяется через подмену
run_ffmpeg_with_progress.
"""

import inspect
import unittest
from unittest import mock

import numpy as np

import app


def speech_words():
    return [
        {"word": "первый", "start": 0.5, "end": 2.5},
        {"word": "второй", "start": 9.5, "end": 11.5},
        {"word": "третий", "start": 18.5, "end": 19.5},
    ]


def burst_rms():
    """20 секунд: речь 0-3 / 9-12 / 18-20, тишина между ними."""
    return np.array([2.0] * 3 + [0.02] * 6 + [2.0] * 3 + [0.02] * 6 + [2.0] * 2,
                    dtype=np.float32)


class TrimValidationTests(unittest.TestCase):
    def verdict(self, **extra):
        payload = {"score": 70, "is_ad": False, "title": "Момент"}
        payload.update(extra)
        return app._validate_verdict(payload)

    def test_missing_offsets_default_to_zero(self):
        verdict = self.verdict()
        self.assertEqual(verdict["trim_start_offset"], 0.0)
        self.assertEqual(verdict["trim_end_offset"], 0.0)

    def test_offsets_are_floats(self):
        verdict = self.verdict(trim_start_offset=3, trim_end_offset="2,5")
        self.assertEqual(verdict["trim_start_offset"], 3.0)
        self.assertEqual(verdict["trim_end_offset"], 2.5)
        self.assertIsInstance(verdict["trim_start_offset"], float)

    def test_offsets_are_clamped_to_ten_seconds(self):
        verdict = self.verdict(trim_start_offset=42.0, trim_end_offset=8.0)
        self.assertEqual(verdict["trim_start_offset"], app.MAX_TRIM_SECONDS)
        self.assertEqual(verdict["trim_end_offset"], 8.0)

    def test_junk_becomes_zero(self):
        for junk in ("мусор", None, True, False, [], {}, " ", float("nan"), float("inf")):
            verdict = self.verdict(trim_start_offset=junk, trim_end_offset=junk)
            self.assertEqual(verdict["trim_start_offset"], 0.0, repr(junk))
            self.assertEqual(verdict["trim_end_offset"], 0.0, repr(junk))

    def test_negative_offsets_are_ignored(self):
        verdict = self.verdict(trim_start_offset=-4.0, trim_end_offset=-0.1)
        self.assertEqual(verdict["trim_start_offset"], 0.0)
        self.assertEqual(verdict["trim_end_offset"], 0.0)

    def test_broken_score_still_rejects_the_verdict(self):
        self.assertIsNone(app._validate_verdict({"score": "нет", "is_ad": False,
                                                 "trim_start_offset": 3.0}))


class VerdictTrimTests(unittest.TestCase):
    def candidate(self, start=100.0, end=140.0):
        return {"start": start, "end": end, "duration": end - start, "score": 80}

    def test_edges_are_shifted_by_the_verdict(self):
        cand = self.candidate()
        app.apply_verdict_trim(cand, {"trim_start_offset": 3.0, "trim_end_offset": 2.0})
        self.assertAlmostEqual(cand["start"], 103.0)
        self.assertAlmostEqual(cand["end"], 138.0)
        self.assertAlmostEqual(cand["duration"], 35.0)

    def test_clip_never_drops_below_the_minimum_length(self):
        cand = self.candidate(start=0.0, end=20.0)
        app.apply_verdict_trim(cand, {"trim_start_offset": 8.0, "trim_end_offset": 8.0})
        self.assertGreaterEqual(cand["end"] - cand["start"],
                                app.MIN_CLIP_SECONDS - 1e-6)
        self.assertAlmostEqual(cand["start"], 4.0)      # both trims scaled by 0.5
        self.assertAlmostEqual(cand["end"], 16.0)

    def test_zero_offsets_leave_the_candidate_untouched(self):
        cand = self.candidate()
        before = dict(cand)
        app.apply_verdict_trim(cand, {"trim_start_offset": 0.0, "trim_end_offset": 0.0})
        self.assertEqual(cand, before)

    def test_garbage_offsets_do_not_move_the_candidate(self):
        cand = self.candidate()
        before = dict(cand)
        app.apply_verdict_trim(cand, {"trim_start_offset": "мусор", "trim_end_offset": None})
        self.assertEqual(cand, before)


class JumpCutIntervalTests(unittest.TestCase):
    def test_two_long_pauses_become_three_intervals(self):
        intervals, words = app.build_jump_cut_intervals(
            speech_words(), burst_rms(), 0.0, 20.0)

        self.assertEqual(intervals, [(0.0, 2.65), (9.35, 11.65), (18.35, 20.0)])
        self.assertAlmostEqual(sum(end - start for start, end in intervals), 6.6)
        self.assertEqual(len(words), 3)

    def test_words_are_remapped_onto_the_short_timeline(self):
        _intervals, words = app.build_jump_cut_intervals(
            speech_words(), burst_rms(), 0.0, 20.0)

        self.assertEqual([w["word"] for w in words], ["первый", "второй", "третий"])
        self.assertAlmostEqual(words[0]["start"], 0.5)
        self.assertAlmostEqual(words[1]["start"], 2.8)      # 2.65 + 0.15 of speech kept
        self.assertAlmostEqual(words[2]["start"], 5.1)
        self.assertAlmostEqual(words[2]["end"], 6.1)
        self.assertLessEqual(words[-1]["end"], 6.6)

    def test_loud_peak_inside_a_pause_protects_it(self):
        rms = burst_rms()
        rms[5] = 6.0                                        # scream / shot inside the silence
        intervals, _words = app.build_jump_cut_intervals(
            speech_words(), rms, 0.0, 20.0)

        # the protected pause is kept whole, only the second one is dropped
        self.assertEqual(intervals, [(0.0, 11.65), (18.35, 20.0)])

    def test_short_pauses_are_kept(self):
        words = [{"word": "а", "start": 0.0, "end": 2.0},
                 {"word": "б", "start": 2.5, "end": 4.0}]
        rms = np.array([1.0, 1.0, 0.1, 0.1, 1.0], dtype=np.float32)
        intervals, shifted = app.build_jump_cut_intervals(words, rms, 0.0, 4.0)
        self.assertEqual(intervals, [(0.0, 4.0)])
        self.assertEqual(len(shifted), 2)

    def test_every_shifted_word_stays_inside_the_new_duration(self):
        intervals, shifted = app.build_jump_cut_intervals(
            speech_words(), burst_rms(), 0.0, 20.0)
        total = sum(end - start for start, end in intervals)
        for word in shifted:
            self.assertGreaterEqual(word["start"], 0.0)
            self.assertLessEqual(word["end"], total + 1e-6)
            self.assertLess(word["start"], word["end"])

    def test_pad_and_min_pause_are_configurable(self):
        intervals, _words = app.build_jump_cut_intervals(
            speech_words(), burst_rms(), 0.0, 20.0, min_pause=6.0, pad=0.5)
        self.assertEqual(intervals, [(0.0, 3.0), (9.0, 12.0), (18.0, 20.0)])
        short, _words = app.build_jump_cut_intervals(
            speech_words(), burst_rms(), 0.0, 20.0, min_pause=20.0)
        self.assertEqual(short, [(0.0, 20.0)])

    def test_time_offset_aligns_the_rms_curve(self):
        # the analysed range starts at 100 s: the curve is indexed from there
        shifted_words = [dict(word, start=word["start"] + 100.0, end=word["end"] + 100.0)
                         for word in speech_words()]
        intervals, words = app.build_jump_cut_intervals(
            shifted_words, burst_rms(), 100.0, 120.0, time_offset=100.0)
        self.assertEqual(intervals, [(100.0, 102.65), (109.35, 111.65), (118.35, 120.0)])
        self.assertAlmostEqual(words[1]["start"], 2.8)

    def test_no_words_means_no_cuts(self):
        intervals, shifted = app.build_jump_cut_intervals([], burst_rms(), 0.0, 20.0)
        self.assertEqual(intervals, [(0.0, 20.0)])
        self.assertEqual(shifted, [])


class RenderJumpCutTests(unittest.TestCase):
    def render(self, jump_cuts=True, intervals=None, layout="Обычный кроп", has_audio=True):
        settings = {"intervals": intervals if intervals is not None
                    else [(0.0, 2.65), (9.35, 11.65), (18.35, 20.0)]}
        with mock.patch.object(app, "run_ffmpeg_with_progress") as runner, \
                mock.patch.object(app, "probe_has_audio", return_value=has_audio), \
                mock.patch.object(app, "measure_loudness", return_value={"I": -20.0}), \
                mock.patch.object(app, "build_loudnorm_filter",
                                  return_value="loudnorm=test"), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "webcam_crop_box", return_value=(0, 0, 672, 358)), \
                mock.patch.object(app, "compute_horizontal_tracking_expression",
                                  return_value="TRACK"):
            app.render_clip_ffmpeg(
                "v.mp4", 0.0, 20.0, "s.ass", "out.mp4", clip_format="9:16",
                crop_offset="Авто-трекинг", layout_mode=layout,
                webcam_pos="Верхний левый угол", webcam_height_pct=30,
                webcam_zoom=1.35, webcam_offset_x=0, webcam_offset_y=0,
                webcam_face_center=False, jump_cuts=jump_cuts,
                jump_cut_intervals=settings["intervals"])
        return runner.call_args[0][0]

    @staticmethod
    def graph(cmd):
        return cmd[cmd.index("-filter_complex") + 1]

    def test_trim_concat_runs_before_crop_and_subtitles(self):
        graph = self.graph(self.render())
        self.assertIn("trim=start=0.000:end=2.650", graph)
        self.assertIn("concat=n=3:v=1:a=0[vcut]", graph)
        self.assertIn("[vcut]crop=", graph)
        self.assertLess(graph.index("[vcut]crop="), graph.index("subtitles="))

    def test_audio_is_cut_and_normalised_inside_the_graph(self):
        cmd = self.render()
        graph = self.graph(cmd)
        self.assertIn("atrim=start=0.000:end=2.650", graph)
        self.assertIn("concat=n=3:v=0:a=1[acut]", graph)
        self.assertIn("[acut]loudnorm=test[acuta]", graph)
        self.assertEqual(cmd[cmd.index("-map") + 1], "[v]")
        self.assertIn("[acuta]", cmd)
        self.assertNotIn("-af", cmd)

    def test_webcam_layout_splits_the_cut_stream(self):
        graph = self.graph(self.render(layout="Вебка сверху"))
        self.assertIn("[vcut]split=2[vcut0][vcut1]", graph)
        self.assertIn("[vcut0]crop=", graph)
        self.assertIn("[vcut1]crop=", graph)
        self.assertIn("[webcam][main]vstack=inputs=2", graph)

    def test_disabled_jump_cuts_keep_the_plain_chain(self):
        cmd = self.render(jump_cuts=False)
        self.assertNotIn("-filter_complex", cmd)
        self.assertIn("-vf", cmd)
        self.assertNotIn("trim=", cmd[cmd.index("-vf") + 1])

    def test_single_interval_falls_back_to_the_plain_chain(self):
        cmd = self.render(intervals=[(0.0, 20.0)])
        self.assertNotIn("-filter_complex", cmd)

    def test_silent_source_skips_the_audio_chain(self):
        graph = self.graph(self.render(has_audio=False))
        self.assertNotIn("atrim=", graph)
        self.assertNotIn("acut", graph)


class JumpCutUIWiringTests(unittest.TestCase):
    def params(self):
        return [name for name in inspect.signature(app.process_video).parameters
                if name != "progress"]

    def widgets(self):
        fns = app.demo.fns
        entries = fns.values() if hasattr(fns, "values") else fns
        for entry in entries:
            if entry.fn is app.process_video:
                return list(entry.inputs)
        raise AssertionError("клик по process_video не найден")

    def test_checkbox_exists_and_sits_next_to_the_language(self):
        params = self.params()
        self.assertIn("jump_cuts", params)
        self.assertEqual(params.index("jump_cuts"), params.index("whisper_language") + 1)

    def test_checkbox_is_a_checkbox_in_the_ui(self):
        params = self.params()
        widgets = self.widgets()
        self.assertEqual(len(widgets), len(params))
        widget = widgets[params.index("jump_cuts")]
        self.assertEqual(type(widget).__name__, "Checkbox")
        self.assertIn("паузы", widget.label)

    def test_default_is_off(self):
        default = inspect.signature(app.process_video).parameters["jump_cuts"].default
        self.assertFalse(default)


if __name__ == "__main__":
    unittest.main()
