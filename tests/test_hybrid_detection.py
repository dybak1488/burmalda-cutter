"""Тесты гибридного поиска моментов: речь + экшен/аудио пики.

Синтетика считается в памяти — ffmpeg, сеть и модели не нужны.
Запуск из корня проекта:
    python -m pytest tests -q        (или python -m unittest discover -s tests -v)
"""

import inspect
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import app


def flat(seconds, value=1.0):
    return np.full(int(seconds), value, dtype=np.float32)


class ActionPeakWindowTests(unittest.TestCase):
    def test_window_keeps_sixty_forty_split_around_peak(self):
        rms = flat(120)
        rms[60] = 5.0
        motion = flat(120)

        peaks = app.find_action_peaks([], [], rms, motion, target_len=40)

        self.assertEqual(len(peaks), 1)
        best = peaks[0]
        # 60 % of the window before the peak (build-up), 40 % after it (reaction)
        self.assertAlmostEqual(best["start"], 60 - 24, delta=0.5)
        self.assertAlmostEqual(best["end"], 60 + 16, delta=0.5)
        self.assertAlmostEqual(best["duration"], 40, delta=1.0)

    def test_flat_signal_has_no_peaks(self):
        rms = flat(120)
        motion = flat(120)
        self.assertEqual(app.find_action_peaks([], [], rms, motion, target_len=40), [])

    def test_short_curves_are_ignored(self):
        self.assertEqual(app.find_action_peaks([], [], flat(2), flat(2)), [])

    def test_time_offset_maps_curve_to_absolute_timeline(self):
        rms = flat(60)
        rms[30] = 6.0
        motion = flat(60)

        peaks = app.find_action_peaks([], [], rms, motion, target_len=40,
                                      range_min=100.0, range_max=160.0, time_offset=100.0)

        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0]["start"], 106.0, delta=0.5)
        self.assertAlmostEqual(peaks[0]["end"], 146.0, delta=0.5)

    def test_edges_snap_to_whisper_boundaries(self):
        rms = flat(200)
        rms[100] = 6.0
        motion = flat(200)
        segments = [
            {"start": 0.0, "end": 77.0, "text": "первый"},
            {"start": 77.0, "end": 118.0, "text": "второй"},
        ]

        peaks = app.find_action_peaks([], segments, rms, motion, target_len=40)

        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0]["start"], 77.0, delta=0.01)
        self.assertAlmostEqual(peaks[0]["end"], 118.0, delta=0.01)


class ActionPeakTextTests(unittest.TestCase):
    def setUp(self):
        self.rms = flat(160)
        self.rms[80] = 6.0
        self.motion = flat(160)
        self.motion[80] = 3.0

    def test_tag_prefix_and_speech_inside_window(self):
        words = [{"word": "клатч", "start": 78.0, "end": 78.4}]
        segments = [
            {"start": 40.0, "end": 55.0, "text": "до"},
            {"start": 70.0, "end": 90.0, "text": "клатч"},
            {"start": 97.0, "end": 110.0, "text": "после"},
        ]

        peaks = app.find_action_peaks(words, segments, self.rms, self.motion, target_len=40)

        self.assertEqual(len(peaks), 1)
        cand = peaks[0]
        self.assertTrue(cand["text"].startswith("[экшен/аудио пик: звук +"))
        self.assertIn("движение +", cand["text"])
        self.assertIn("клатч", cand["text"])
        self.assertIn("клатч", cand["ad_scan_text"])
        self.assertNotIn("экшен/аудио", cand["ad_scan_text"])
        self.assertNotIn("+", cand["ad_scan_text"])
        self.assertIn("до", cand["context_before"])
        self.assertIn("после", cand["context_after"])

    def test_speechless_window_gets_explicit_placeholder(self):
        peaks = app.find_action_peaks([], [], self.rms, self.motion, target_len=40)

        self.assertEqual(len(peaks), 1)
        self.assertIn(app.ACTION_MUTE_TEXT, peaks[0]["text"])
        self.assertNotIn("экшен/аудио", peaks[0]["ad_scan_text"])

    def test_candidate_is_scored_above_threshold_for_loud_motion_peak(self):
        peaks = app.find_action_peaks([], [], self.rms, self.motion, target_len=40)
        self.assertGreaterEqual(peaks[0]["score"], 70)


class SpeechlessScoringTests(unittest.TestCase):
    def test_window_without_words_is_judged_by_dynamics(self):
        rms = flat(100)
        rms[50] = 5.0
        motion = flat(100)
        motion[50] = 4.0

        dynamic = app.score_clip_candidate([], rms, motion, 40.0, 60.0, 100.0)
        quiet_rms = flat(100)
        quiet_motion = flat(100)
        quiet = app.score_clip_candidate([], quiet_rms, quiet_motion, 40.0, 60.0, 100.0)

        self.assertGreaterEqual(dynamic, 70)
        self.assertGreater(dynamic, quiet)

    def test_scoring_with_speech_is_unchanged_by_the_dynamic_branch(self):
        words = [{"word": "почему", "start": 40.5, "end": 41.0},
                 {"word": "это", "start": 41.2, "end": 41.5}]
        rms = flat(100)
        motion = flat(100)
        speech_score = app.score_clip_candidate(words, rms, motion, 40.0, 60.0, 100.0)
        self.assertGreater(speech_score, 0)
        self.assertLessEqual(speech_score, 100)


class DeduplicateTests(unittest.TestCase):
    @staticmethod
    def cand(start, end, score):
        return {"start": float(start), "end": float(end), "duration": float(end - start),
                "score": score, "text": "x"}

    def test_overlapping_pair_keeps_the_better_score(self):
        better = self.cand(0, 40, 90)
        worse = self.cand(10, 50, 60)          # 30 s overlap of a 40 s clip = 0.75
        kept = app._deduplicate_candidates([worse, better])
        self.assertEqual([c["score"] for c in kept], [90])

    def test_touching_windows_are_both_kept(self):
        kept = app._deduplicate_candidates([self.cand(0, 40, 90), self.cand(40, 80, 60)])
        self.assertEqual(len(kept), 2)

    def test_threshold_is_tunable(self):
        a = self.cand(0, 40, 90)
        b = self.cand(20, 60, 60)              # exactly 0.5 overlap of the shorter clip
        self.assertEqual(len(app._deduplicate_candidates([a, b], iou_threshold=0.50)), 1)
        self.assertEqual(len(app._deduplicate_candidates([a, b], iou_threshold=0.51)), 2)

    def test_result_is_chronological(self):
        cands = [self.cand(200, 240, 70), self.cand(0, 40, 95), self.cand(100, 140, 80)]
        kept = app._deduplicate_candidates(cands)
        self.assertEqual([c["start"] for c in kept], [0.0, 100.0, 200.0])


class StratifiedShortlistTests(unittest.TestCase):
    def make_candidates(self):
        cands = []
        for bucket in range(3):
            for depth in range(3):
                start = float(bucket * 600 + depth * 30)
                cands.append({"start": start, "end": start + 25, "duration": 25.0,
                              "score": 90 - bucket * 5 - depth, "text": "t"})
        return cands

    def test_best_of_every_bucket_comes_first(self):
        picked = app.select_stratified_shortlist(self.make_candidates(), 1800, limit=5)
        self.assertEqual(sorted(c["score"] for c in picked), [80, 84, 85, 89, 90])

    def test_every_ten_minute_bucket_is_represented(self):
        picked = app.select_stratified_shortlist(self.make_candidates(), 1800, limit=3)
        buckets = {int(c["start"] // 600) for c in picked}
        self.assertEqual(buckets, {0, 1, 2})

    def test_limit_is_respected_and_zero_returns_nothing(self):
        self.assertEqual(len(app.select_stratified_shortlist(self.make_candidates(), 1800, 48)), 9)
        self.assertEqual(app.select_stratified_shortlist(self.make_candidates(), 1800, 0), [])
        self.assertEqual(app.select_stratified_shortlist([], 1800), [])

    def test_result_is_chronological(self):
        picked = app.select_stratified_shortlist(self.make_candidates(), 1800, limit=4)
        self.assertEqual([c["start"] for c in picked], sorted(c["start"] for c in picked))

    def test_default_limit_matches_llm_budget(self):
        default = inspect.signature(app.select_stratified_shortlist).parameters["limit"].default
        self.assertEqual(default, app.LLM_MAX_CANDIDATES)
        self.assertEqual(app.LLM_MAX_CANDIDATES, 48)


class DirectLocalPathTests(unittest.TestCase):
    def test_direct_path_is_used_without_copying(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "запись.mp4")
            with open(video, "wb") as handle:
                handle.write(b"0")
            with mock.patch.object(app, "isolate_and_copy_video",
                                   side_effect=AssertionError("копирование не нужно")):
                self.assertEqual(app.prepare_working_video(video, video, tmp), video)

    def test_quoted_and_spaced_path_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "моя запись.mp4")
            with open(video, "wb") as handle:
                handle.write(b"0")
            typed = '  "%s"  ' % video
            with mock.patch.object(app, "isolate_and_copy_video",
                                   side_effect=AssertionError("копирование не нужно")):
                self.assertEqual(app.prepare_working_video(video, typed, tmp), video)

    def test_relative_path_matches_its_absolute_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "clip.mp4")
            with open(video, "wb") as handle:
                handle.write(b"0")
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                self.assertTrue(app._is_direct_local_source(video, "clip.mp4"))
                self.assertTrue(app._is_direct_local_source(video, "./clip.mp4"))
            finally:
                os.chdir(previous)

    def test_other_path_is_not_treated_as_direct(self):
        self.assertFalse(app._is_direct_local_source(r"C:\videos\a.mp4", r"C:\videos\b.mp4"))
        self.assertFalse(app._is_direct_local_source(r"C:\videos\a.mp4", ""))

    def test_uploaded_file_still_gets_a_copy(self):
        with mock.patch.object(app, "isolate_and_copy_video", return_value="copied.mp4") as copier:
            result = app.prepare_working_video(r"C:\gradio_tmp\upload.mp4", "", r"C:\work")
        self.assertEqual(result, "copied.mp4")
        copier.assert_called_once()

    def test_resolve_video_source_contract_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "src.mp4")
            with open(video, "wb") as handle:
                handle.write(b"0")
            path, error = app.resolve_video_source(None, video)
            self.assertEqual(error, "")
            self.assertEqual(os.path.normcase(path), os.path.normcase(video))
            missing, missing_error = app.resolve_video_source(None, os.path.join(tmp, "нет.mp4"))
            self.assertEqual(missing, "")
            self.assertIn("не найден", missing_error)


class WhisperLanguageTests(unittest.TestCase):
    def test_signature_separates_languages(self):
        self.assertIn("lang=ru", app.analysis_signature())
        self.assertIn("lang=en", app.analysis_signature("en"))
        self.assertIn("lang=auto", app.analysis_signature(None))

    def test_cache_path_depends_on_language(self):
        ru = app.analysis_cache_path("fp", 0.0, None)
        en = app.analysis_cache_path("fp", 0.0, None, language="en")
        auto = app.analysis_cache_path("fp", 0.0, None, language=None)
        self.assertEqual(len({ru, en, auto}), 3)

    def test_transcribe_language_is_optional(self):
        param = inspect.signature(app.transcribe_audio).parameters["language"]
        self.assertEqual(param.default, app.WHISPER_LANGUAGE)

    def test_ui_mapping(self):
        self.assertEqual(app.WHISPER_LANGUAGE_CHOICES["Русский (ru)"], "ru")
        self.assertIsNone(app.WHISPER_LANGUAGE_CHOICES["Автоопределение (игры / микс)"])
        self.assertEqual(app.WHISPER_LANGUAGE_CHOICES["Английский (en)"], "en")
        self.assertEqual(app.DEFAULT_WHISPER_LANGUAGE, "Русский (ru)")


class FaceCacheTests(unittest.TestCase):
    def test_full_cache_is_reset_before_a_new_frame_is_stored(self):
        self.assertEqual(app.FACE_CACHE_MAX_ENTRIES, 2000)
        app._FACE_CACHE.clear()
        try:
            for index in range(app.FACE_CACHE_MAX_ENTRIES):
                app._FACE_CACHE[(index,)] = None
            # a missing file still walks through the whole store-and-return path
            app.detect_face_group(os.path.join(tempfile.gettempdir(), "нет-такого-файла.mp4"),
                                  (0, 0, 100, 100), 0.0)
            self.assertEqual(len(app._FACE_CACHE), 1)
        finally:
            app._FACE_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
