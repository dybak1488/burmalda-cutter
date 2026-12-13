"""Regression tests for cheap, profile-aware moment ranking. No network or models."""

import inspect
import json
import types
import unittest
from unittest import mock

import numpy as np

import app
from moments.audio_events import rms_event_features
from moments.scoring import CandidateScorer


def words(count=60, start=40., duration=40., first="почему", last="вывод."):
    texts = [first] + ["объяснение"] * max(0, count - 2) + [last]
    return [dict(word=text, start=start + i * duration / count,
                 end=start + (i + .7) * duration / count) for i, text in enumerate(texts)]


def candidate(start, end, score, kind="speech"):
    return dict(start=float(start), end=float(end), duration=float(end - start),
                score=score, kind=kind, text="содержание", context_before="", context_after="")


class LocalSignalTests(unittest.TestCase):
    def test_flat_and_silent_signals_have_no_novelty(self):
        for curve in (np.ones(300), np.zeros(300), np.full(300, .2)):
            features = rms_event_features(curve)
            self.assertFalse(np.any(features["novelty"]))
            self.assertEqual(CandidateScorer([], curve, curve).score(40., 80.), 0)

    def test_local_peak_is_not_drowned_by_loud_earlier_content(self):
        curve = np.ones(600)
        curve[:200] = 10.
        curve[400] = 5.
        scorer = CandidateScorer([], curve, np.ones(600))
        self.assertGreaterEqual(scorer.score(380, 420), 80)
        self.assertEqual(scorer.score(60, 100), 0)

    def test_nonfinite_and_missing_signals_are_safe(self):
        scorer = CandidateScorer([], [np.nan, np.inf, -5, 0], [])
        self.assertEqual(scorer.score(0, 4), 0)
        self.assertEqual(CandidateScorer([], [], []).score(0, 40), 0)

    def test_regular_pulses_are_penalised_against_isolated_event(self):
        regular = np.ones(200)
        regular[2::2] = 5.
        isolated = np.ones(200)
        isolated[100] = 5.
        a = CandidateScorer([], regular, np.ones(200))
        b = CandidateScorer([], isolated, np.ones(200))
        self.assertGreater(float(a.sound["rhythmic"][60:140].mean()), .5)
        self.assertLess(a.score(80, 120), b.score(80, 120))

    def test_constant_noise_has_low_relative_novelty(self):
        rng = np.random.default_rng(12)
        curve = np.maximum(.01, rng.normal(1., .05, 600))
        scorer = CandidateScorer([], curve, curve)
        self.assertLess(scorer.score(100, 140), 20)

    def test_offset_keeps_absolute_windows_aligned(self):
        curve = np.ones(100)
        curve[50] = 5.
        local = CandidateScorer(words(start=40), curve, curve)
        absolute = CandidateScorer(words(start=140), curve, curve, time_offset=100.)
        self.assertEqual(local.features(40, 80), absolute.features(140, 180))


class SpeechScoringTests(unittest.TestCase):
    def test_substrings_no_longer_count_as_hooks(self):
        for text in ("никто", "чтото", "какаянибудь", "ошибочка"):
            items = words(first=text)
            feature = CandidateScorer(items, np.ones(120), np.ones(120)).features(40, 80)
            self.assertEqual(feature["hook"], 0.)
        self.assertGreater(CandidateScorer(words(first="Почему?"), [], []).features(40, 80)["hook"], 0.)

    def test_one_word_does_not_switch_dynamic_score(self):
        curve = np.ones(120)
        curve[60] = 5.
        empty = CandidateScorer([], curve, curve).score(40, 80)
        stray = CandidateScorer([dict(word="эй", start=60., end=60.2)], curve, curve).score(40, 80)
        self.assertLessEqual(abs(empty - stray), 4)

    def test_calm_complete_explanation_can_pass_threshold(self):
        items = words(first="почему секрет ошибка", last="конкретный вывод.")
        scorer = CandidateScorer(items, np.ones(120), np.ones(120), profile="podcast")
        self.assertGreaterEqual(scorer.score(40, 80), 75)
        self.assertEqual(scorer.features(40, 80)["sound_peak"], 0.)

    def test_faster_speech_does_not_keep_increasing_score(self):
        conversational = CandidateScorer(words(100), [], [], profile="podcast")
        fast = CandidateScorer(words(300), [], [], profile="podcast")
        self.assertLessEqual(fast.score(40, 80), conversational.score(40, 80))

    def test_complete_ending_beats_unfinished_identical_speech(self):
        complete = CandidateScorer(words(last="вывод."), [], [], profile="podcast")
        broken = CandidateScorer(words(last="потому"), [], [], profile="podcast")
        self.assertGreater(complete.score(40, 80), broken.score(40, 80))

    def test_motion_is_not_podcast_evidence(self):
        motion = np.ones(120)
        motion[60] = 6.
        game = CandidateScorer([], np.ones(120), motion, profile="game")
        podcast = CandidateScorer([], np.ones(120), motion, profile="podcast")
        self.assertGreaterEqual(game.score(40, 80), 80)
        self.assertEqual(podcast.score(40, 80), 0)

    def test_prepared_scorer_is_reused(self):
        scorer = CandidateScorer(words(), np.ones(120), np.ones(120))
        with mock.patch.object(app, "CandidateScorer", side_effect=AssertionError("rebuilt")):
            self.assertEqual(app.score_clip_candidate([], [], [], 40, 80, 120, prepared=scorer),
                             scorer.score(40, 80))


class AlternativesTests(unittest.TestCase):
    def test_merge_sources_without_changing_windows(self):
        items = [candidate(0, 40, 90), candidate(10, 50, 80, "action"), candidate(12, 52, 70)]
        grouped = app.group_candidate_alternatives(items)
        self.assertEqual(len(grouped), 2)
        self.assertEqual([(c["start"], c["end"]) for c in grouped], [(0., 40.), (10., 50.)])
        self.assertTrue(all(c["sources"] == ["action", "speech"] for c in grouped))
        self.assertEqual([c["alternative_rank"] for c in grouped], [0, 1])
        self.assertTrue(all("sources" not in c for c in items))

    def test_identical_boundaries_merge_evidence_without_second_slot(self):
        items = [candidate(0, 40, 90), candidate(0, 40, 80, "action")]
        grouped = app.group_candidate_alternatives(items)
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0]["sources"], ["action", "speech"])

    def test_primaries_fill_slots_before_alternatives(self):
        items = [candidate(0, 40, 99), candidate(10, 50, 98, "action"), candidate(600, 640, 60)]
        grouped = app.group_candidate_alternatives(items)
        picked = app.select_stratified_shortlist(grouped, 700, limit=2)
        self.assertEqual([c["start"] for c in picked], [0., 600.])
        self.assertEqual(len(app.select_stratified_shortlist(grouped, 700, limit=3)), 3)

    def test_features_and_profile_attached_to_both_alternatives(self):
        scorer = CandidateScorer(words(), np.ones(120), np.ones(120), profile="podcast")
        grouped = app.group_candidate_alternatives(
            [candidate(40, 80, 90), candidate(45, 85, 80, "action")], scorer)
        self.assertTrue(all(c["features"]["profile"] == "podcast" for c in grouped))
        self.assertTrue(all(c["profile"] == "podcast" for c in grouped))


class ProfileAndPromptTests(unittest.TestCase):
    def setUp(self):
        self.profiles = dict(app._PROFILE_SESSIONS)
        app._PROFILE_SESSIONS.clear()
        self.addCleanup(self.restore)

    def restore(self):
        app._PROFILE_SESSIONS.clear()
        app._PROFILE_SESSIONS.update(self.profiles)

    def request(self, session):
        return types.SimpleNamespace(session_hash=session)

    def current(self, session):
        from gradio.context import LocalContext
        token = LocalContext.request.set(self.request(session))
        try:
            return app._request_content_profile()
        finally:
            LocalContext.request.reset(token)

    def test_sessions_do_not_share_profile(self):
        app.prepare_content_profile(app.PROFILES["podcast"]["label"], self.request("one"))
        app.prepare_content_profile(app.PROFILES["talk"]["label"], self.request("two"))
        self.assertEqual(self.current("one"), "podcast")
        self.assertEqual(self.current("two"), "talk")
        self.assertEqual(self.current("new"), "game")

    def test_run_snapshots_profile_and_ignores_later_changes(self):
        from gradio.context import LocalContext
        request = self.request("one")
        app.prepare_content_profile(app.PROFILES["podcast"]["label"], request)
        token = LocalContext.request.set(request)
        try:
            run = app.ProcessingRun()
            app.prepare_content_profile(app.PROFILES["game"]["label"], request)
            self.assertEqual(run.profile, "podcast")
        finally:
            LocalContext.request.reset(token)

    def test_unknown_profile_and_expired_session_use_default(self):
        app.prepare_content_profile("junk", self.request("one"))
        self.assertEqual(self.current("one"), "game")
        app._PROFILE_SESSIONS["one"] = ("podcast", -100000.)
        self.assertEqual(self.current("one"), "game")

    def test_session_store_is_bounded(self):
        for index in range(270):
            app.prepare_content_profile("junk", self.request(str(index)))
        self.assertEqual(len(app._PROFILE_SESSIONS), 256)

    def test_profile_callback_precedes_unchanged_process_inputs(self):
        functions = list(app.demo.fns.values())
        process = next(fn for fn in functions if fn.fn is app.process_video)
        prepare = next(fn for fn in functions if fn.fn is app.prepare_content_profile)
        self.assertEqual(len(process.inputs), 27)
        self.assertEqual(len(prepare.inputs), 1)
        self.assertEqual(prepare.inputs[0].label, "Профиль контента")
        self.assertTrue(inspect.isgeneratorfunction(app.process_video))
        self.assertEqual(len([p for p in inspect.signature(app.process_video).parameters if p != "progress"]), 27)

    def test_cache_identity_includes_profile_features_and_sources(self):
        item = candidate(0, 40, 80)
        base = app._llm_cache_text(item)
        self.assertNotEqual(base, app._llm_cache_text(dict(item, profile="podcast")))
        self.assertNotEqual(base, app._llm_cache_text(dict(item, features={"sound_peak": 1})))
        self.assertNotEqual(base, app._llm_cache_text(dict(item, sources=["action"])))

    def test_prompt_uses_profile_and_does_not_claim_visual_knowledge(self):
        item = dict(id=1, timecode="00:00", duration=40., text="содержание",
                    profile="podcast", features={"sound_peak": .5})
        prompt = app._build_llm_prompt([item], local=True)
        self.assertIn(app.PROFILES["podcast"]["instruction"], prompt)
        self.assertIn('[features] {"sound_peak": 0.5}', prompt)
        self.assertIn("не выдумывай", app.LLM_SYSTEM_PROMPT)
        self.assertNotIn("ставь 70-95", app.LLM_SYSTEM_PROMPT)


class BenchmarkTests(unittest.TestCase):
    def test_labelled_fixture_has_deterministic_scores_and_metrics(self):
        from pathlib import Path
        from tools.evaluate_selection import evaluate
        path = Path(__file__).parent / "fixtures" / "selection_benchmark.json"
        with path.open(encoding="utf-8") as handle:
            dataset = json.load(handle)
        first = evaluate(dataset)
        second = evaluate(dataset)
        self.assertEqual(first["cases"], second["cases"])
        self.assertEqual(len(first["cases"]), 5)
        self.assertEqual(first["metrics"]["current"]["precision_at_threshold"], 1.)
        self.assertEqual(first["metrics"]["current"]["recall_at_threshold"], 1.)
        self.assertGreater(first["metrics"]["current"]["precision_at_k"],
                           first["metrics"]["legacy"]["precision_at_k"])

    def test_real_feature_format_respects_absolute_offset(self):
        from tools.evaluate_selection import evaluate
        dataset = {"cases": [dict(id="manual", duration=120, offset=900,
                                  rms=[1.] * 120, motion=[1.] * 120, words=[],
                                  windows=[dict(start=940., end=980., relevant=False)])]}
        report = evaluate(dataset)
        self.assertEqual(report["cases"][0]["scores"]["current"], [0])
        self.assertEqual(report["metrics"]["current"]["precision_at_threshold"], 0.)


if __name__ == "__main__":
    unittest.main()
