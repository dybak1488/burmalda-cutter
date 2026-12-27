"""Auto content-profile tests: registration, heuristics, LLM detection, cache and pipeline."""

import contextlib
import copy
import json
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import app
from moments.scoring import CandidateScorer


def dense_speech_words(duration=60.0, wpm=140):
    count = int(round(wpm * duration / 60.0))
    step = duration / float(count)
    return [
        {"word": "слово", "start": index * step, "end": index * step + step * 0.85}
        for index in range(count)
    ]


class AutoProfileRegistrationTests(unittest.TestCase):
    def test_auto_profile_is_first_and_registered_in_all_facades(self):
        self.assertEqual(list(app.PROFILES)[0], "auto")
        self.assertEqual(app.PROFILES["auto"]["label"], "🤖 Авто (определяет LLM)")
        self.assertEqual(app.CONTENT_PROFILE_LABELS["🤖 Авто (определяет LLM)"], "auto")
        self.assertIn("auto", app._normalise_preset({"content_profile": "auto"})["content_profile"])
        self.assertEqual(
            app._normalise_preset({"content_profile": "🤖 Авто (определяет LLM)"})["content_profile"],
            "auto")
        self.assertGreaterEqual(app.PROFILES["auto"]["motion"], 0.0)
        self.assertLessEqual(app.PROFILES["auto"]["motion"], 1.0)
        self.assertGreater(app.PROFILES["auto"]["speech"], 0.0)
        self.assertLessEqual(app.PROFILES["auto"]["speech"], 1.0)

    def test_session_snapshot_and_presets_accept_auto_label_and_key(self):
        from gradio.context import LocalContext

        saved = dict(app._PROFILE_SESSIONS)
        self.addCleanup(lambda: (app._PROFILE_SESSIONS.clear(), app._PROFILE_SESSIONS.update(saved)))
        request = types.SimpleNamespace(session_hash="auto-profile-test")
        app._PROFILE_SESSIONS.clear()
        app.prepare_content_profile(app.PROFILES["auto"]["label"], request)
        token = LocalContext.request.set(request)
        try:
            self.assertEqual(app._request_content_profile(), "auto")
            run = app.ProcessingRun()
            self.assertEqual(run.profile, "auto")
        finally:
            LocalContext.request.reset(token)
        app.prepare_content_profile("auto", request)
        self.assertEqual(app._PROFILE_SESSIONS["auto-profile-test"][0], "auto")
        settings = app.snapshot_render_settings(
            "9:16", "Авто-трекинг", app.LAYOUT_PLAIN, "Верхний левый угол",
            30, 1.35, False, 0, 0, app.DEFAULT_SUBTITLE_STYLE, 68, 420, "",
            app.PROFILES["auto"]["label"])
        self.assertEqual(settings["profile"], "auto")
        self.assertEqual(
            app.snapshot_render_settings(
                "9:16", "Авто-трекинг", app.LAYOUT_PLAIN, "Верхний левый угол",
                30, 1.35, False, 0, 0, app.DEFAULT_SUBTITLE_STYLE, 68, 420, "",
                "auto")["profile"], "auto")

        values = [app.PRESET_FALLBACKS[field] for field in app.PRESET_FIELDS]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
                app, "PRESETS_FILE", os.path.join(folder, "presets.json")):
            _, status, _ = app.ui_save_full_preset(
                "Авто", False, app.PROFILES["auto"]["label"], *values)
            self.assertIn("сохранён", status)
            self.assertEqual(app.load_presets()["Авто"]["content_profile"], "auto")
            result = app.ui_apply_full_preset("Авто")
            self.assertEqual(result[-2], app.PROFILES["auto"]["label"])


class HeuristicAutoTests(unittest.TestCase):
    def test_dense_speech_gets_lower_motion_weight_than_dynamic_action(self):
        duration = 60.0
        speech = app.estimate_heuristic_weights(
            dense_speech_words(duration), np.full(int(duration), 0.2),
            np.full(int(duration), 0.05), duration)
        rms = np.full(int(duration), 0.12, dtype=float)
        motion = np.full(int(duration), 0.04, dtype=float)
        rms[[5, 25, 45]] = 1.0
        motion[[10, 30, 50]] = 1.0
        action = app.estimate_heuristic_weights([], rms, motion, duration)
        self.assertGreater(action["motion_weight"] - speech["motion_weight"], 0.3)
        self.assertIn("Подкаст", speech["content_type"])
        self.assertIn("экшен", action["content_type"].lower())
        for result in (speech, action):
            self.assertEqual(set(result), {"motion_weight", "content_type"})
            self.assertGreaterEqual(result["motion_weight"], 0.0)
            self.assertLessEqual(result["motion_weight"], 1.0)

    def test_empty_or_flat_video_uses_balanced_default_and_bad_values_are_safe(self):
        flat = app.estimate_heuristic_weights([], [], [], 40.0)
        self.assertEqual(flat["motion_weight"], round(app.PROFILES["auto"]["motion"], 3))
        self.assertIn("Смешанный", flat["content_type"])
        malformed = app.estimate_heuristic_weights(
            [{"word": "", "start": None}], [None, "bad", float("nan")], None, "oops")
        self.assertGreaterEqual(malformed["motion_weight"], 0.0)
        self.assertLessEqual(malformed["motion_weight"], 1.0)

    def test_activity_summary_reports_density_and_dynamics(self):
        duration = 60.0
        summary = app.activity_summary(
            dense_speech_words(duration), np.full(60, 0.2), np.full(60, 0.05), duration)
        self.assertAlmostEqual(summary["words_per_min"], 140.0, delta=1.0)
        self.assertEqual(summary["duration"], duration)
        self.assertGreater(summary["speech_ratio"], 0.8)
        self.assertEqual(summary["audio_cv"], 0.0)
        self.assertEqual(summary["motion_cv"], 0.0)


class DynamicMotionWeightTests(unittest.TestCase):
    def setUp(self):
        self.rms = np.full(40, 0.1)
        self.motion = np.full(40, 0.05)
        self.motion[13:17] = 1.0
        self.words = [{"word": "вау", "start": 10.0, "end": 20.0}]

    def test_override_changes_score_and_is_stored_in_features(self):
        low = CandidateScorer(self.words, self.rms, self.motion, profile="auto",
                              motion_weight=0.05)
        high = CandidateScorer(self.words, self.rms, self.motion, profile="auto",
                               motion_weight=0.85)
        item = {"start": 10.0, "end": 20.0, "duration": 10.0, "text": "вау"}
        low_result = low.features(10.0, 20.0)
        high_result = high.features(10.0, 20.0)
        self.assertEqual(low.motion_weight, 0.05)
        self.assertEqual(high.motion_weight, 0.85)
        self.assertEqual(low_result["motion_weight"], 0.05)
        self.assertEqual(high_result["motion_weight"], 0.85)
        self.assertGreater(high.score(10.0, 20.0), low.score(10.0, 20.0))
        self.assertGreater(high.score(10.0, 20.0), 0)

    def test_override_works_even_on_a_fixed_profile_and_is_clamped(self):
        podcast_quiet = CandidateScorer(self.words, self.rms, self.motion,
                                        profile="podcast", motion_weight=0.0)
        podcast_motion = CandidateScorer(self.words, self.rms, self.motion,
                                         profile="podcast", motion_weight=1.0)
        self.assertGreater(podcast_motion.score(10.0, 20.0),
                           podcast_quiet.score(10.0, 20.0))
        self.assertEqual(CandidateScorer(self.words, self.rms, self.motion,
                                         profile="auto", motion_weight=2.5).motion_weight, 1.0)
        self.assertEqual(CandidateScorer(self.words, self.rms, self.motion,
                                         profile="auto", motion_weight=-0.4).motion_weight, 0.0)
        for invalid in ("abc", float("nan"), float("inf"), True, None):
            scorer = CandidateScorer(self.words, self.rms, self.motion,
                                     profile="auto", motion_weight=invalid)
            self.assertEqual(scorer.motion_weight, app.PROFILES["auto"]["motion"])
        self.assertEqual(CandidateScorer(self.words, self.rms, self.motion,
                                         profile="auto", motion_weight="0.6").motion_weight, 0.6)
        self.assertEqual(CandidateScorer(self.words, self.rms, self.motion,
                                         profile="auto", motion_weight="0,6").motion_weight, 0.6)

    def test_find_action_peaks_uses_override_instead_of_profile_weight(self):
        rms = np.full(120, 0.1)
        motion = np.full(120, 0.05)
        rms[30] = 6.0
        motion[90] = 4.0
        sound_peak = app.find_action_peaks([], [], rms, motion, target_len=16,
                                           motion_weight=0.0)
        motion_peak = app.find_action_peaks([], [], rms, motion, target_len=16,
                                            motion_weight=1.0)
        self.assertEqual(len(sound_peak), 1)
        self.assertEqual(len(motion_peak), 1)
        self.assertAlmostEqual(sound_peak[0]["start"], 30 - 0.6 * 16, delta=1.0)
        self.assertAlmostEqual(motion_peak[0]["start"], 90 - 0.6 * 16, delta=1.0)
        self.assertGreater(motion_peak[0]["start"], sound_peak[0]["start"] + 40)

    def test_find_juicy_clips_accepts_dynamic_weight(self):
        words = [{"word": "вау", "start": 10.0 + index * 0.5,
                  "end": 10.3 + index * 0.5} for index in range(18)]
        segments = [{"start": 5.0, "end": 25.0, "text": "вау " * 18}]
        rms = np.full(40, 0.1)
        motion = np.full(40, 0.05)
        motion[13:17] = 1.0
        quiet = app.find_juicy_clips(
            words, segments, rms, motion, 40.0, juicy_threshold=0,
            target_len=20, range_min=5.0, range_max=30.0, motion_weight=0.0)
        lively = app.find_juicy_clips(
            words, segments, rms, motion, 40.0, juicy_threshold=0,
            target_len=20, range_min=5.0, range_max=30.0, motion_weight=0.9)
        self.assertTrue(quiet)
        self.assertTrue(lively)
        self.assertGreater(lively[0]["score"], quiet[0]["score"] + 20)


class ContextValidationTests(unittest.TestCase):
    def test_invalid_payloads_and_weights_are_rejected(self):
        for payload in (None, [], "строка", 42):
            self.assertIsNone(app._validate_content_context(payload))
        for weight in (None, True, False, "abc", "", float("nan"), float("inf"),
                       [0.5], {"value": 0.5}):
            self.assertIsNone(app._validate_content_context(
                {"content_type": "x", "motion_weight": weight, "vibe_rules": "y"}))
        self.assertIsNone(app._validate_content_context({"content_type": "x"}))

    def test_weights_are_clamped_and_strings_cleaned_and_truncated(self):
        cases = [(1.7, 1.0), (-0.5, 0.0), ("0,4", 0.4), (" 0.35 ", 0.35),
                 (0, 0.0), (1, 1.0)]
        for raw, expected in cases:
            result = app._validate_content_context(
                {"content_type": "x", "motion_weight": raw, "vibe_rules": "y"})
            self.assertEqual(result["motion_weight"], expected)
        result = app._validate_content_context({
            "content_type": '  "  Тест\n контент "  ',
            "motion_weight": 0.2,
            "vibe_rules": "а" * 1000,
            "unexpected": "ignored",
        })
        self.assertEqual(set(result), {"content_type", "motion_weight", "vibe_rules"})
        self.assertEqual(result["content_type"], "Тест контент")
        self.assertEqual(len(result["vibe_rules"]), app.AUTO_VIBE_RULES_MAX_LEN)
        cleaned = app._validate_content_context(
            {"content_type": ["не строка"], "motion_weight": 0.2, "vibe_rules": 123})
        self.assertEqual(cleaned["content_type"], "")
        self.assertEqual(cleaned["vibe_rules"], "")


class DetectContentContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.cache = os.path.join(self.temp, "context-cache")
        self.duration = 60.0
        self.words = [
            {"word": "игра", "start": 0.4 * index, "end": 0.4 * index + 0.3}
            for index in range(100)
        ]
        self.rms = np.full(60, 0.2)
        self.rms[[10, 40]] = 1.0
        self.motion = np.full(60, 0.05)
        self.motion[[15, 45]] = 1.0
        self.segments = []
        filler = "обсуждаем свежий матч и неожиданные реакции команды на происходящее"
        for index in range(100):
            text = "%s %02d. %s" % (filler, index, filler)
            if index == 0:
                text = "МАРКЕР_НАЧАЛО " + text
            elif index == 25:
                text = "ГЛУБОКО_25 " + text
            elif index == 50:
                text = "МАРКЕР_СЕРЕДИНА " + text
            elif index == 99:
                text = "МАРКЕР_КОНЕЦ " + text
            self.segments.append({"start": index * 0.6, "end": index * 0.6 + 0.55,
                                  "text": text})

    def settings(self, **overrides):
        base = {
            "use_llm": True,
            "base_url": "https://api.example.com/v1/chat/completions",
            "api_key": "test-key",
            "model": "test-model",
        }
        base.update(overrides)
        return base

    def detect(self, segments=None, words=None, settings=None):
        return app.detect_content_context(
            self.segments if segments is None else segments,
            self.words if words is None else words,
            self.rms, self.motion, self.duration,
            self.settings() if settings is None else settings,
            cache_dir=self.cache)

    def test_stratified_sample_fits_limit_and_contains_begin_middle_end(self):
        sample = app._stratified_transcript_sample(self.segments, self.words)
        self.assertLessEqual(len(sample), app.AUTO_CONTEXT_MAX_CHARS)
        self.assertIn("МАРКЕР_НАЧАЛО", sample)
        self.assertIn("МАРКЕР_СЕРЕДИНА", sample)
        self.assertIn("МАРКЕР_КОНЕЦ", sample)
        self.assertNotIn("ГЛУБОКО_25", sample)

    def test_valid_llm_answer_is_parsed_and_prompt_has_sample_and_activity(self):
        payload = {
            "content_type": "  Реакция на шоу  ",
            "motion_weight": 0.2,
            "vibe_rules": " Ищем кринж, сарказм и взрывы смеха. ",
            "unexpected": "ignored",
        }
        with mock.patch.object(app, "call_llm_json", return_value=payload) as caller:
            result = self.detect()
        self.assertEqual(result, {
            "content_type": "Реакция на шоу",
            "motion_weight": 0.2,
            "vibe_rules": "Ищем кринж, сарказм и взрывы смеха.",
        })
        self.assertEqual(caller.call_count, 1)
        args, kwargs = caller.call_args
        self.assertEqual(args[:3], ("https://api.example.com/v1/chat/completions",
                                    "test-key", "test-model"))
        prompt = args[3]
        for marker in ("МАРКЕР_НАЧАЛО", "МАРКЕР_СЕРЕДИНА", "МАРКЕР_КОНЕЦ"):
            self.assertIn(marker, prompt)
        self.assertNotIn("ГЛУБОКО_25", prompt)
        for detail in ("слов/мин", "доля речи", "динамика звука", "динамика кадра",
                       "motion_weight", "vibe_rules"):
            self.assertIn(detail, prompt)
        self.assertLessEqual(kwargs.get("timeout", app.AUTO_CONTEXT_TIMEOUT_SECONDS),
                             app.LLM_TIMEOUT_SECONDS)

    def test_only_real_callable_gets_the_specialized_system_prompt(self):
        seen = {}

        def four_arg_stub(base_url, api_key, model, prompt):
            seen.update(base_url=base_url, api_key=api_key, model=model, prompt=prompt)
            return {"content_type": "Стрим", "motion_weight": 0.3, "vibe_rules": "Ищем эмоции"}

        with mock.patch.object(app, "call_llm_json", side_effect=four_arg_stub):
            result = self.detect()
        self.assertEqual(result["content_type"], "Стрим")
        self.assertEqual(result["motion_weight"], 0.3)
        self.assertIn("motion_weight", seen["prompt"])

    def test_positional_words_first_order_is_tolerated(self):
        payload = {"content_type": "Стрим", "motion_weight": 0.3, "vibe_rules": "Ищем эмоции"}
        with mock.patch.object(app, "call_llm_json", return_value=payload) as caller:
            result = app.detect_content_context(
                self.words, self.segments, self.rms, self.motion, self.duration,
                self.settings(), cache_dir=self.cache)
        self.assertEqual(result["content_type"], "Стрим")
        prompt = caller.call_args.args[3]
        self.assertIn("МАРКЕР_НАЧАЛО", prompt)
        self.assertIn("МАРКЕР_СЕРЕДИНА", prompt)
        self.assertIn("МАРКЕР_КОНЕЦ", prompt)

    def test_invalid_llm_answers_fall_back_to_heuristic_without_vibe_rules(self):
        expected = app.estimate_heuristic_weights(
            self.words, self.rms, self.motion, self.duration)
        payloads = [None, "не JSON", {}, {"motion_weight": "много"},
                    {"content_type": "x", "motion_weight": True, "vibe_rules": "y"},
                    {"content_type": "x", "motion_weight": float("nan"), "vibe_rules": "y"}]
        with mock.patch.object(app, "call_llm_json", side_effect=payloads) as caller:
            for _payload in payloads:
                result = self.detect()
                self.assertEqual(set(result), {"content_type", "motion_weight", "vibe_rules"})
                self.assertEqual(result["motion_weight"], expected["motion_weight"])
                self.assertEqual(result["content_type"], expected["content_type"])
                self.assertEqual(result["vibe_rules"], "")
        self.assertEqual(caller.call_count, len(payloads))
        self.assertEqual(os.listdir(self.cache) if os.path.isdir(self.cache) else [], [])

    def test_network_exception_falls_back_to_heuristic(self):
        expected = app.estimate_heuristic_weights(
            self.words, self.rms, self.motion, self.duration)
        with mock.patch.object(app, "call_llm_json", side_effect=RuntimeError("offline")):
            result = self.detect()
        self.assertEqual(result["motion_weight"], expected["motion_weight"])
        self.assertEqual(result["content_type"], expected["content_type"])
        self.assertEqual(result["vibe_rules"], "")

    def test_disabled_or_incomplete_llm_skips_request_and_uses_heuristic(self):
        expected = app.estimate_heuristic_weights(
            self.words, self.rms, self.motion, self.duration)
        cases = [
            self.settings(use_llm=False),
            self.settings(api_key=""),
            self.settings(base_url=""),
            self.settings(model=""),
        ]
        with mock.patch.object(app, "call_llm_json") as caller:
            for settings in cases:
                result = self.detect(settings=settings)
                self.assertEqual(result["motion_weight"], expected["motion_weight"])
                self.assertEqual(result["content_type"], expected["content_type"])
                self.assertEqual(result["vibe_rules"], "")
            caller.assert_not_called()

    def test_local_endpoint_works_without_api_key(self):
        payload = {"content_type": "Локальный стрим", "motion_weight": 0.35, "vibe_rules": "Ищем панчлайны"}
        with mock.patch.object(app, "call_llm_json", return_value=payload) as caller:
            result = self.detect(settings=self.settings(
                base_url="http://127.0.0.1:11434/v1/chat/completions", api_key=""))
        self.assertEqual(result["content_type"], "Локальный стрим")
        self.assertEqual(result["motion_weight"], 0.35)
        self.assertEqual(caller.call_count, 1)

    def test_missing_content_type_gets_default_but_valid_weight_is_kept(self):
        with mock.patch.object(app, "call_llm_json",
                               return_value={"motion_weight": 0.5}):
            result = self.detect()
        self.assertEqual(result["content_type"], app.AUTO_CONTEXT_DEFAULT_TYPE)
        self.assertEqual(result["motion_weight"], 0.5)
        self.assertEqual(result["vibe_rules"], "")

    def test_heuristic_failure_still_returns_safe_default(self):
        with mock.patch.object(app, "estimate_heuristic_weights",
                               side_effect=RuntimeError("broken")):
            result = self.detect(settings=self.settings(use_llm=False))
        self.assertEqual(set(result), {"content_type", "motion_weight", "vibe_rules"})
        self.assertEqual(result["motion_weight"], round(app.PROFILES["auto"]["motion"], 3))
        self.assertEqual(result["content_type"], app.AUTO_CONTEXT_DEFAULT_TYPE)
        self.assertEqual(result["vibe_rules"], "")

    def test_cache_hit_avoids_second_call_and_invalidates_by_model_provider_transcript(self):
        payloads = [
            {"content_type": "Первый", "motion_weight": 0.21, "vibe_rules": "Правило 1"},
            {"content_type": "Другая модель", "motion_weight": 0.42, "vibe_rules": "Правило 2"},
            {"content_type": "Другой провайдер", "motion_weight": 0.33, "vibe_rules": "Правило 3"},
            {"content_type": "Новая расшифровка", "motion_weight": 0.54, "vibe_rules": "Правило 4"},
        ]
        with mock.patch.object(app, "call_llm_json", side_effect=payloads) as caller:
            first = self.detect()
            second = self.detect()
            self.assertEqual(first, second)
            self.assertEqual(caller.call_count, 1)
            other_model = self.detect(settings=self.settings(model="other-model"))
            self.assertEqual(other_model["content_type"], "Другая модель")
            self.assertEqual(caller.call_count, 2)
            other_provider = self.detect(settings=self.settings(
                base_url="https://other.example.com/v1/chat/completions"))
            self.assertEqual(other_provider["content_type"], "Другой провайдер")
            self.assertEqual(caller.call_count, 3)
            changed = copy.deepcopy(self.segments)
            changed[-1]["text"] += " новое слово"
            newer = self.detect(segments=changed)
            self.assertEqual(newer["content_type"], "Новая расшифровка")
            self.assertEqual(caller.call_count, 4)
        files = os.listdir(self.cache)
        self.assertEqual(len(files), 4)
        self.assertTrue(all(name.startswith("auto_context_") and name.endswith(".json")
                            for name in files))
        for name in files:
            with open(os.path.join(self.cache, name), encoding="utf-8") as handle:
                stored = json.load(handle)
            self.assertEqual(stored["version"], app.AUTO_CONTEXT_CACHE_VERSION)
            self.assertEqual(set(stored), {"version", "content_type", "motion_weight",
                                           "vibe_rules"})

    def test_corrupt_cache_is_ignored_and_replaced_by_fresh_answer(self):
        first = {"content_type": "Старый", "motion_weight": 0.2, "vibe_rules": "Старое"}
        second = {"content_type": "Свежий", "motion_weight": 0.6, "vibe_rules": "Новое"}
        with mock.patch.object(app, "call_llm_json", return_value=first):
            self.assertEqual(self.detect()["content_type"], "Старый")
        path = os.path.join(self.cache, os.listdir(self.cache)[0])
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{сломано")
        with mock.patch.object(app, "call_llm_json", return_value=second) as caller:
            self.assertEqual(self.detect()["content_type"], "Свежий")
            self.assertEqual(caller.call_count, 1)
            self.assertEqual(self.detect()["content_type"], "Свежий")
            self.assertEqual(caller.call_count, 1)


class AutoRulesAndStatusTests(unittest.TestCase):
    def test_vibe_rules_are_appended_to_user_rules_and_do_not_duplicate(self):
        merged = app.merge_vibe_rules("Ищи только драки", "Ищем кринж и взрывы смеха")
        self.assertIn("Ищи только драки", merged)
        self.assertIn("Ищем кринж и взрывы смеха", merged)
        self.assertLess(merged.index("Ищи только драки"), merged.index("Авто-профиль"))
        self.assertEqual(app.merge_vibe_rules(merged, "Ищем кринж и взрывы смеха"), merged)
        only_auto = app.merge_vibe_rules("", "Ищем кринж")
        self.assertIn("Ищем кринж", only_auto)
        self.assertEqual(app.merge_vibe_rules("", ""), "")
        self.assertEqual(app.merge_vibe_rules("мои правила", ""), "мои правила")
        self.assertEqual(app.merge_vibe_rules("мои правила", "совет"), "мои правила\nАвто-профиль (под это видео): совет")

    def test_status_shows_type_weight_and_vibe_or_heuristic_mark(self):
        context = {"content_type": "Реакция на шоу", "motion_weight": 0.2,
                   "vibe_rules": "ищем кринж, сарказм и взрывы смеха"}
        status = app.format_auto_profile_status(context, llm_ready=True)
        self.assertEqual(
            status,
            "🧠 Авто-профиль: Реакция на шоу (вес экшена 20%) — ищем кринж, сарказм и взрывы смеха")
        fallback = app.format_auto_profile_status(context, llm_ready=False)
        self.assertIn("Авто-профиль (эвристика)", fallback)
        self.assertIn("20%", fallback)
        self.assertEqual(
            app.format_auto_profile_status({"motion_weight": 0}, llm_ready=True),
            "🧠 Авто-профиль (эвристика): Смешанный контент (вес экшена 0%)")


class AutoPipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(app, "CURRENT_DIR", self.temp))
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)
        self.duration = 40.0
        self.words = [
            {"word": "клатч", "start": 1.0 + index * 0.8, "end": 1.4 + index * 0.8}
            for index in range(12)
        ]
        self.segments = [{"start": 1.0, "end": 10.0, "text": "клатч века на миде"}]
        self.rms = np.full(40, 0.25)
        self.rms[[10, 30]] = 1.0
        self.motion = np.full(40, 0.3)
        self.motion[[15, 25]] = 1.6
        self.candidate = {
            "start": 10.0, "end": 30.0, "score": 80.0, "duration": 20.0,
            "text": "обсуждаем игру и реакцию", "context_before": "до",
            "context_after": "после",
        }

    def run_auto_pipeline(self, use_llm, detect_result=None):
        captured = {}
        mocks = {}
        args = dict(
            video_file=None, local_path_input=r"C:\videos\long.mp4", juicy_threshold=6.0,
            target_length=8, margin_v=420, max_clips=1, range_start_input="",
            range_end_input="", clip_format="9:16", crop_offset="Авто-трекинг",
            layout_mode="Обычный кроп", webcam_pos="Верхний левый угол",
            webcam_height_pct=30, webcam_zoom=1.35, webcam_offset_x=0, webcam_offset_y=0,
            webcam_face_center=False, subtitle_style=app.DEFAULT_SUBTITLE_STYLE,
            subtitle_font_size=68, whisper_language="Русский (ru)", use_llm=use_llm,
            llm_provider="Ollama локальная (без интернета)", llm_model="qwen3:8b",
            llm_base_url="http://127.0.0.1:11434/v1/chat/completions",
            llm_key_input="", progress=lambda *a, **k: None,
        )

        def fake_render(job, clips, settings, progress=None, status=""):
            captured["job"] = job
            captured["render_status"] = status
            yield "готово", []

        def fake_apply(settings, shortlist, status_cb=None):
            captured["apply_settings"] = dict(settings)
            return {"ok": False, "evaluated": 0, "from_cache": 0, "requested": 1,
                    "ads": 0, "prefiltered": 0, "skipped": 1, "invalid": 0,
                    "error": "тест"}

        options = {"profile": "auto", "custom_rules": "Сохраняй мои правила: драки и панчлайны",
                   "review": False, "rules": {}, "viral_hooks": False, "post_template": ""}
        token = app._FARM_RUN_OPTIONS.set(options)
        try:
            with contextlib.ExitStack() as stack:
                for target, kwargs in {
                    "resolve_video_source": dict(return_value=("source.mp4", "")),
                    "prepare_working_video": dict(return_value="source.mp4"),
                    "source_fingerprint": dict(return_value="auto-profile-test"),
                    "load_analysis_cache": dict(return_value=(
                        copy.deepcopy(self.words), copy.deepcopy(self.segments),
                        self.rms, self.motion, self.duration)),
                    "find_sentence_clips": dict(return_value=[dict(self.candidate)]),
                    "select_stratified_shortlist": dict(
                        side_effect=lambda candidates, total_duration, limit=None: list(candidates)),
                    "apply_llm_scores": dict(side_effect=fake_apply),
                    "find_action_peaks": dict(return_value=[]),
                    "find_juicy_clips": dict(return_value=[dict(self.candidate)]),
                    "render_prepared_clips": dict(side_effect=fake_render),
                }.items():
                    mocks[target] = stack.enter_context(mock.patch.object(app, target, **kwargs))
                if detect_result is not None:
                    captured["detector"] = stack.enter_context(
                        mock.patch.object(app, "detect_content_context",
                                          return_value=detect_result))
                messages = list(app.process_video(**args))
        finally:
            app._FARM_RUN_OPTIONS.reset(token)
        return messages, captured, mocks

    def test_llm_context_sets_scoring_weight_merges_rules_and_keeps_status(self):
        context = {"content_type": "Реакция на шоу", "motion_weight": 0.2,
                   "vibe_rules": "Ищем кринж, сарказм и взрывы смеха."}
        messages, captured, mocks = self.run_auto_pipeline(True, detect_result=context)
        detector = captured["detector"]
        self.assertEqual(detector.call_count, 1)
        args = detector.call_args.args
        self.assertEqual(args[0], self.segments)
        self.assertEqual(args[1], self.words)
        self.assertEqual(args[4], self.duration)
        detect_settings = args[5]
        self.assertIs(detect_settings["use_llm"], True)
        self.assertEqual(detect_settings["model"], "qwen3:8b")
        self.assertEqual(detect_settings["api_key"], "")
        self.assertTrue(detect_settings["local"])

        self.assertEqual(mocks["find_action_peaks"].call_args.kwargs["motion_weight"], 0.2)
        self.assertEqual(mocks["find_juicy_clips"].call_args.kwargs["motion_weight"], 0.2)
        rules = captured["apply_settings"]["custom_rules"]
        self.assertIn("Сохраняй мои правила: драки и панчлайны", rules)
        self.assertIn("Авто-профиль (под это видео): Ищем кринж, сарказм и взрывы смеха.", rules)
        self.assertLess(rules.index("Сохраняй"), rules.index("Авто-профиль"))

        job = captured["job"]
        self.assertEqual(job["profile"], "auto")
        self.assertEqual(job["settings"]["profile"], "auto")
        self.assertEqual(job["settings"]["custom_rules"],
                         "Сохраняй мои правила: драки и панчлайны")
        status = captured["render_status"]
        self.assertIn("🧠 Авто-профиль: Реакция на шоу (вес экшена 20%) — Ищем кринж", status)
        self.assertIn("LLM-отбор недоступен", status)
        self.assertTrue(any("Реакция на шоу" in message and "20%" in message
                            for message, _files in messages))

    def test_without_llm_pipeline_uses_heuristic_weight_and_reports_it(self):
        expected = app.estimate_heuristic_weights(
            self.words, self.rms, self.motion, self.duration)
        messages, captured, mocks = self.run_auto_pipeline(False)
        self.assertEqual(mocks["find_action_peaks"].call_args.kwargs["motion_weight"],
                         expected["motion_weight"])
        self.assertEqual(mocks["find_juicy_clips"].call_args.kwargs["motion_weight"],
                         expected["motion_weight"])
        self.assertNotIn("apply_settings", captured)
        status = captured["render_status"]
        self.assertIn("Авто-профиль (эвристика)", status)
        self.assertIn(expected["content_type"], status)
        self.assertIn("вес экшена", status)
        self.assertTrue(any("эвристика" in message for message, _files in messages))


if __name__ == "__main__":
    unittest.main()
