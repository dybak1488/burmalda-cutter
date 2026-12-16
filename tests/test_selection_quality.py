"""Package A regressions: provider-independent ads, score gate and fair LLM budgets.

No video, network, model downloads or output files: pipeline effects are intercepted.
"""

import contextlib
import copy
import io
import re
import unittest
from unittest import mock

import app


def candidate(start, score=90, text="обычная речь", duration=40):
    return dict(start=float(start), end=float(start + duration), duration=float(duration),
                score=score, text=text, context_before="", context_after="")


def verdict(score=80, is_ad=False):
    return dict(score=score, is_ad=is_ad, title="Момент")


class AdGuardTests(unittest.TestCase):
    def test_text_only_and_speechless_action_candidates(self):
        ad = candidate(0, text="наш промокод для зрителей")
        action = candidate(80, text=app.ACTION_MUTE_TEXT)
        kept, rejected = app.filter_ad_candidates([ad, action])
        self.assertEqual(kept, [action])
        self.assertEqual(rejected, 1)

    def test_math_candidate_without_text_uses_overlapping_words(self):
        item = dict(start=10., end=50., duration=40., score=90)
        words = [dict(word="промокод", start=9.8, end=10.2)]
        kept, rejected = app.filter_ad_candidates([item], words, [])
        self.assertEqual(kept, [])
        self.assertEqual(rejected, 1)

    def test_segment_text_is_used_if_whisper_has_no_words(self):
        segments = [dict(start=15., end=18., text="ссылка в описании")]
        self.assertEqual(app.filter_ad_candidates([candidate(10)], [], segments)[0], [])

    def test_nearby_ad_is_blocked_but_distant_ad_is_not(self):
        segments = [dict(start=0., end=5., text="промокод")]
        kept, rejected = app.filter_ad_candidates([candidate(10), candidate(100)], [], segments)
        self.assertEqual([c["start"] for c in kept], [100.])
        self.assertEqual(rejected, 1)

    def test_known_ban_is_filtered_before_math_overlap_selection(self):
        words = [dict(word="обычно", start=float(t), end=float(t + .5))
                 for t in range(0, 120, 5)]

        def score(words, rms, motion, start, end, total, **kwargs):
            return 99 if start < 40 else 80

        with mock.patch.object(app, "score_clip_candidate", side_effect=score):
            picked = app.find_juicy_clips(
                words, [], [1.] * 120, [1.] * 120, 120., target_len=40,
                juicy_threshold=75, max_clips=1, blocked_intervals=[(0., 40.)])
        self.assertEqual(len(picked), 1)
        self.assertGreaterEqual(picked[0]["start"], 40.)

    def test_known_ad_interval_blocks_shifted_windows_not_touching_ones(self):
        items = [candidate(20), candidate(50), candidate(100)]
        kept, rejected = app.filter_ad_candidates(items, blocked_intervals=[(0., 50.)])
        self.assertEqual([c["start"] for c in kept], [50., 100.])
        self.assertEqual(rejected, 1)


class ShortlistCoverageTests(unittest.TestCase):
    def test_four_hour_stream_includes_first_and_last_buckets(self):
        items = [candidate(i * 600) for i in range(24)]
        picked = app.select_stratified_shortlist(items, 14400, limit=16)
        starts = [c["start"] for c in picked]
        self.assertEqual(len(picked), 16)
        self.assertEqual(len(set(starts)), 16)
        self.assertEqual(starts[0], 0.)
        self.assertEqual(starts[-1], 13800.)
        self.assertLessEqual(max(b - a for a, b in zip(starts, starts[1:])), 1200.)

    def test_sparse_buckets_do_not_consume_slots(self):
        items = [candidate(t) for t in (0, 10, 6000, 6010, 13800, 13810)]
        picked = app.select_stratified_shortlist(items, 14400, limit=4)
        self.assertEqual([c["start"] for c in picked], [0., 10., 6000., 13800.])

    def test_one_slot_chooses_strongest_not_first(self):
        picked = app.select_stratified_shortlist(
            [candidate(0, 60), candidate(1200, 95), candidate(2400, 80)], 3000, limit=1)
        self.assertEqual(picked[0]["start"], 1200.)

    def test_range_anchor_not_first_candidate_defines_buckets(self):
        items = [candidate(1100, 90), candidate(1500, 80), candidate(1900, 70)]
        picked = app.select_stratified_shortlist(items, 3000, limit=2, range_start=900.)
        self.assertEqual([c["start"] for c in picked], [1100., 1500.])

    def test_long_manual_range_still_includes_its_end(self):
        items = [candidate(7200 + i * 600) for i in range(24)]
        picked = app.select_stratified_shortlist(items, 21600, limit=16, range_start=7200.)
        self.assertEqual((picked[0]["start"], picked[-1]["start"]), (7200., 21000.))


class EvaluationOrderTests(unittest.TestCase):
    SETTINGS = dict(base_url="http://localhost:11434/v1/chat/completions",
                    api_key="", model="qwen3:8b", local=True)

    def setUp(self):
        app.STOP_EVENT.clear()

    def tearDown(self):
        app.STOP_EVENT.clear()

    def test_strong_late_candidate_is_scored_before_weak_early_one(self):
        items = [candidate(0, 50, "early"), candidate(1200, 95, "late")]
        calls = []

        def answer(base, key, model, prompt, **kwargs):
            calls.append(prompt)
            return {"items": [dict(id=1, **verdict(91)), dict(id=2, **verdict(52))]}

        with mock.patch.object(app, "load_llm_verdict", return_value=None), \
                mock.patch.object(app, "save_llm_verdict") as save, \
                mock.patch.object(app, "call_llm_json", side_effect=answer):
            summary = app.apply_llm_scores(self.SETTINGS, items)
        self.assertLess(calls[0].index("[target] late"), calls[0].index("[target] early"))
        self.assertEqual([c["llm"]["score"] for c in items], [52, 91])
        self.assertEqual(summary["evaluated"], 2)
        self.assertIn("late", save.call_args_list[0].args[1])
        self.assertEqual(save.call_args_list[0].args[2]["score"], 91)
        self.assertIn("early", save.call_args_list[1].args[1])

    def test_other_bucket_gets_a_slot_before_second_candidate_of_same_bucket(self):
        items = [candidate(0, 99, "first"), candidate(60, 98, "same bucket"),
                 candidate(1200, 70, "other bucket")]
        prompts = []

        def answer(base, key, model, prompt, **kwargs):
            prompts.append(prompt)
            ids = [int(i) for i in re.findall(r"^\[(\d+)\]", prompt, re.M)]
            return {"items": [dict(id=i, **verdict()) for i in ids]}

        with mock.patch.object(app, "load_llm_verdict", return_value=None), \
                mock.patch.object(app, "save_llm_verdict"), \
                mock.patch.object(app, "call_llm_json", side_effect=answer):
            app.apply_llm_scores(self.SETTINGS, items)
        self.assertIn("[target] other bucket", prompts[0])
        self.assertNotIn("[target] same bucket", prompts[0])
        self.assertIn("[target] same bucket", prompts[1])

    def test_budget_keeps_strongest_first_batch_with_correct_indices(self):
        items = [candidate(0, 50, "early"), candidate(600, 80, "middle"),
                 candidate(1200, 95, "late")]
        clock = {"now": 1000.}

        def answer(*args, **kwargs):
            clock["now"] += 400.
            return {"items": [dict(id=1, **verdict(95)), dict(id=2, **verdict(80))]}

        with mock.patch.object(app.time, "time", side_effect=lambda: clock["now"]), \
                mock.patch.object(app, "load_llm_verdict", return_value=None), \
                mock.patch.object(app, "save_llm_verdict"), \
                mock.patch.object(app, "call_llm_json", side_effect=answer):
            summary = app.apply_llm_scores(self.SETTINGS, items)
        self.assertNotIn("llm", items[0])
        self.assertEqual(items[1]["llm"]["score"], 80)
        self.assertEqual(items[2]["llm"]["score"], 95)
        self.assertTrue(summary["budget_hit"])
        self.assertEqual(summary["skipped"], 1)

    def test_cached_candidate_is_not_requested_again(self):
        items = [candidate(0, 99, "cached"), candidate(1200, 80, "fresh")]

        def load(model, text, provider=""):
            return verdict(88) if "cached" in text else None

        with mock.patch.object(app, "load_llm_verdict", side_effect=load), \
                mock.patch.object(app, "save_llm_verdict"), \
                mock.patch.object(app, "call_llm_json",
                                  return_value={"items": [dict(id=1, **verdict())]}) as call:
            summary = app.apply_llm_scores(self.SETTINGS, items)
        self.assertNotIn("[target] cached", call.call_args.args[3])
        self.assertEqual(summary["from_cache"], 1)
        self.assertEqual(summary["evaluated"], 1)


class PipelineSelectionTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()

    def tearDown(self):
        app.STOP_EVENT.clear()

    def pipeline(self, sentences, verdicts=None, math=None, summary=None,
                 words=None, segments=None, **overrides):
        args = dict(
            video_file=None, local_path_input="source.mp4", juicy_threshold=75,
            target_length=40, margin_v=420, max_clips=0, range_start_input="",
            range_end_input="", clip_format="9:16", crop_offset="Центр",
            layout_mode="Обычный кроп", webcam_pos="Верхний левый угол",
            webcam_height_pct=30, webcam_zoom=1.35, webcam_offset_x=0,
            webcam_offset_y=0, webcam_face_center=False,
            subtitle_style=app.DEFAULT_SUBTITLE_STYLE, subtitle_font_size=68,
            use_llm=True, llm_provider="Ollama локальная (без интернета)",
            llm_model="qwen3:8b", llm_base_url="http://localhost:11434/v1/chat/completions",
            llm_key_input="", progress=lambda *a, **k: None)
        args.update(overrides)
        captured = {}

        def apply(settings, shortlist, status_cb=None):
            captured["shortlist"] = copy.deepcopy(shortlist)
            captured["settings"] = dict(settings)
            for item in shortlist:
                result = (verdicts or {}).get(item["start"])
                if result is not None:
                    item["llm"] = dict(result)
            if summary is not None:
                return dict(summary)
            evaluated = sum("llm" in c for c in shortlist)
            return dict(ok=bool(evaluated), evaluated=evaluated, from_cache=0,
                        ads=sum(c.get("llm", {}).get("is_ad", False) for c in shortlist),
                        prefiltered=0, skipped=len(shortlist) - evaluated, invalid=0,
                        error="provider unavailable")

        def cache(*a, **k):
            return copy.deepcopy(words or []), copy.deepcopy(segments or []), [1.] * 4000, [1.] * 4000, 4000.

        patches = {
            "resolve_video_source": dict(return_value=("source.mp4", "")),
            "prepare_working_video": dict(return_value="source.mp4"),
            "source_fingerprint": dict(return_value="test"),
            "load_analysis_cache": dict(side_effect=cache),
            "llm_api_key": dict(return_value=""),
            "find_sentence_clips": dict(return_value=copy.deepcopy(sentences)),
            "find_action_peaks": dict(return_value=[]),
            "score_clip_candidate": dict(return_value=90),
            "apply_llm_scores": dict(side_effect=apply),
            "find_juicy_clips": dict(return_value=copy.deepcopy(math or [])),
            "create_ass_subtitles": dict(return_value=None),
            "render_clip_ffmpeg": dict(return_value=None),
        }
        with contextlib.ExitStack() as stack:
            mocks = {name: stack.enter_context(mock.patch.object(app, name, **kwargs))
                     for name, kwargs in patches.items()}
            with contextlib.redirect_stdout(io.StringIO()):
                messages = list(app.process_video(**args))
            captured["renders"] = [call.kwargs["start_t"]
                                   for call in mocks["render_clip_ffmpeg"].call_args_list]
            captured["math_calls"] = mocks["find_juicy_clips"].call_args_list
            captured["apply_calls"] = mocks["apply_llm_scores"].call_count
        return messages[-1][0], captured

    def test_zero_and_below_threshold_never_render_or_fallback(self):
        message, result = self.pipeline([candidate(0), candidate(100)],
                                        {0.: verdict(0), 100.: verdict(74)},
                                        math=[candidate(200)])
        self.assertEqual(result["renders"], [])
        self.assertEqual(result["math_calls"], [])
        self.assertIn("2 оценённых окон ниже порога", message)
        self.assertNotIn("Все кандидаты отсеяны как рекламные", message)

    def test_threshold_is_inclusive_and_limit_is_after_score_gate(self):
        _, result = self.pipeline([candidate(0), candidate(100), candidate(200)],
                                  {0.: verdict(74), 100.: verdict(75), 200.: verdict(90)},
                                  max_clips=1)
        self.assertEqual(result["renders"], [200.])
        _, result = self.pipeline([candidate(0)], {0.: verdict(75)})
        self.assertEqual(result["renders"], [0.])

    def test_ads_do_not_take_final_clip_limit(self):
        _, result = self.pipeline([candidate(0), candidate(100)],
                                  {0.: verdict(99, True), 100.: verdict(80)}, max_clips=1)
        self.assertEqual(result["renders"], [100.])

    def test_stop_phrases_are_removed_before_shortlist_and_dedup(self):
        _, result = self.pipeline([candidate(0, text="промокод"), candidate(10)],
                                  {10.: verdict(80)})
        self.assertEqual([c["start"] for c in result["shortlist"]], [10.])
        self.assertEqual(result["renders"], [10.])

    def test_provider_failure_keeps_stop_filter_and_applies_limit_last(self):
        message, result = self.pipeline([candidate(300)], math=[
            candidate(0, 99, "промокод"), candidate(100, 90), candidate(200, 80)], max_clips=1)
        self.assertEqual(result["renders"], [100.])
        self.assertEqual(result["math_calls"][0].kwargs["max_clips"], 0)
        self.assertIn("AI-проверка не выполнена", message)

    def test_missing_cloud_key_still_blocks_ads(self):
        _, result = self.pipeline([], math=[candidate(0, text="промокод"), candidate(100)],
                                  llm_provider=app.DEFAULT_LLM_PROVIDER,
                                  llm_base_url="https://example.invalid/v1/chat/completions")
        self.assertEqual(result["apply_calls"], 0)
        self.assertEqual(result["renders"], [100.])

    def test_math_only_still_blocks_ads_without_candidate_text(self):
        math = [dict(start=0., end=40., duration=40., score=99), candidate(100)]
        words = [dict(word="промокод", start=1., end=2.)]
        _, result = self.pipeline([], math=math, words=words, use_llm=False)
        self.assertEqual(result["renders"], [100.])

    def test_failed_stage_cannot_resurrect_known_ad_under_shifted_window(self):
        summary = dict(ok=False, error="provider unavailable")
        _, result = self.pipeline([candidate(0)], {0.: verdict(0, True)},
                                  math=[candidate(10), candidate(100)], summary=summary)
        self.assertEqual(result["renders"], [100.])

    def test_all_prefiltered_ads_do_not_trigger_network_or_render(self):
        message, result = self.pipeline([candidate(0, text="промокод")],
                                        math=[candidate(0, text="промокод")])
        self.assertEqual(result["apply_calls"], 0)
        self.assertEqual(result["renders"], [])
        self.assertIn("до LLM", message)
        self.assertNotIn("провайдер", message.lower())

    def test_partial_success_keeps_unscored_candidates_with_math_score(self):
        message, result = self.pipeline([candidate(0), candidate(100)], {100.: verdict(80)})
        self.assertEqual(result["renders"], [0., 100.])
        self.assertEqual(result["math_calls"], [])
        self.assertIn("без оценки: 1", message)

    def test_nonbudget_failure_is_not_described_as_budget_exhaustion(self):
        summary = dict(ok=True, evaluated=1, from_cache=0, ads=0, prefiltered=0,
                       skipped=1, invalid=1, error="", provider_down=True, budget_hit=False)
        message, result = self.pipeline([candidate(0), candidate(100)],
                                        {0.: verdict(20)}, summary=summary)
        # the unscored candidate keeps its math score instead of being silently dropped
        self.assertEqual(result["renders"], [100.])
        self.assertIn("неоценённые остались с математическим скором", message)
        self.assertNotIn("не успели пройти оценку", message)
        self.assertIn("ниже порога", message)

    def test_cache_hits_count_as_evaluated_in_status(self):
        summary = dict(ok=True, evaluated=0, from_cache=1, ads=0, prefiltered=0,
                       skipped=0, invalid=0, error="")
        message, result = self.pipeline([candidate(0)], {0.: verdict(80)}, summary=summary)
        self.assertEqual(result["renders"], [0.])
        self.assertIn("оценено 1 из 1", message)

    def test_manual_interval_is_used_by_shortlist_and_request_order(self):
        _, result = self.pipeline([candidate(1100), candidate(1500)],
                                  {1100.: verdict(), 1500.: verdict()},
                                  range_start_input="900", range_end_input="3000")
        self.assertEqual([c["start"] for c in result["shortlist"]], [1100., 1500.])
        self.assertEqual(result["settings"]["range_start"], 900.)


if __name__ == "__main__":
    unittest.main()
