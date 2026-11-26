"""Тесты локального режима LLM: короткий шортлист, бюджет времени, статус в плашке."""

import os
import re
import unittest
import uuid
from unittest import mock

import app


def make_candidates(count, tag, context=12):
    """Кандидаты с уникальным текстом, чтобы не задевать реальный кеш вердиктов."""
    items = []
    for index in range(count):
        text = "локальный тест %s фрагмент %d" % (tag, index)
        items.append({
            "start": index * 40.0,
            "end": index * 40.0 + 25.0,
            "duration": 25.0,
            "score": 50,
            "text": text,
            "context_before": "до " * context,
            "context_after": "после " * context,
            "ad_scan_text": "до %s после" % text,
        })
    return items


LOCAL_SETTINGS = {
    "base_url": "http://127.0.0.1:11434/v1/chat/completions",
    "api_key": "",
    "model": "qwen3:8b",
    "label": "Ollama / qwen3:8b",
    "local": True,
}

CLOUD_SETTINGS = {
    "base_url": "https://example.invalid/v1/chat/completions",
    "api_key": "key",
    "model": "test-model",
    "label": "Test / test-model",
    "local": False,
}


class LocalLimitTests(unittest.TestCase):
    def test_local_limits_are_tuned_for_8b_models(self):
        self.assertEqual(app.LLM_MAX_CANDIDATES, 48)
        self.assertEqual(app.LLM_LOCAL_MAX_CANDIDATES, 16)
        self.assertEqual(app.LLM_LOCAL_BATCH_SIZE, 2, "пара фрагментов — короткий JSON")
        self.assertEqual(app.LLM_LOCAL_NUM_CTX, 4096)
        self.assertEqual(app.LLM_LOCAL_NUM_PREDICT, 768)
        self.assertEqual(app.LLM_TIMEOUT_SECONDS, 90, "холодная загрузка 8B в первом запросе")
        self.assertEqual(app.LLM_CLOUD_BUDGET_SECONDS, 60)
        self.assertEqual(app.LLM_LOCAL_BUDGET_SECONDS, 300)
        self.assertEqual(app.LLM_LOCAL_CONTEXT_CHARS, 140)

    def test_local_budget_fits_all_batches(self):
        # 16 кандидатов по 2 в батче = 8 запросов; бюджет должен покрыть их с запасом
        batches = app.LLM_LOCAL_MAX_CANDIDATES // app.LLM_LOCAL_BATCH_SIZE
        self.assertLessEqual(batches * 25, app.LLM_LOCAL_BUDGET_SECONDS)

    def test_shortlist_limit_switches_on_the_endpoint(self):
        self.assertEqual(app.llm_shortlist_limit(True), app.LLM_LOCAL_MAX_CANDIDATES)
        self.assertEqual(app.llm_shortlist_limit(False), app.LLM_MAX_CANDIDATES)
        self.assertEqual(app.llm_shortlist_limit(local=True), 16)

    def test_cloud_shortlist_keeps_the_old_default(self):
        self.assertEqual(app.select_stratified_shortlist.__defaults__[-1],
                         app.LLM_MAX_CANDIDATES)


class PromptTrimmingTests(unittest.TestCase):
    def items(self):
        return [{
            "id": 1,
            "timecode": "01:00–01:30",
            "duration": 30.0,
            "text": "сам фрагмент",
            "context_before": "а" * 400,
            "context_after": "б" * 400,
        }]

    def test_local_prompt_keeps_only_the_tail_and_head_of_context(self):
        prompt = app._build_llm_prompt(self.items(), local=True)
        limit = app.LLM_LOCAL_CONTEXT_CHARS
        self.assertIn("…" + "а" * limit, prompt, "до фрагмента остаётся хвост контекста")
        self.assertIn("б" * limit + "…", prompt, "после фрагмента остаётся начало")
        self.assertNotIn("а" * (limit + 1), prompt)
        self.assertNotIn("б" * (limit + 1), prompt)
        self.assertIn("[target] сам фрагмент", prompt)

    def test_cloud_prompt_is_untouched(self):
        prompt = app._build_llm_prompt(self.items())
        self.assertIn("а" * 400, prompt)
        self.assertIn("б" * 400, prompt)

    def test_short_context_is_not_marked_with_ellipsis(self):
        items = [{"id": 1, "timecode": "00:10–00:20", "duration": 10.0, "text": "т",
                  "context_before": "короткий", "context_after": "контекст"}]
        prompt = app._build_llm_prompt(items, local=True)
        self.assertIn("[before] короткий", prompt)
        self.assertNotIn("…", prompt)


class BudgetTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.tag = uuid.uuid4().hex[:8]
        self.created = []
        self.candidates = make_candidates(8, self.tag)
        for candidate in self.candidates:
            self.created.append(app._llm_cache_text(candidate))

    def tearDown(self):
        app.STOP_EVENT.clear()
        for text in self.created:
            for settings in (LOCAL_SETTINGS, CLOUD_SETTINGS):
                path = app._llm_cache_path(settings["model"], text, settings["base_url"])
                if os.path.isfile(path):
                    os.remove(path)

    def answers(self, ids):
        return {"items": [{"id": i, "score": 80, "is_ad": False, "title": "ок"}
                          for i in ids]}

    def test_budget_stops_the_stage_and_keeps_scored_fragments(self):
        clock = {"now": 1000.0}
        seen = []

        def fake_call(base_url, api_key, model, prompt, timeout=None, error_sink=None,
                      deadline=None):
            ids = [int(m) for m in re.findall(r"^\[(\d+)\]", prompt, flags=re.M)]
            seen.append(timeout)
            clock["now"] += 400.0          # один батч «съел» больше, чем весь бюджет (300 с)
            return self.answers(ids)

        with mock.patch.object(app.time, "time", lambda: clock["now"]), \
                mock.patch.object(app, "call_llm_json", side_effect=fake_call):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, self.candidates)

        # первый батч из LLM_LOCAL_BATCH_SIZE прошёл, второй уже не начинался
        self.assertEqual(summary["evaluated"], app.LLM_LOCAL_BATCH_SIZE)
        self.assertEqual(summary["skipped"], len(self.candidates) - app.LLM_LOCAL_BATCH_SIZE)
        self.assertTrue(summary["budget_hit"])
        self.assertEqual(summary["budget_seconds"], app.LLM_LOCAL_BUDGET_SECONDS)
        self.assertEqual(seen, [app.LLM_TIMEOUT_SECONDS])

    def test_local_budget_is_longer_than_cloud(self):
        with mock.patch.object(app, "call_llm_json", side_effect=lambda *a, **k: None):
            local = app.apply_llm_scores(LOCAL_SETTINGS, make_candidates(2, self.tag + "l"))
            cloud = app.apply_llm_scores(CLOUD_SETTINGS, make_candidates(2, self.tag + "c"))
        self.assertEqual(local["budget_seconds"], 300)
        self.assertEqual(cloud["budget_seconds"], 60)

    def test_stop_event_ends_the_stage_before_any_request(self):
        explosion = AssertionError("модель не должна вызываться после Stop")
        app.STOP_EVENT.set()
        with mock.patch.object(app, "call_llm_json", side_effect=explosion):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, self.candidates)
        self.assertEqual(summary["evaluated"], 0)
        self.assertEqual(summary["skipped"], len(self.candidates))
        self.assertTrue(summary["stopped"], "Stop отмечается отдельно от бюджета")
        self.assertFalse(summary["budget_hit"], "бюджет тут не при чём")

    def test_status_callback_reports_batches(self):
        messages = []
        with mock.patch.object(app, "call_llm_json",
                               side_effect=lambda base, key, model, prompt, **kw:
                               self.answers([int(m) for m in __import__("re").findall(
                                   r"^\[(\d+)\]", prompt, flags=re.M)])):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, self.candidates,
                                           status_cb=messages.append)

        self.assertEqual(summary["evaluated"], len(self.candidates))
        self.assertTrue(messages, "перед батчем должен приходить статус")
        self.assertIn("батч 1/", messages[0])
        self.assertIn("оценено", messages[0])
        self.assertIn("осталось", messages[0])

    def test_broken_status_callback_does_not_break_scoring(self):
        def boom(message):
            raise RuntimeError("UI умер")
        with mock.patch.object(app, "call_llm_json",
                               side_effect=lambda base, key, model, prompt, **kw:
                               self.answers([int(m) for m in __import__("re").findall(
                                   r"^\[(\d+)\]", prompt, flags=re.M)])):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, self.candidates, status_cb=boom)
        self.assertEqual(summary["evaluated"], len(self.candidates))


class StopBeforeNetworkTests(unittest.TestCase):
    def test_call_llm_json_returns_none_after_stop(self):
        app.STOP_EVENT.set()
        try:
            with mock.patch.object(app.urllib.request, "urlopen",
                                   side_effect=AssertionError("не должно быть сети")):
                result = app.call_llm_json("https://example.invalid/v1/chat/completions",
                                           "key", "model", "промпт")
        finally:
            app.STOP_EVENT.clear()
        self.assertIsNone(result)


class ProcessVideoLimitTests(unittest.TestCase):
    """Сквозная проверка: process_video сам выбирает лимит по endpoint."""

    def run_pipeline(self, base_url, provider):
        captured = {}
        words = [{"word": "клатч", "start": 1.0, "end": 1.4}]
        segments = [{"start": 1.0, "end": 6.0, "text": "клатч века"}]
        candidate = {"start": 10.0, "end": 40.0, "score": 50.0, "duration": 30.0,
                     "text": "клатч века на миде", "context_before": "до",
                     "context_after": "после"}

        def fake_shortlist(candidates, total_duration, limit=None):
            captured["limit"] = limit
            return [candidate]

        def fake_apply(settings, shortlist, status_cb=None):
            captured["status_cb"] = status_cb
            return {"ok": False, "evaluated": 0, "from_cache": 0, "requested": 0, "ads": 0,
                    "prefiltered": 0, "skipped": 0, "invalid": 0, "error": "тест"}

        args = dict(
            video_file=None, local_path_input=r"C:\videos\long.mp4", juicy_threshold=6.0,
            target_length=8, margin_v=420, max_clips=1, range_start_input="",
            range_end_input="", clip_format="9:16", crop_offset="Авто-трекинг",
            layout_mode="Обычный кроп", webcam_pos="Верхний левый угол",
            webcam_height_pct=30, webcam_zoom=1.35, webcam_offset_x=0, webcam_offset_y=0,
            webcam_face_center=False, subtitle_style=app.DEFAULT_SUBTITLE_STYLE,
            subtitle_font_size=68, show_hook_title=True, whisper_language="Русский (ru)",
            jump_cuts=False, use_llm=True, llm_provider=provider, llm_model="qwen3:8b",
            llm_base_url=base_url, llm_key_input="key", progress=lambda *a, **k: None,
        )

        with mock.patch.object(app, "resolve_video_source", return_value=("C:\\v.mp4", None)), \
                mock.patch.object(app, "prepare_working_video", return_value="work.mp4"), \
                mock.patch.object(app, "source_fingerprint", return_value="fp"), \
                mock.patch.object(app, "load_analysis_cache",
                                  return_value=(words, segments, [0.4] * 40, [5.0] * 40, 40.0)), \
                mock.patch.object(app, "find_sentence_clips", return_value=[dict(candidate)]), \
                mock.patch.object(app, "find_action_peaks", return_value=[]), \
                mock.patch.object(app, "select_stratified_shortlist", side_effect=fake_shortlist), \
                mock.patch.object(app, "apply_llm_scores", side_effect=fake_apply), \
                mock.patch.object(app, "find_juicy_clips", return_value=[]):
            for _html, _files in app.process_video(**args):
                pass
        return captured

    def test_local_endpoint_gets_the_short_shortlist(self):
        captured = self.run_pipeline("http://127.0.0.1:11434/v1/chat/completions",
                                     "Ollama локальная (без интернета)")
        self.assertEqual(captured["limit"], app.LLM_LOCAL_MAX_CANDIDATES)
        self.assertTrue(callable(captured["status_cb"]))

    def test_cloud_endpoint_keeps_the_big_shortlist(self):
        captured = self.run_pipeline("https://api.groq.com/openai/v1/chat/completions",
                                     "Groq — llama-3.3-70b (бесплатно)")
        self.assertEqual(captured["limit"], app.LLM_MAX_CANDIDATES)


class FallbackTests(unittest.TestCase):
    """prefiltered без живых оценок — это не успешный этап, а повод для мат-скоринга."""

    def setUp(self):
        app.STOP_EVENT.clear()
        self.tag = uuid.uuid4().hex[:8]
        self.created = []

    def tearDown(self):
        app.STOP_EVENT.clear()
        for text in self.created:
            for settings in (LOCAL_SETTINGS, CLOUD_SETTINGS):
                path = app._llm_cache_path(settings["model"], text, settings["base_url"])
                if os.path.isfile(path):
                    os.remove(path)

    def candidates(self, ad_count, plain_count):
        items = make_candidates(ad_count + plain_count, self.tag)
        for index in range(ad_count):
            items[index]["text"] = "по ссылке в описании промокод %s" % self.tag
            items[index]["ad_scan_text"] = items[index]["text"]
        for item in items:
            self.created.append(app._llm_cache_text(item))
        return items

    def test_only_prefiltered_is_not_a_success(self):
        candidates = self.candidates(ad_count=1, plain_count=3)
        with mock.patch.object(app, "call_llm_json", return_value=None):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, candidates)

        self.assertEqual(summary["prefiltered"], 1)
        self.assertEqual(summary["evaluated"], 0)
        self.assertEqual(summary["skipped"], 3)
        self.assertFalse(summary["ok"], "стоп-фраза не заменяет работу модели")
        self.assertIn("не оценила ни одного кандидата", summary["error"])
        self.assertIn("3 фрагм. без оценки", summary["error"])

    def test_budget_failure_names_the_seconds(self):
        candidates = self.candidates(ad_count=1, plain_count=3)
        clock = {"now": 1000.0}

        def slow_call(base_url, api_key, model, prompt, timeout=None, error_sink=None,
                      deadline=None):
            clock["now"] += 400.0          # модель не уложилась в бюджет
            return None

        with mock.patch.object(app.time, "time", lambda: clock["now"]), \
                mock.patch.object(app, "call_llm_json", side_effect=slow_call):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, candidates)

        self.assertFalse(summary["ok"])
        self.assertTrue(summary["budget_hit"])
        self.assertIn("300", summary["error"], "в ошибке видно, из-за какого бюджета встали")

    def test_prefiltered_plus_scored_is_a_success(self):
        candidates = self.candidates(ad_count=1, plain_count=2)
        with mock.patch.object(app, "call_llm_json",
                               side_effect=lambda base, key, model, prompt, **kw:
                               {"items": [{"id": int(m), "score": 70, "is_ad": False,
                                           "title": "ок"}
                                          for m in re.findall(r"^\[(\d+)\]", prompt, flags=re.M)]}):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, candidates)

        self.assertEqual(summary["prefiltered"], 1)
        self.assertEqual(summary["evaluated"], 2)
        self.assertTrue(summary["ok"])

    def test_dead_provider_is_not_hammered(self):
        candidates = self.candidates(ad_count=0, plain_count=4)
        calls = []

        def no_answer(*args, **kwargs):
            calls.append(1)
            return None

        with mock.patch.object(app, "call_llm_json", side_effect=no_answer):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, candidates)

        self.assertFalse(summary["ok"])
        self.assertTrue(summary.get("provider_down"))
        self.assertLessEqual(len(calls), 2, "после двух пустых ответов этап останавливается")
        self.assertEqual(summary["skipped"], 4)

    def test_failure_reports_the_budget_not_the_ads(self):
        candidates = self.candidates(ad_count=2, plain_count=2)
        app.STOP_EVENT.set()
        with mock.patch.object(app, "call_llm_json",
                               side_effect=AssertionError("модель не должна вызываться")):
            summary = app.apply_llm_scores(LOCAL_SETTINGS, candidates)
        self.assertFalse(summary["ok"])
        self.assertIn("не оценила ни одного кандидата", summary["error"])


class FallbackMessageTests(unittest.TestCase):
    """process_video не должен врать «всё реклама», если часть кандидатов не успела."""

    def run_pipeline(self, summary, shortlist):
        messages = []
        args = dict(
            video_file=None, local_path_input=r"C:\videos\long.mp4", juicy_threshold=6.0,
            target_length=8, margin_v=420, max_clips=2, range_start_input="",
            range_end_input="", clip_format="9:16", crop_offset="Авто-трекинг",
            layout_mode="Обычный кроп", webcam_pos="Верхний левый угол",
            webcam_height_pct=30, webcam_zoom=1.35, webcam_offset_x=0, webcam_offset_y=0,
            webcam_face_center=False, subtitle_style=app.DEFAULT_SUBTITLE_STYLE,
            subtitle_font_size=68, show_hook_title=True, whisper_language="Русский (ru)",
            jump_cuts=False, use_llm=True, llm_provider="Ollama локальная (без интернета)",
            llm_model="qwen3:8b", llm_base_url="http://127.0.0.1:11434/v1/chat/completions",
            llm_key_input="", progress=lambda *a, **k: None,
        )
        words = [{"word": "клатч", "start": 1.0, "end": 1.4}]
        segments = [{"start": 1.0, "end": 6.0, "text": "клатч века"}]

        with mock.patch.object(app, "resolve_video_source", return_value=("C:\\v.mp4", None)), \
                mock.patch.object(app, "prepare_working_video", return_value="work.mp4"), \
                mock.patch.object(app, "source_fingerprint", return_value="fp"), \
                mock.patch.object(app, "load_analysis_cache",
                                  return_value=(words, segments, [0.4] * 40, [5.0] * 40, 40.0)), \
                mock.patch.object(app, "find_sentence_clips", return_value=[dict(c) for c in shortlist]), \
                mock.patch.object(app, "find_action_peaks", return_value=[]), \
                mock.patch.object(app, "select_stratified_shortlist",
                                  side_effect=lambda cands, total_duration, limit=None: cands), \
                mock.patch.object(app, "apply_llm_scores", return_value=summary), \
                mock.patch.object(app, "find_juicy_clips", return_value=[]):
            for html, _files in app.process_video(**args):
                messages.append(html)
        return messages

    def test_partial_scoring_is_named_as_such(self):
        shortlist = [{"start": 10.0, "end": 40.0, "score": 50.0, "duration": 30.0,
                      "text": "рекламный фрагмент", "context_before": "", "context_after": "",
                      "llm": {"score": 0, "is_ad": True, "title": ""}}]
        summary = {"ok": True, "evaluated": 1, "from_cache": 0, "requested": 2, "ads": 1,
                   "prefiltered": 0, "skipped": 3, "invalid": 0, "error": "",
                   "label": "Ollama", "budget_seconds": 300, "budget_hit": True,
                   "stopped": False}
        messages = self.run_pipeline(summary, shortlist)
        last = messages[-1]
        self.assertIn("не успели пройти оценку", last)
        self.assertIn("3", last)
        self.assertIn("300", last)

    def test_full_rejection_still_says_ads(self):
        shortlist = [{"start": 10.0, "end": 40.0, "score": 50.0, "duration": 30.0,
                      "text": "рекламный фрагмент", "context_before": "", "context_after": "",
                      "llm": {"score": 0, "is_ad": True, "title": ""}}]
        summary = {"ok": True, "evaluated": 1, "from_cache": 0, "requested": 1, "ads": 1,
                   "prefiltered": 0, "skipped": 0, "invalid": 0, "error": "",
                   "label": "Ollama", "budget_seconds": 300, "budget_hit": False,
                   "stopped": False}
        messages = self.run_pipeline(summary, shortlist)
        self.assertIn("Все кандидаты отсеяны как рекламные вставки", messages[-1])


if __name__ == "__main__":
    unittest.main()
