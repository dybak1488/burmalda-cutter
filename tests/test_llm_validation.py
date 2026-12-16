"""Тесты строгой валидации ответов LLM.

Запуск из корня проекта:
    python -m unittest discover -s tests -v
"""

import json
import os
import re
import unittest
import uuid

import app


def make_candidates(count, tag):
    """Кандидаты с уникальным текстом, чтобы не задевать реальный кеш вердиктов."""
    items = []
    for index in range(count):
        text = "тест %s фрагмент %d" % (tag, index)
        items.append({
            "start": index * 30.0,
            "end": index * 30.0 + 25.0,
            "duration": 25.0,
            "score": 50,
            "text": text,
            "context_before": "контекст до",
            "context_after": "контекст после",
            "ad_scan_text": "контекст до %s контекст после" % text,
        })
    return items


SETTINGS = {
    "base_url": "https://example.invalid/v1/chat/completions",
    "api_key": "test-key",
    "model": "test-model",
    "label": "Test / test-model",
    "local": False,
}


class ParseJsonTests(unittest.TestCase):
    def test_plain_object(self):
        self.assertEqual(app._parse_llm_json('{"items": []}'), {"items": []})

    def test_markdown_fence(self):
        self.assertEqual(app._parse_llm_json('```json\n{"items": [1]}\n```'), {"items": [1]})

    def test_think_block_removed(self):
        self.assertEqual(app._parse_llm_json('<think>думаю</think>{"items": [1]}'), {"items": [1]})

    def test_truncated_think_is_not_json(self):
        self.assertIsNone(app._parse_llm_json("<think>оборвалось на полуслове"))

    def test_garbage(self):
        for bad in ("", None, "привет", "{", "null", "[1, 2, 3]"):
            with self.subTest(bad=bad):
                self.assertIsNone(app._parse_llm_json(bad))


class VerdictValidationTests(unittest.TestCase):
    def test_real_booleans_accepted(self):
        verdict = app._validate_verdict({"score": 77, "is_ad": False, "title": "Момент"})
        self.assertEqual(verdict["score"], 77)
        self.assertFalse(verdict["is_ad"])

        advert = app._validate_verdict({"score": 90, "is_ad": True, "title": "Реклама"})
        self.assertTrue(advert["is_ad"])
        self.assertEqual(advert["score"], 0, "реклама всегда получает 0")

    def test_string_booleans_are_rejected(self):
        for value in ("true", "false", "True", "False", "1", "0", 1, 0, None):
            with self.subTest(value=value):
                self.assertIsNone(
                    app._validate_verdict({"score": 50, "is_ad": value, "title": ""}),
                    "is_ad принимается только как настоящий boolean",
                )

    def test_missing_is_ad_is_rejected(self):
        self.assertIsNone(app._validate_verdict({"score": 50, "title": ""}))

    def test_score_range_and_types(self):
        self.assertEqual(app._validate_verdict({"score": 150, "is_ad": False, "title": ""})["score"], 100)
        self.assertEqual(app._validate_verdict({"score": -20, "is_ad": False, "title": ""})["score"], 0)
        self.assertEqual(app._validate_verdict({"score": "87", "is_ad": False, "title": ""})["score"], 87)
        self.assertEqual(app._validate_verdict({"score": "42,5", "is_ad": False, "title": ""})["score"], 43)
        self.assertEqual(app._validate_verdict({"score": 42.6, "is_ad": False, "title": ""})["score"], 43)

    def test_bad_scores_are_rejected(self):
        for bad in (True, False, None, "abc", float("nan"), float("inf"), [1], {}, {"a": 1}):
            with self.subTest(bad=bad):
                self.assertIsNone(app._validate_verdict({"score": bad, "is_ad": False, "title": ""}))

    def test_title_cleaning(self):
        verdict = app._validate_verdict({"score": 10, "is_ad": False,
                                         "title": '  "Привет\n  мир"  '})
        self.assertEqual(verdict["title"], "Привет мир")
        self.assertEqual(app._validate_verdict({"score": 10, "is_ad": False})["title"], "")
        self.assertEqual(app._validate_verdict({"score": 10, "is_ad": False, "title": 123})["title"], "")
        long_title = app._validate_verdict({"score": 10, "is_ad": False, "title": "а" * 500})["title"]
        self.assertEqual(len(long_title), 80)

    def test_payload_must_be_dict(self):
        for bad in (None, [], "text", 5):
            with self.subTest(bad=bad):
                self.assertIsNone(app._validate_verdict(bad))


class EntryIdTests(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(app._entry_id({"id": 3}), 3)
        self.assertEqual(app._entry_id({"id": "4"}), 4)

    def test_bad_ids(self):
        for bad in ({"id": True}, {"id": "abc"}, {"id": None}, {}, "not a dict", 5):
            with self.subTest(bad=bad):
                self.assertIsNone(app._entry_id(bad))


class ApplyScoresTests(unittest.TestCase):
    def setUp(self):
        self._real_call = app.call_llm_json
        self.tag = uuid.uuid4().hex[:8]
        self.created_texts = []

    def tearDown(self):
        app.call_llm_json = self._real_call
        for text in self.created_texts:
            path = app._llm_cache_path(SETTINGS["model"], text, SETTINGS["base_url"])
            if os.path.isfile(path):
                os.remove(path)

    def _stub(self, answers):
        """answers(ids) → payload; пишет тексты во временный кеш."""
        def fake(base_url, api_key, model, prompt, timeout=120, error_sink=None,
                 deadline=None):
            ids = [int(match) for match in re.findall(r"^\[(\d+)\]", prompt, flags=re.M)]
            return answers(ids)
        app.call_llm_json = fake

    def _run(self, count=3):
        candidates = make_candidates(count, self.tag)
        for candidate in candidates:
            self.created_texts.append(app._llm_cache_text(candidate))
        summary = app.apply_llm_scores(SETTINGS, candidates)
        return summary, candidates

    def test_garbage_answers_never_raise(self):
        payloads = [None, {}, {"items": "nope"}, {"items": [None, 5, {"id": 1}]}, ["x"], {"items": {}}]
        for payload in payloads:
            with self.subTest(payload=payload):
                self._stub(lambda ids, p=payload: p)
                summary, candidates = self._run()
                self.assertIsInstance(summary, dict)
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["evaluated"], 0)
                self.assertTrue(all("llm" not in c or c["llm"] is None for c in candidates))

    def test_string_false_is_not_an_ad(self):
        self._stub(lambda ids: {"items": [{"id": i, "score": 90, "is_ad": "false", "title": "t"}
                                          for i in ids]})
        summary, candidates = self._run()
        self.assertEqual(summary["evaluated"], 0)
        self.assertEqual(summary["ads"], 0)
        self.assertFalse(any((c.get("llm") or {}).get("is_ad") for c in candidates),
                         "строка 'false' не должна превращаться в рекламу")

    def test_string_true_is_not_an_ad_either(self):
        self._stub(lambda ids: {"items": [{"id": i, "score": 90, "is_ad": "true", "title": "t"}
                                          for i in ids]})
        summary, _ = self._run()
        self.assertEqual(summary["evaluated"], 0)
        self.assertEqual(summary["ads"], 0)

    def test_partial_answer_is_retried(self):
        def answers(ids):
            return {"items": [{"id": i, "score": 60, "is_ad": False, "title": "T%d" % i}
                              for i in ids[:2]]}
        self._stub(answers)
        summary, candidates = self._run(count=5)
        self.assertEqual(summary["evaluated"], 5)
        self.assertEqual(summary["skipped"], 0)
        self.assertTrue(all(c.get("llm") for c in candidates))

    def test_mixed_valid_and_invalid_entries(self):
        def answers(ids):
            return {"items": [
                {"id": ids[0], "score": 70, "is_ad": False, "title": "ok"},
                {"id": ids[1], "score": 70, "is_ad": "false", "title": "bad"},
            ]}
        self._stub(answers)
        summary, candidates = self._run(count=4)
        self.assertGreaterEqual(summary["invalid"], 1)
        self.assertEqual(summary["ads"], 0)
        self.assertTrue(any(c.get("llm") for c in candidates))

    def test_valid_duplicate_after_invalid_is_accepted(self):
        """Битая запись с тем же id не должна блокировать последующую валидную."""
        def answers(ids):
            return {"items": [
                {"id": ids[0], "score": 50, "is_ad": "false", "title": "битый"},
                {"id": ids[0], "score": 77, "is_ad": False, "title": "годный"},
            ]}
        self._stub(answers)
        summary, candidates = self._run(count=1)
        self.assertIsNotNone(candidates[0].get("llm"))
        self.assertEqual(candidates[0]["llm"]["score"], 77)
        self.assertFalse(candidates[0]["llm"]["is_ad"])
        self.assertEqual(summary["evaluated"], 1)
        self.assertEqual(summary["invalid"], 0,
                         "фрагмент получил валидный ответ — он не считается битым")

    def test_first_valid_duplicate_wins(self):
        """Два валидных дубля: побеждает первый, второй не перетирает его."""
        def answers(ids):
            return {"items": [
                {"id": ids[0], "score": 10, "is_ad": False, "title": "первый"},
                {"id": ids[0], "score": 90, "is_ad": True, "title": "второй"},
            ]}
        self._stub(answers)
        summary, candidates = self._run(count=1)
        self.assertEqual(candidates[0]["llm"]["score"], 10)
        self.assertFalse(candidates[0]["llm"]["is_ad"])
        self.assertEqual(summary["ads"], 0)

    def test_invalid_counter_counts_unique_fragments(self):
        """Счётчик считает уникальные фрагменты, а не попытки и не записи."""
        def answers(ids):
            return {"items": [{"id": i, "score": 50, "is_ad": "true", "title": "битый"}
                              for i in ids]}
        self._stub(answers)
        summary, candidates = self._run(count=3)
        self.assertEqual(summary["evaluated"], 0)
        self.assertEqual(summary["skipped"], 3)
        self.assertEqual(summary["invalid"], 3,
                         "три фрагмента, а не число попыток и не число записей")

    def test_invalid_counter_ignores_repeated_duplicates(self):
        """Три битые записи с одним id — это один битый фрагмент."""
        def answers(ids):
            return {"items": [{"id": ids[0], "score": 50, "is_ad": "false", "title": "x"}
                              for _ in range(3)]}
        self._stub(answers)
        summary, _ = self._run(count=1)
        self.assertEqual(summary["invalid"], 1)
        self.assertEqual(summary["skipped"], 1)

    def test_unknown_ids_are_ignored(self):
        """Записи с id, которых нет в батче, не влияют ни на вердикты, ни на счётчики."""
        def answers(ids):
            return {"items": [
                {"id": ids[0], "score": 61, "is_ad": False, "title": "ok"},
                {"id": 999, "score": 0, "is_ad": True, "title": "чужая реклама"},
                {"id": 998, "score": 50, "is_ad": "false", "title": "чужая битая"},
            ]}
        self._stub(answers)
        summary, candidates = self._run(count=3)
        self.assertEqual(summary["ads"], 0, "чужая is_ad=true не должна влиять на клипы")
        self.assertEqual(summary["invalid"], 0, "лишние id не считаются битыми фрагментами")
        self.assertFalse(any(c.get("llm", {}).get("title") == "чужая реклама" for c in candidates))

    def test_ad_marked_with_real_bool_is_dropped(self):
        def answers(ids):
            return {"items": [{"id": i, "score": 80, "is_ad": (i == 1), "title": "T%d" % i}
                              for i in ids]}
        self._stub(answers)
        summary, _ = self._run()
        self.assertEqual(summary["ads"], 1)


class OffsetValidationTests(unittest.TestCase):
    def _verdict(self, **extra):
        payload = {"score": 60, "is_ad": False, "title": "Момент"}
        payload.update(extra)
        return app._validate_verdict(payload)

    def test_missing_offsets_default_to_zero(self):
        verdict = self._verdict()
        self.assertEqual(verdict["start_offset"], 0.0)
        self.assertEqual(verdict["end_offset"], 0.0)

    def test_signed_offsets_and_numeric_strings(self):
        verdict = self._verdict(start_offset=-3, end_offset="2,5")
        self.assertEqual(verdict["start_offset"], -3.0)
        self.assertEqual(verdict["end_offset"], 2.5)

    def test_offsets_are_clamped(self):
        self.assertEqual(self._verdict(start_offset=42)["start_offset"], 15.0)
        self.assertEqual(self._verdict(end_offset=-42)["end_offset"], -15.0)

    def test_junk_offsets_become_zero(self):
        for bad in ("мусор", None, True, False, [], {}, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                verdict = self._verdict(start_offset=bad, end_offset=bad)
                self.assertEqual(verdict["start_offset"], 0.0)
                self.assertEqual(verdict["end_offset"], 0.0)

    def test_offsets_do_not_relax_broken_score(self):
        self.assertIsNone(app._validate_verdict({
            "score": "abc", "is_ad": False, "title": "x",
            "start_offset": 1.0, "end_offset": 2.0,
        }))


class ApplyOffsetsTests(unittest.TestCase):
    def _candidate(self, start, end, start_offset=0.0, end_offset=0.0):
        return {
            "start": start,
            "end": end,
            "duration": end - start,
            "llm": {"score": 70, "is_ad": False, "title": "T",
                    "start_offset": start_offset, "end_offset": end_offset},
        }

    def test_negative_start_and_positive_end_expand_the_clip(self):
        candidate = self._candidate(10.0, 20.0, start_offset=-2.0, end_offset=3.0)
        app.apply_llm_offsets([candidate], [], 100.0, 12.0, 90.0)
        self.assertAlmostEqual(candidate["start"], 8.0)
        self.assertAlmostEqual(candidate["end"], 23.0)
        self.assertAlmostEqual(candidate["duration"], 15.0)

    def test_offsets_snap_to_word_boundaries(self):
        words = [
            {"start": 7.0, "end": 8.0},
            {"start": 8.5, "end": 10.0},
            {"start": 10.0, "end": 12.0},
            {"start": 18.0, "end": 20.0},
            {"start": 20.5, "end": 22.0},
            {"start": 22.5, "end": 24.0},
        ]
        candidate = self._candidate(10.0, 20.0, start_offset=-2.0, end_offset=3.0)
        app.apply_llm_offsets([candidate], words, 100.0, 12.0, 90.0)
        self.assertAlmostEqual(candidate["start"], 8.0)
        self.assertAlmostEqual(candidate["end"], 22.5)

    def test_offsets_stay_inside_video(self):
        candidate = self._candidate(2.0, 12.0, start_offset=-10.0, end_offset=50.0)
        app.apply_llm_offsets([candidate], [], 30.0, 12.0, 90.0)
        self.assertGreaterEqual(candidate["start"], 0.0)
        self.assertLessEqual(candidate["end"], 30.0)

    def test_clip_does_not_shrink_below_min_len(self):
        candidate = self._candidate(10.0, 22.0, start_offset=5.0, end_offset=-5.0)
        app.apply_llm_offsets([candidate], [], 100.0, 12.0, 90.0)
        self.assertGreaterEqual(candidate["duration"], 12.0 - 1e-6)

    def test_clip_is_capped_at_max_len_plus_offset(self):
        candidate = self._candidate(10.0, 80.0, start_offset=-15.0, end_offset=15.0)
        app.apply_llm_offsets([candidate], [], 200.0, 12.0, 60.0)
        self.assertLessEqual(candidate["duration"], 60.0 + 15.0 + 1e-6)

    def test_zero_or_broken_offsets_leave_candidate_untouched(self):
        for offsets in ((0.0, 0.0), ("мусор", None), (float("nan"), float("inf"))):
            with self.subTest(offsets=offsets):
                candidate = self._candidate(10.0, 20.0, *offsets)
                app.apply_llm_offsets([candidate], [], 100.0, 12.0, 90.0)
                self.assertAlmostEqual(candidate["start"], 10.0)
                self.assertAlmostEqual(candidate["end"], 20.0)


if __name__ == "__main__":
    unittest.main()
