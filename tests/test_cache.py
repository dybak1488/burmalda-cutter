"""Тесты кеширования: отпечаток файла, ключ вердиктов LLM, версия схемы анализа.

Запуск из корня проекта:
    python -m unittest discover -s tests -v
"""

import json
import os
import shutil
import tempfile
import unittest
import uuid

import numpy as np

import app


class FingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workdir = tempfile.mkdtemp(prefix="fp_test_")
        cls.block = os.urandom(1024 * 1024)
        cls.source = os.path.join(cls.workdir, "sample.mp4")
        with open(cls.source, "wb") as handle:
            for _ in range(12):          # 12 МБ: больше FINGERPRINT_FULL_HASH_LIMIT
                handle.write(cls.block)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.workdir, ignore_errors=True)

    def _copy(self, name):
        path = os.path.join(self.workdir, name)
        shutil.copyfile(self.source, path)
        return path

    def test_stable_between_calls(self):
        self.assertEqual(app.source_fingerprint(self.source),
                         app.source_fingerprint(self.source))

    def test_identical_copy_matches(self):
        copy = self._copy("copy.mp4")
        try:
            self.assertEqual(app.source_fingerprint(self.source), app.source_fingerprint(copy))
        finally:
            os.remove(copy)

    def test_middle_byte_change_is_detected(self):
        copy = self._copy("middle.mp4")
        try:
            before = app.source_fingerprint(copy)
            size = os.path.getsize(copy)
            middle = size // 2
            with open(copy, "r+b") as handle:
                handle.seek(middle)
                original = handle.read(1)
                handle.seek(middle)
                handle.write(bytes([original[0] ^ 0xFF]))
            self.assertNotEqual(before, app.source_fingerprint(copy),
                                "правка в середине файла обязана менять отпечаток")
        finally:
            os.remove(copy)

    def test_size_change_is_detected(self):
        copy = self._copy("shorter.mp4")
        try:
            before = app.source_fingerprint(copy)
            with open(copy, "r+b") as handle:
                handle.truncate(os.path.getsize(copy) - 1024)
            self.assertNotEqual(before, app.source_fingerprint(copy))
        finally:
            os.remove(copy)

    def test_small_file_is_hashed_fully(self):
        path = os.path.join(self.workdir, "small.mp4")
        with open(path, "wb") as handle:
            handle.write(b"A" * 4096)
        before = app.source_fingerprint(path)
        with open(path, "r+b") as handle:
            handle.seek(2048)
            handle.write(b"B")
        after = app.source_fingerprint(path)
        os.remove(path)
        self.assertNotEqual(before, after)

    def test_missing_file(self):
        self.assertEqual(app.source_fingerprint(os.path.join(self.workdir, "nope.mp4")), "")


class LlmCacheKeyTests(unittest.TestCase):
    def test_same_inputs_same_key(self):
        first = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        second = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        self.assertEqual(first, second)

    def test_model_provider_and_text_change_the_key(self):
        base = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        self.assertNotEqual(base, app._llm_cache_path("model-b", "текст", "https://a.example/v1"))
        self.assertNotEqual(base, app._llm_cache_path("model-a", "текст", "https://b.example/v1"))
        self.assertNotEqual(base, app._llm_cache_path("model-a", "другой текст", "https://a.example/v1"))

    def test_prompt_change_changes_the_key(self):
        path_before = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        original_prompt = app.LLM_SYSTEM_PROMPT
        try:
            app.LLM_SYSTEM_PROMPT = original_prompt + "\nновая инструкция"
            path_after = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        finally:
            app.LLM_SYSTEM_PROMPT = original_prompt
        self.assertNotEqual(path_before, path_after,
                            "смена промпта должна инвалидировать кеш вердиктов")

    def test_custom_rules_change_the_key(self):
        base = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        stricter = app._llm_cache_path("model-a", "текст", "https://a.example/v1",
                                       "не брать политику")
        self.assertNotEqual(base, stricter,
                            "смена правил пользователя должна инвалидировать кеш")

    def test_roundtrip(self):
        text = "уникальный текст %s" % uuid.uuid4().hex
        model, provider = "test-model", "https://example.invalid/v1"
        path = app._llm_cache_path(model, text, provider)
        try:
            verdict = {"score": 42, "is_ad": False, "title": "Привет",
                       "start_offset": -2.5, "end_offset": 1.5}
            app.save_llm_verdict(model, text, verdict, provider=provider)
            self.assertEqual(app.load_llm_verdict(model, text, provider), verdict)
        finally:
            if os.path.isfile(path):
                os.remove(path)

    def test_verdict_with_legacy_trim_keys_still_loads(self):
        """Старый кеш с полями trim_* читается: лишние ключи отбрасываются."""
        text = "старый вердикт %s" % uuid.uuid4().hex
        model, provider = "test-model", "https://example.invalid/v1"
        path = app._llm_cache_path(model, text, provider)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"version": app.LLM_CACHE_VERSION, "score": 55, "is_ad": False,
                           "title": "Старый", "trim_start_offset": 3.0,
                           "trim_end_offset": 1.0}, handle)
            loaded = app.load_llm_verdict(model, text, provider)
            self.assertEqual(loaded, {"score": 55, "is_ad": False, "title": "Старый",
                                      "start_offset": 0.0, "end_offset": 0.0})
        finally:
            if os.path.isfile(path):
                os.remove(path)

    def test_corrupted_entry_is_a_miss(self):
        text = "битый кеш %s" % uuid.uuid4().hex
        model, provider = "test-model", "https://example.invalid/v1"
        path = app._llm_cache_path(model, text, provider)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"version": 1, "score": ')
            self.assertIsNone(app.load_llm_verdict(model, text, provider))
        finally:
            os.remove(path)

    def test_string_is_ad_in_cache_is_rejected(self):
        text = "строковый булев %s" % uuid.uuid4().hex
        model, provider = "test-model", "https://example.invalid/v1"
        path = app._llm_cache_path(model, text, provider)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"version": app.LLM_CACHE_VERSION, "score": 50,
                           "is_ad": "true", "title": "x"}, handle)
            self.assertIsNone(app.load_llm_verdict(model, text, provider),
                              "старая запись со строкой вместо boolean не должна использоваться")
        finally:
            os.remove(path)

    def test_old_schema_version_is_rejected(self):
        text = "старая схема %s" % uuid.uuid4().hex
        model, provider = "test-model", "https://example.invalid/v1"
        path = app._llm_cache_path(model, text, provider)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"version": app.LLM_CACHE_VERSION - 1, "score": 50,
                           "is_ad": False, "title": "x"}, handle)
            self.assertIsNone(app.load_llm_verdict(model, text, provider))
        finally:
            os.remove(path)


class AnalysisCacheTests(unittest.TestCase):
    def setUp(self):
        self.fingerprint = "testfp%s" % uuid.uuid4().hex
        self.path = app.analysis_cache_path(self.fingerprint, 0.0, None)

    def tearDown(self):
        for path in (self.path, self.path + ".tmp"):
            if path and os.path.isfile(path):
                os.remove(path)

    def test_path_is_tagged_with_schema_and_signature(self):
        self.assertTrue(os.path.basename(self.path).startswith(app.analysis_tag() + "_"))
        signature = app.analysis_signature()
        self.assertIn("cache=%d" % app.CACHE_VERSION, signature)
        self.assertIn("whisper=", signature)

    def test_roundtrip(self):
        words = [{"word": "привет", "start": 0.0, "end": 0.5}]
        segments = [{"start": 0.0, "end": 0.5, "text": "привет"}]
        app.save_analysis_cache(self.fingerprint, 0.0, None, words, segments,
                                np.array([0.1, 0.2], dtype=np.float32),
                                np.array([50.0, 60.0], dtype=np.float32), 12.0)
        loaded = app.load_analysis_cache(self.fingerprint, 0.0, None)
        self.assertIsNotNone(loaded)
        loaded_words, loaded_segments, rms, motion, duration = loaded
        self.assertEqual(loaded_words, words)
        self.assertEqual(loaded_segments, segments)
        self.assertEqual(float(duration), 12.0)
        self.assertEqual(len(rms), 2)
        self.assertEqual(len(motion), 2)

    def test_old_schema_version_is_rejected(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"version": app.CACHE_VERSION - 1, "duration": 1.0,
                       "words": [], "segments": [], "rms": [], "motion": []}, handle)
        self.assertIsNone(app.load_analysis_cache(self.fingerprint, 0.0, None))

    def test_broken_payload_is_rejected(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"version": app.CACHE_VERSION, "duration": 1.0,
                       "words": "не список", "segments": [], "rms": [], "motion": []}, handle)
        self.assertIsNone(app.load_analysis_cache(self.fingerprint, 0.0, None))


def sampled_offsets(size):
    """Точные смещения проб — зеркало алгоритма из source_fingerprint()."""
    last_offset = max(0, size - app.FINGERPRINT_SAMPLE_BYTES)
    steps = max(1, app.FINGERPRINT_SAMPLE_COUNT - 1)
    return [min(last_offset, int(last_offset * index / steps))
            for index in range(app.FINGERPRINT_SAMPLE_COUNT)]


class LargeFileFingerprintTests(unittest.TestCase):
    """Отпечаток на файле, который больше бюджета выборки (64 МБ).

    Гарантия: правка внутри семплированного куска ловится всегда.
    Известное ограничение (см. docstring source_fingerprint): правка строго между
    двумя пробами может остаться незамеченной — на 1,87 ГБ файле выборка покрывает
    ~0,85 % байт плюс 1 МБ головы/хвоста. Тест test_change_between_samples_can_be_missed
    фиксирует это поведение и сам пропускается, если покрытие когда-нибудь станет полным.
    """

    SIZE_MB = 64

    @classmethod
    def setUpClass(cls):
        cls.workdir = tempfile.mkdtemp(prefix="fp_big_")
        cls.source = os.path.join(cls.workdir, "big.mp4")
        block = os.urandom(1024 * 1024)
        with open(cls.source, "wb") as handle:
            for _ in range(cls.SIZE_MB):
                handle.write(block)
        cls.size = os.path.getsize(cls.source)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.workdir, ignore_errors=True)

    def _mutated_copy(self, name, position):
        copy = os.path.join(self.workdir, name)
        shutil.copyfile(self.source, copy)
        before = app.source_fingerprint(copy)
        with open(copy, "r+b") as handle:
            handle.seek(position)
            original = handle.read(1)
            handle.seek(position)
            handle.write(bytes([original[0] ^ 0xFF]))
        after = app.source_fingerprint(copy)
        os.remove(copy)
        return before, after

    def test_file_is_larger_than_the_sample_budget(self):
        """Иначе тест ниже проверял бы полное покрытие, а не семплирование."""
        budget = app.FINGERPRINT_SAMPLE_COUNT * app.FINGERPRINT_SAMPLE_BYTES
        self.assertGreater(self.size, budget,
                           "файл должен быть больше бюджета выборки (64 × 256 КБ)")

    def test_change_inside_sampled_chunk_is_detected(self):
        offsets = sampled_offsets(self.size)
        middle = offsets[len(offsets) // 2]
        self.assertGreater(middle, app.FINGERPRINT_HEAD_TAIL_BYTES,
                           "правка должна быть именно в середине, а не в голове")
        self.assertLess(middle, self.size - app.FINGERPRINT_HEAD_TAIL_BYTES)
        before, after = self._mutated_copy("sample_hit.mp4",
                                           middle + app.FINGERPRINT_SAMPLE_BYTES // 2)
        self.assertNotEqual(before, after, "правка внутри пробы обязана менять отпечаток")

    def test_change_between_samples_can_be_missed(self):
        """Известное ограничение: правка между двумя пробами не видна.

        Это документация поведения, а не желаемое свойство: если покрытие станет
        полным, тест сам себя пропустит.
        """
        offsets = sampled_offsets(self.size)
        stride = offsets[1] - offsets[0]
        if stride <= app.FINGERPRINT_SAMPLE_BYTES:
            self.skipTest("выборка покрывает файл целиком — ограничения больше нет")
        index = 20
        gap_start = offsets[index] + app.FINGERPRINT_SAMPLE_BYTES
        gap_point = gap_start + (offsets[index + 1] - gap_start) // 2
        self.assertLess(gap_point, offsets[index + 1], "точка должна быть в разрыве")
        before, after = self._mutated_copy("sample_gap.mp4", gap_point)
        self.assertEqual(before, after,
                         "в разрыве между пробами отпечаток не меняется — известное ограничение")


class SamplingCoverageTests(unittest.TestCase):
    """Численно документирует, что большие файлы читаются выборочно."""

    @staticmethod
    def covered_bytes(size):
        head_tail = min(app.FINGERPRINT_HEAD_TAIL_BYTES, size)
        covered = head_tail * 2
        last_offset = max(0, size - app.FINGERPRINT_SAMPLE_BYTES)
        steps = max(1, app.FINGERPRINT_SAMPLE_COUNT - 1)
        for index in range(app.FINGERPRINT_SAMPLE_COUNT):
            start = min(last_offset, int(last_offset * index / steps))
            covered += min(size, start + app.FINGERPRINT_SAMPLE_BYTES) - start
        return covered

    def test_large_file_is_sampled_not_hashed_fully(self):
        size = 1_871_000_000
        covered = self.covered_bytes(size)
        self.assertLess(covered, size, "выборка не покрывает файл целиком — есть разрывы")
        self.assertGreater(covered, 10 * 1024 * 1024, "но читается явно больше пары мегабайт")
        self.assertLess(covered / size, 0.02, "доля чтения остаётся в пределах процента")


if __name__ == "__main__":
    unittest.main()
