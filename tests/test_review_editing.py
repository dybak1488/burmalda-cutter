"""Tests for the review/editing additions: word-safe shifts, job retention, preview player.

No FFmpeg is started here: every probe/encoder call is replaced by a mock, so the suite
stays fast and independent of the bundled binary.
"""

import os
import tempfile
import unittest
from unittest import mock

import app
from moments import editing, subtitle_dictionary


class ShiftedClipTests(unittest.TestCase):
    def clip(self, start=10.0, end=20.0):
        return dict(id="c1", start=start, end=end, duration=end - start, score=90,
                    title="", text="")

    def test_shift_snaps_to_a_word_boundary(self):
        # target 9.0 lands inside the word 8.8–9.3; the nearest safe edge is its start
        words = [dict(word="раз", start=8.8, end=9.3),
                 dict(word="два", start=9.9, end=10.25),
                 dict(word="три", start=15.0, end=15.6)]
        shifted, note = editing.shifted_clip(self.clip(), words, "start", -1, 0.0, 60.0)
        self.assertEqual(shifted["start"], 8.8)
        self.assertAlmostEqual(shifted["duration"], 11.2)
        self.assertIn("границе слова", note)

    def test_shift_rejects_an_impossible_window(self):
        with self.assertRaisesRegex(ValueError, "Нет места"):
            editing.shifted_clip(self.clip(10.0, 20.0), [], "end", 1, 0.0, 5.0)

    def test_shift_without_words_falls_back_to_seconds(self):
        shifted, note = editing.shifted_clip(self.clip(), [], "end", 1, 0.0, 60.0)
        self.assertEqual(shifted["end"], 21.0)
        self.assertIn("Нет слов", note)


class SubtitleDictionaryTests(unittest.TestCase):
    def test_parse_rejects_ass_service_characters_and_bad_lines(self):
        with self.assertRaises(ValueError):
            subtitle_dictionary.parse_dictionary("слово -> {tag}")
        with self.assertRaises(ValueError):
            subtitle_dictionary.parse_dictionary("без стрелки")
        with self.assertRaises(ValueError):
            subtitle_dictionary.parse_dictionary("два слова -> одно")

    def test_replacement_is_whole_word_case_insensitive_and_single_pass(self):
        rules = subtitle_dictionary.parse_dictionary("коллаж -> калаш\nкалаш -> другое")
        words = [dict(word="Коллаж", start=0.0, end=1.0),
                 dict(word="коллажный", start=1.0, end=2.0),
                 dict(word="калаш", start=2.0, end=3.0)]
        fixed = subtitle_dictionary.corrected_words(words, rules)
        self.assertEqual([item["word"] for item in fixed], ["калаш", "коллажный", "другое"])
        self.assertEqual(words[0]["word"], "Коллаж", "исходный список не должен меняться")


class JobStoreTests(unittest.TestCase):
    def store(self, **kwargs):
        store = editing.JobStore(**kwargs)
        self.addCleanup(store.close)
        return store

    def job(self, directory, owns=True):
        return dict(temp_dir=directory, owns_temp=owns, clips=[])

    def test_mutate_refuses_while_a_render_holds_the_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            store = self.store()
            store.put("s", self.job(directory))
            with store.lease("s"):
                with self.assertRaisesRegex(ValueError, "рендерится"):
                    store.mutate("s", lambda job: None)
            self.assertIsNotNone(store.mutate("s", lambda job: job))

    def test_byte_budget_evicts_the_oldest_idle_job(self):
        first = tempfile.mkdtemp(prefix="opus_run_")
        second = tempfile.mkdtemp(prefix="opus_run_")
        self.addCleanup(lambda: editing.shutil.rmtree(first, ignore_errors=True))
        self.addCleanup(lambda: editing.shutil.rmtree(second, ignore_errors=True))
        for directory, size in ((first, 64), (second, 64)):
            with open(os.path.join(directory, "source.mp4"), "wb") as handle:
                handle.write(b"x" * size)
        store = self.store(max_bytes=1)
        store.put("old", self.job(first))
        store.put("new", self.job(second))
        self.assertNotIn("old", store.jobs)
        self.assertIn("new", store.jobs)
        self.assertFalse(os.path.exists(first), "evicted job must release its temp dir")

    def test_hard_linked_file_counts_once_per_link(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "a.bin")
            with open(source, "wb") as handle:
                handle.write(b"x" * 100)
            link = os.path.join(directory, "b.bin")
            os.link(source, link)
            self.assertEqual(editing.job_bytes(self.job(directory)), 100)


class StopEventTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)

    def test_stop_outside_a_run_does_not_poison_later_previews(self):
        app.stop_processing()
        self.assertFalse(app.STOP_EVENT.is_set(),
                         "кнопка Stop не должна оставлять глобальный флаг взведённым")

    def test_stop_sets_only_the_active_run_flag(self):
        run = app.ProcessingRun()
        token = app._RUN_CONTEXT.set(run)
        try:
            with mock.patch.object(app, "_ACTIVE_RUN", run):
                app.stop_processing()
        finally:
            app._RUN_CONTEXT.reset(token)
        self.assertTrue(run.cancelled.is_set())
        self.assertFalse(app.STOP_EVENT.legacy.is_set())

    def test_cancelled_probe_becomes_a_status_not_an_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            video = os.path.join(directory, "v.mp4")
            with open(video, "wb") as handle:
                handle.write(b"x" * 8)
            with mock.patch.object(app, "probe_video_duration",
                                   side_effect=RuntimeError("🛑 Бурмалда остановлена")):
                cache, error = app.load_preview_still(None, video, 0)
        self.assertIsNone(cache)
        self.assertIn("остановлена", error)


class DurationCacheTests(unittest.TestCase):
    def setUp(self):
        app._MEDIA_DURATION_CACHE.clear()
        self.addCleanup(app._MEDIA_DURATION_CACHE.clear)

    def test_duration_is_probed_once_per_file_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            video = os.path.join(directory, "v.mp4")
            with open(video, "wb") as handle:
                handle.write(b"x" * 8)
            with mock.patch.object(app, "run_subprocess_cancellable",
                                   return_value="Duration: 00:01:30.50, start: 0.0") as probe:
                self.assertEqual(app.probe_video_duration(video), 90.5)
                self.assertEqual(app.probe_video_duration(video), 90.5)
            self.assertEqual(probe.call_count, 1)

    def test_touched_file_is_probed_again(self):
        with tempfile.TemporaryDirectory() as directory:
            video = os.path.join(directory, "v.mp4")
            with open(video, "wb") as handle:
                handle.write(b"x" * 8)
            with mock.patch.object(app, "run_subprocess_cancellable",
                                   return_value="Duration: 00:00:10.00") as probe:
                app.probe_video_duration(video)
                os.utime(video, (1, 1))
                app.probe_video_duration(video)
            self.assertEqual(probe.call_count, 2)


class HardLinkCopyTests(unittest.TestCase):
    def test_upload_is_hard_linked_instead_of_copied(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "запись.mp4")
            work = os.path.join(directory, "run")
            os.mkdir(work)
            with open(source, "wb") as handle:
                handle.write(b"x" * 1024)
            dest = app.isolate_and_copy_video(source, work)
            self.assertTrue(os.path.isfile(dest))
            self.assertEqual(os.path.getsize(dest), 1024)
            self.assertGreaterEqual(os.stat(dest).st_nlink, 2,
                                    "same volume must share data, not duplicate it")
            self.assertTrue(os.path.isfile(source), "original upload stays intact")


class OrphanTempDirTests(unittest.TestCase):
    def test_only_old_run_and_history_dirs_are_removed(self):
        with tempfile.TemporaryDirectory() as base:
            old_run = os.path.join(base, "opus_run_stale")
            old_history = os.path.join(base, "history_stale")
            fresh_run = os.path.join(base, "opus_run_fresh")
            unrelated = os.path.join(base, "important")
            for path in (old_run, old_history, fresh_run, unrelated):
                os.mkdir(path)
            old = 1_000_000
            for path in (old_run, old_history):
                os.utime(path, (old, old))
            removed = app.cleanup_orphan_run_dirs(base, max_age_hours=24)
            self.assertEqual(removed, 2)
            self.assertFalse(os.path.exists(old_run))
            self.assertFalse(os.path.exists(old_history))
            self.assertTrue(os.path.isdir(fresh_run))
            self.assertTrue(os.path.isdir(unrelated))


class WordSafeStartTests(unittest.TestCase):
    def test_padding_never_starts_inside_a_word(self):
        words = [dict(word="a", start=10.0, end=10.9)]
        self.assertEqual(app._word_safe_start(words, 10.4, 0.0, 10.9), 10.0)

    def test_pause_target_stays_on_a_pause_edge(self):
        words = [dict(word="a", start=9.0, end=9.4),
                 dict(word="b", start=10.0, end=10.5)]
        result = app._word_safe_start(words, 9.7, 0.0, 10.0)
        self.assertIn(result, (9.4, 10.0))
        self.assertFalse(9.4 < result < 10.0, "нельзя начинать клип внутри слова")

    def test_without_words_the_target_is_kept(self):
        self.assertEqual(app._word_safe_start([], 4.5, 0.0, 10.0), 4.5)


class KaraokeEscapeTests(unittest.TestCase):
    def test_override_braces_and_backslashes_are_escaped(self):
        self.assertEqual(app._ass_escape_text("{tag}\\N"), "\\{tag\\}\\\\N")

    def test_karaoke_text_contains_no_raw_override_block(self):
        preset = app.SUBTITLE_PRESETS[app.DEFAULT_SUBTITLE_STYLE]
        rendered = app._render_karaoke_text(
            [[dict(word="{evil}", start=0.0, end=1.0)]], 0, preset)
        self.assertNotIn("{evil}", rendered)
        self.assertIn("\\{EVIL\\}", rendered)


class ReviewPlayerTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.video = os.path.join(self.temp, "source.mp4")
        with open(self.video, "wb") as handle:
            handle.write(b"x" * 16)
        self.allowed = app.demo.allowed_paths
        self.before = list(self.allowed)
        app._PREVIEW_ALLOWED.clear()
        self.addCleanup(self._restore_allowed)

    def _restore_allowed(self):
        self.allowed[:] = self.before
        app._PREVIEW_ALLOWED.clear()

    def job(self):
        return dict(source=self.video, working_video=self.video,
                    clips=[dict(id="c1", start=10.0, end=20.0),
                           dict(id="c2", start=30.0, end=40.0)])

    def test_player_points_at_the_candidate_window_and_allows_the_file(self):
        markup = app._review_player_html(self.job(), "c2")
        self.assertIn("<video", markup)
        self.assertIn("#t=30.00,40.00", markup)
        self.assertIn(os.path.abspath(self.video), self.allowed,
                      "the exact source file must become servable")

    def test_unknown_candidate_falls_back_to_the_first_clip(self):
        self.assertIn("#t=10.00,20.00", app._review_player_html(self.job(), "missing"))

    def test_missing_source_renders_nothing(self):
        job = self.job()
        job["source"] = os.path.join(self.temp, "deleted.mp4")
        self.assertEqual(app._review_player_html(job, "c1"), "")

    def test_review_preview_reads_the_session_job(self):
        store = editing.JobStore()
        self.addCleanup(store.close)
        store.put("session", self.job())
        request = mock.Mock(session_hash="session")
        with mock.patch.object(app, "_REVIEW_JOBS", store):
            markup = app.review_preview("c2", request)
        self.assertIn("#t=30.00,40.00", markup)

    def test_preview_without_a_job_is_empty(self):
        store = editing.JobStore()
        self.addCleanup(store.close)
        with mock.patch.object(app, "_REVIEW_JOBS", store):
            self.assertEqual(app.review_preview("c1", mock.Mock(session_hash="none")), "")


if __name__ == "__main__":
    unittest.main()
