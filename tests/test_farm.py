"""Unit tests for moments.farm and the farm wiring in app.py.

Network calls are replaced by fake checkers / fake yt-dlp modules, and the
app-level tests mock the runtime so no threads or downloads are started.
"""

import inspect
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import app
from moments import chat_peaks, farm
from moments.scoring import CandidateScorer


class FakeYDL:
    """Context manager mimicking the subset of yt_dlp.YoutubeDL used by the farm."""

    instances = []
    result = {}

    def __init__(self, options):
        self.options = dict(options)
        self.calls = []
        FakeYDL.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def extract_info(self, url, download=False):
        self.calls.append((url, download))
        return self.result


def fake_youtube_dl(result):
    return SimpleNamespace(YoutubeDL=type(
        "FakeYDLModule", (FakeYDL,), {"result": result}))


class PlatformAndUrlTests(unittest.TestCase):
    def test_platform_detection(self):
        self.assertEqual(farm.channel_platform("https://www.twitch.tv/streamer"), "twitch")
        self.assertEqual(farm.channel_platform("https://twitch.tv/streamer"), "twitch")
        self.assertEqual(farm.channel_platform("https://www.youtube.com/@streamer"), "youtube")
        self.assertEqual(farm.channel_platform("https://youtu.be/abc"), "youtube")
        self.assertEqual(farm.channel_platform("https://kick.com/streamer"), "kick")
        self.assertEqual(farm.channel_platform("https://example.com/streamer"), "other")
        self.assertEqual(farm.channel_platform(""), "other")

    def test_normalize_rejects_bad_urls(self):
        for url in ("", "   ", "not a url", "ftp://example.com/x",
                    "https://", "https://example.com/stream er"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    farm.normalize_channel_url(url)

    def test_normalize_keeps_valid_url_text_trimmed(self):
        self.assertEqual(farm.normalize_channel_url("  https://kick.com/abc  "),
                         "https://kick.com/abc")

    def test_live_url_appends_live_for_youtube_channels(self):
        self.assertEqual(farm.live_url("https://www.youtube.com/@user"),
                         "https://www.youtube.com/@user/live")
        self.assertEqual(farm.live_url("https://www.youtube.com/channel/UC123/"),
                         "https://www.youtube.com/channel/UC123/live")

    def test_live_url_leaves_direct_and_other_platform_urls_untouched(self):
        for url in ("https://www.youtube.com/watch?v=abc",
                    "https://www.youtube.com/shorts/abc",
                    "https://www.twitch.tv/somechannel",
                    "https://kick.com/somechannel"):
            with self.subTest(url=url):
                self.assertEqual(farm.live_url(url), url)


class ChannelListTests(unittest.TestCase):
    def test_parse_channels_splits_dedupes_and_skips_comments(self):
        text = ("# favorites\n"
                "https://www.twitch.tv/a\n"
                "https://www.twitch.tv/a, https://kick.com/b\n"
                "https://www.youtube.com/@c\n")
        self.assertEqual(farm.parse_channels(text), [
            "https://www.twitch.tv/a",
            "https://kick.com/b",
            "https://www.youtube.com/@c",
        ])

    def test_parse_channels_reports_line_number(self):
        with self.assertRaisesRegex(ValueError, "Строка 2"):
            farm.parse_channels("https://www.twitch.tv/a\nbad-url")

    def test_parse_channels_accepts_lists(self):
        self.assertEqual(farm.parse_channels([" https://kick.com/a "]),
                         ["https://kick.com/a"])


class LiveInfoTests(unittest.TestCase):
    def test_live_info_parsing(self):
        parsed = farm.parse_live_info({
            "is_live": True, "id": "s1", "title": "  Big   Stream ",
            "uploader": "Streamer", "webpage_url": "https://twitch.tv/a",
            "duration": "120.5",
        })
        self.assertTrue(parsed["is_live"])
        self.assertEqual(parsed["stream_id"], "s1")
        self.assertEqual(parsed["title"], "Big Stream")
        self.assertEqual(parsed["uploader"], "Streamer")
        self.assertEqual(parsed["duration"], 120.5)

    def test_live_status_and_offline_values(self):
        live = farm.parse_live_info({"live_status": "is_live"})
        self.assertTrue(live["is_live"])
        self.assertTrue(farm.parse_live_info({"live_status": "live_stream"})["is_live"])
        self.assertFalse(farm.parse_live_info({"live_status": "was_live"})["is_live"])
        self.assertFalse(farm.parse_live_info({"is_live": False})["is_live"])
        self.assertFalse(farm.parse_live_info(None)["is_live"])

    def test_check_channel_live_uses_live_url_and_fake_module(self):
        FakeYDL.instances = []
        module = fake_youtube_dl({"is_live": True, "id": "s9", "title": "Live"})
        parsed = farm.check_channel_live("https://www.youtube.com/@user",
                                         yt_dlp_module=module)
        self.assertTrue(parsed["is_live"])
        self.assertEqual(parsed["stream_id"], "s9")
        self.assertEqual(parsed["webpage_url"], "https://www.youtube.com/@user/live")
        ydl = FakeYDL.instances[0]
        self.assertEqual(ydl.calls, [("https://www.youtube.com/@user/live", False)])
        self.assertTrue(ydl.options["skip_download"])
        self.assertTrue(ydl.options["no_color"])

    def test_check_channel_live_scans_entries_for_live_item(self):
        FakeYDL.instances = []
        module = fake_youtube_dl({"entries": [
            {"id": "old", "is_live": False},
            {"id": "now", "is_live": True, "webpage_url": "https://twitch.tv/a"},
        ]})
        parsed = farm.check_channel_live("https://www.twitch.tv/a", yt_dlp_module=module)
        self.assertTrue(parsed["is_live"])
        self.assertEqual(parsed["stream_id"], "now")

    def test_check_channel_live_reports_missing_yt_dlp(self):
        with mock.patch.object(farm, "yt_dlp", None):
            with self.assertRaisesRegex(RuntimeError, "yt-dlp"):
                farm.check_channel_live("https://www.twitch.tv/a")


class FarmStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = os.path.join(self.temp, "farm_state.json")

    def test_processed_streams_and_roundtrip(self):
        state = farm.FarmState(self.path)
        self.assertFalse(state.is_processed("https://twitch.tv/a", "s1"))
        self.assertTrue(state.mark_processed("https://twitch.tv/a", "s1"))
        self.assertFalse(state.mark_processed("https://twitch.tv/a", "s1"))
        self.assertTrue(state.is_processed("https://twitch.tv/a", "s1"))
        state.update_channel("https://twitch.tv/a", status="live", title="T")
        state.save()

        loaded = farm.FarmState(self.path)
        self.assertTrue(loaded.is_processed("https://twitch.tv/a", "s1"))
        self.assertEqual(loaded.channel("https://twitch.tv/a")["status"], "live")
        self.assertEqual(loaded.processed_count(), 1)
        self.assertTrue(loaded.unmark_processed("https://twitch.tv/a", "s1"))
        self.assertFalse(loaded.is_processed("https://twitch.tv/a", "s1"))

    def test_corrupted_state_file_is_ignored(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        state = farm.FarmState(self.path)
        self.assertEqual(state.processed_count(), 0)
        self.assertEqual(state.snapshot()["channels"], {})


class FakeChatSocket:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sent = []
        self.closed = False
        self.timeout = None

    def settimeout(self, value):
        self.timeout = value

    def sendall(self, data):
        self.sent.append(data.decode("utf-8", "replace"))

    def recv(self, _size):
        if not self.chunks:
            raise OSError("closed")
        item = self.chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            return item.encode("utf-8")
        return item

    def shutdown(self, _how):
        pass

    def close(self):
        self.closed = True


class ChatPeakTests(unittest.TestCase):
    def test_twitch_channel_name_and_platform_detection(self):
        self.assertEqual(chat_peaks.twitch_channel_name(
            "https://www.twitch.tv/SomeStreamer"), "somestreamer")
        self.assertEqual(chat_peaks.twitch_channel_name("#Channel"), "channel")
        self.assertEqual(chat_peaks.twitch_channel_name("twitch:Channel"), "channel")
        self.assertTrue(chat_peaks.is_twitch_channel("https://twitch.tv/a"))
        self.assertFalse(chat_peaks.is_twitch_channel("https://kick.com/a"))
        self.assertFalse(chat_peaks.is_twitch_channel("https://www.youtube.com/@a"))

    def test_privmsg_lines_are_counted_per_second(self):
        now = [100.0]
        collector = chat_peaks.TwitchChatCollector("https://twitch.tv/chan",
                                                   clock=lambda: now[0])
        collector._started_at = 100.0
        for moment in (100.2, 100.7, 101.1, 103.0):
            now[0] = moment
            collector.record_message()
        self.assertEqual(collector.msgs_per_sec, [2.0, 1.0, 0.0, 1.0])

    def test_is_privmsg_line_ignores_ping_and_other_irc_lines(self):
        self.assertTrue(chat_peaks.is_privmsg_line(
            ":user!user@user.tmi.twitch.tv PRIVMSG #chan :hello"))
        self.assertFalse(chat_peaks.is_privmsg_line("PING :tmi.twitch.tv"))
        self.assertFalse(chat_peaks.is_privmsg_line(
            ":tmi.twitch.tv ROOMSTATE #chan"))

    def test_irc_reader_joins_anonymous_answers_ping_and_counts_messages(self):
        sock = FakeChatSocket([
            b":tmi.twitch.tv 001 justinfan12345 :Welcome\r\n"
            b"PING :tmi.twitch.tv\r\n"
            b":user!user@user.tmi.twitch.tv PRIVMSG #chan :hello\r\n"
            b":other!other@other.tmi.twitch.tv PRIVMSG #chan :hi\r\n",
        ])
        addresses = []

        def factory(address, timeout=None):
            addresses.append(address)
            return sock

        collector = chat_peaks.TwitchChatCollector(
            "https://www.twitch.tv/chan", socket_factory=factory,
            clock=lambda: 50.0)
        self.assertTrue(collector.start())
        collector.join(timeout=2.0)
        self.assertFalse(collector._thread.is_alive())

        self.assertEqual(addresses, [(chat_peaks.TWITCH_IRC_HOST,
                                      chat_peaks.TWITCH_IRC_PORT)])
        sent = [line.strip() for line in sock.sent]
        self.assertIn("NICK justinfan12345", sent)
        self.assertIn("JOIN #chan", sent)
        self.assertIn("PONG :tmi.twitch.tv", sent)
        self.assertEqual(collector.msgs_per_sec, [2.0])
        self.assertTrue(sock.closed)

    def test_kick_and_youtube_return_empty_without_opening_socket(self):
        calls = []

        def factory(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("socket must not be opened")

        self.assertIsNone(chat_peaks.start_chat_collector(
            "https://kick.com/streamer", socket_factory=factory))
        collector = chat_peaks.TwitchChatCollector(
            "https://www.youtube.com/@streamer", socket_factory=factory)
        self.assertFalse(collector.start())
        self.assertEqual(collector.msgs_per_sec, [])
        self.assertEqual(chat_peaks.collect_twitch_chat(
            "https://www.youtube.com/@streamer", duration=1,
            socket_factory=factory), [])
        self.assertEqual(calls, [])

    def test_candidate_scorer_chat_spike_adds_bonus(self):
        words = [{"word": "wow", "start": 16.0, "end": 16.2},
                 {"word": "insane", "start": 17.0, "end": 17.2},
                 {"word": "play", "start": 18.0, "end": 18.4}]
        rms = [0.1] * 60
        motion = [0.1] * 60
        flat_chat = [0.0] * 60
        spike_chat = [0.0] * 60
        spike_chat[18] = 20.0
        spike_chat[19] = 15.0

        base = CandidateScorer(words, rms, motion, chat_msgs_per_sec=flat_chat)
        spiked = CandidateScorer(words, rms, motion, chat_msgs_per_sec=spike_chat)
        base_features = base.features(15.0, 25.0)
        spike_features = spiked.features(15.0, 25.0)

        self.assertEqual(base_features["chat_bonus"], 0.0)
        self.assertGreater(spike_features["chat_peak"], 0.0)
        self.assertGreater(spike_features["chat_bonus"], 0.0)
        self.assertGreaterEqual(spike_features["score"], base_features["score"])
        self.assertLessEqual(spike_features["chat_bonus"],
                             CandidateScorer.CHAT_BONUS_MAX)


class FakeChecker:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def __call__(self, channel):
        self.calls.append(channel)
        result = self.results.get(channel, {"is_live": False})
        if isinstance(result, Exception):
            raise result
        return result


class FarmMonitorTests(unittest.TestCase):
    def test_poll_emits_once_per_stream_and_updates_state(self):
        channel = "https://www.twitch.tv/a"
        checker = FakeChecker({channel: {"is_live": True, "id": "s1", "title": "Live"}})
        seen = []
        monitor = farm.FarmMonitor(
            [channel], interval=10, checker=checker, poll_immediately=False,
            on_live=lambda url, info: seen.append((url, info)) or True)

        first = monitor.poll_once()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["channel"], channel)
        self.assertEqual(first[0]["platform"], "twitch")
        self.assertEqual(seen[0][0], channel)
        self.assertEqual(monitor.state.channel(channel)["status"], "live")

        # the same stream id is not emitted twice
        self.assertEqual(monitor.poll_once(), [])
        self.assertEqual(len(seen), 1)

        # a new stream id on the same channel triggers a new event
        checker.results[channel] = {"is_live": True, "id": "s2"}
        second = monitor.poll_once()
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["stream_id"], "s2")
        self.assertEqual(len(seen), 2)

        # going offline is recorded without emitting events
        checker.results[channel] = {"is_live": False}
        self.assertEqual(monitor.poll_once(), [])
        self.assertEqual(monitor.state.channel(channel)["status"], "offline")

    def test_checker_error_is_logged_and_does_not_stop_monitoring(self):
        channel = "https://www.twitch.tv/a"
        checker = FakeChecker({channel: RuntimeError("network down")})
        logs = []
        monitor = farm.FarmMonitor([channel], checker=checker,
                                   poll_immediately=False,
                                   on_log=logs.append)
        self.assertEqual(monitor.poll_once(), [])
        self.assertEqual(monitor.state.channel(channel)["status"], "error")
        self.assertTrue(any("network down" in line for line in logs))

    def test_rejected_live_event_is_retried_next_poll(self):
        channel = "https://www.twitch.tv/a"
        checker = FakeChecker({channel: {"is_live": True, "id": "s1"}})
        attempts = []
        monitor = farm.FarmMonitor(
            [channel], checker=checker, poll_immediately=False,
            on_live=lambda url, info: (attempts.append(url), False)[1])
        self.assertEqual(len(monitor.poll_once()), 1)
        self.assertEqual(len(monitor.poll_once()), 1)
        self.assertEqual(len(attempts), 2)
        self.assertFalse(monitor.state.is_processed(channel, "s1"))

    def test_stream_chunks_mode_keeps_stream_active_until_offline(self):
        channel = "https://www.twitch.tv/a"
        checker = FakeChecker({channel: {"is_live": True, "id": "s1", "title": "Live"}})
        seen = []
        monitor = farm.FarmMonitor(
            [channel], interval=10, checker=checker, poll_immediately=False,
            stream_chunks=True,
            on_live=lambda url, info: seen.append((url, info)) or True)
        self.assertTrue(monitor.poll_once())
        self.assertEqual(len(seen), 1)
        self.assertEqual(monitor.active_stream(channel), "s1")
        # Still live: no duplicate job and the whole stream is not marked finished.
        self.assertEqual(monitor.poll_once(), [])
        self.assertEqual(len(seen), 1)
        self.assertFalse(monitor.state.is_processed(channel, "s1"))

        checker.results[channel] = {"is_live": False, "id": "s1"}
        self.assertEqual(monitor.poll_once(), [])
        self.assertIsNone(monitor.active_stream(channel))
        self.assertTrue(monitor.state.is_processed(channel, "s1"))

        # A new broadcast on the same channel starts a new chunked session.
        checker.results[channel] = {"is_live": True, "id": "s2"}
        self.assertEqual(len(monitor.poll_once()), 1)
        self.assertEqual(len(seen), 2)
        self.assertEqual(monitor.active_stream(channel), "s2")

    def test_start_and_stop_background_thread(self):
        channel = "https://www.twitch.tv/a"
        checker = FakeChecker({channel: {"is_live": False}})
        monitor = farm.FarmMonitor([channel], checker=checker, interval=10)
        self.assertTrue(monitor.start())
        self.assertTrue(monitor.is_running())
        deadline = time.time() + 2.0
        while not checker.calls and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(checker.calls)
        self.assertTrue(monitor.stop(timeout=3.0))
        self.assertFalse(monitor.is_running())


class FakeRuntime:
    last_instance = None

    def __init__(self, channels, options, interval=farm.DEFAULT_POLL_INTERVAL,
                 state_path=app.FARM_STATE_PATH):
        self.channels = list(channels)
        self.options = dict(options)
        self.interval = interval
        self.started = False
        self.stopped = False
        FakeRuntime.last_instance = self

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def is_running(self):
        return self.started and not self.stopped

    def log_text(self):
        return "log"

    def status_text(self):
        return "status"


class AppFarmIntegrationTests(unittest.TestCase):
    def test_farm_process_kwargs_match_process_video_signature(self):
        params = set(inspect.signature(app.process_video).parameters) - {"progress"}
        kwargs = app.farm_process_kwargs("C:/videos/live.mp4", {})
        self.assertEqual(set(kwargs), params)
        self.assertIsNone(kwargs["video_file"])
        self.assertEqual(kwargs["local_path_input"], "C:/videos/live.mp4")

    def test_farm_process_kwargs_applies_options_and_canonicalizes(self):
        kwargs = app.farm_process_kwargs("C:/v.mp4", {
            "target_length": 55, "layout_mode": "неизвестный режим",
            "clip_format": None, "whisper_language": None,
        })
        self.assertEqual(kwargs["target_length"], 55)
        self.assertEqual(kwargs["layout_mode"], "Обычный кроп")
        self.assertEqual(kwargs["clip_format"], "9:16")
        self.assertEqual(kwargs["whisper_language"],
                         app.DEFAULT_WHISPER_LANGUAGE)

    def test_start_farm_requires_channels(self):
        status, log = app.start_farm("")
        self.assertIn("канал", status.lower())
        self.assertEqual(log, "")

    def test_start_farm_reports_invalid_channel_line(self):
        status, _log = app.start_farm("https://www.twitch.tv/a\nbad")
        self.assertIn("Строка 2", status)

    def test_start_farm_starts_runtime_with_parsed_channels_and_options(self):
        previous = app._FARM
        app._FARM = None
        try:
            with mock.patch.object(app, "_FarmRuntime", FakeRuntime):
                status, log = app.start_farm(
                    "https://www.youtube.com/@user\nhttps://kick.com/b",
                    interval_seconds=5, capture_seconds=0, quality="720p",
                    target_length=33, custom_rules="keep it punchy",
                    viral_hooks=True)
            runtime = FakeRuntime.last_instance
            self.assertIsNotNone(runtime)
            self.assertTrue(runtime.started)
            self.assertEqual(runtime.channels, [
                "https://www.youtube.com/@user", "https://kick.com/b"])
            self.assertEqual(runtime.interval, farm.MIN_POLL_INTERVAL)
            self.assertIsNone(runtime.options["capture_seconds"])
            self.assertEqual(runtime.options["quality"], "720p")
            self.assertEqual(runtime.options["target_length"], 33)
            self.assertEqual(runtime.options["custom_rules"], "keep it punchy")
            self.assertTrue(runtime.options["viral_hooks"])
            self.assertFalse(runtime.options["review"])
            self.assertTrue(runtime.options["stream_chunks"])
            self.assertTrue(runtime.options["farm_stream_chunks"])
            self.assertFalse(runtime.options["llm_vision"])
            self.assertEqual((status, log), ("status", "log"))
        finally:
            app._FARM = previous

    def test_farm_controls_without_runtime_are_safe(self):
        previous = app._FARM
        app._FARM = None
        try:
            status, log = app.stop_farm()
            self.assertIn("не запущена", status)
            self.assertEqual(log, "")
            status, log = app.refresh_farm_status()
            self.assertIn("остановлена", status)
            self.assertEqual(log, "")
        finally:
            app._FARM = previous

    def test_landing_page_file_and_route_are_available(self):
        landing_path = os.path.join(app.CURRENT_DIR, "site", "index.html")
        self.assertTrue(os.path.isfile(landing_path))
        self.assertTrue(app.LANDING_ROUTE_READY)
        paths = []
        for route in app.demo.app.routes:
            path = getattr(route, "path", None)
            if path:
                paths.append(path)
            for sub in getattr(route, "routes", []) or []:
                sub_path = getattr(sub, "path", None)
                if sub_path:
                    paths.append(sub_path)
        self.assertIn("/landing", paths)


class FarmCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.downloads = os.path.join(self.temp, "downloads")
        os.makedirs(self.downloads)
        self.source = os.path.join(self.downloads, "live.mp4")
        with open(self.source, "wb") as handle:
            handle.write(b"stream")
        self.channel = "https://www.twitch.tv/a"
        self.dl_patch = mock.patch.object(app, "DOWNLOADS_DIR", self.downloads)
        self.dl_patch.start()
        self.addCleanup(self.dl_patch.stop)
        self.state_path = os.path.join(self.temp, "farm_state.json")

    def make_runtime(self, options=None):
        return app._FarmRuntime(
            [self.channel], options or {"tg_enabled": False},
            interval=60, state_path=self.state_path)

    def run_job(self, runtime):
        with mock.patch.object(app, "check_free_disk_space", return_value=None), \
                mock.patch.object(app.downloader, "download_media",
                                  return_value=self.source):
            runtime._process_job(self.channel, {"stream_id": "s1"})

    def test_downloaded_source_is_deleted_after_pipeline(self):
        runtime = self.make_runtime()
        with mock.patch.object(app, "run_farm_pipeline",
                               return_value=(["clip1.mp4"], "Готово")) as pipeline:
            self.run_job(runtime)

        pipeline.assert_called_once()
        self.assertFalse(os.path.exists(self.source))
        self.assertIn(
            "🗑 Исходник удалён для экономии места: live.mp4",
            runtime.log_text())

    def test_downloaded_source_is_deleted_when_no_clips_found(self):
        runtime = self.make_runtime()
        with mock.patch.object(app, "run_farm_pipeline",
                               return_value=([], "Клипов нет")):
            self.run_job(runtime)

        self.assertFalse(os.path.exists(self.source))
        self.assertIn(
            "🗑 Исходник удалён для экономии места: live.mp4",
            runtime.log_text())

    def test_downloaded_source_is_deleted_when_pipeline_raises(self):
        runtime = self.make_runtime()
        with mock.patch.object(app, "run_farm_pipeline",
                               side_effect=RuntimeError("render boom")):
            with self.assertRaises(RuntimeError):
                self.run_job(runtime)

        self.assertFalse(os.path.exists(self.source))
        self.assertIn(
            "🗑 Исходник удалён для экономии места: live.mp4",
            runtime.log_text())

    def test_source_outside_downloads_directory_is_kept(self):
        runtime = self.make_runtime()
        outside = os.path.join(self.temp, "keep.mp4")
        with open(outside, "wb") as handle:
            handle.write(b"keep")
        with mock.patch.object(app, "run_farm_pipeline",
                               return_value=([], "ok")):
            self.run_job(runtime)

        # The configured source is inside downloads and gets removed...
        self.assertFalse(os.path.exists(self.source))
        # ...but an unrelated source outside DOWNLOADS_DIR is never touched.
        runtime._remove_downloaded_source(outside)
        self.assertTrue(os.path.exists(outside))
        self.assertNotIn("Не удалось удалить", runtime.log_text())

    def test_start_farm_forwards_llm_vision_and_stream_chunk_options(self):
        previous = app._FARM
        app._FARM = None
        try:
            with mock.patch.object(app, "_FarmRuntime", FakeRuntime):
                app.start_farm("https://www.twitch.tv/a", llm_vision=True,
                               farm_stream_chunks=False)
            runtime = FakeRuntime.last_instance
            self.assertTrue(runtime.options["llm_vision"])
            self.assertFalse(runtime.options["stream_chunks"])
            self.assertFalse(runtime.options["farm_stream_chunks"])
        finally:
            app._FARM = previous

    def test_stream_chunk_loop_downloads_processes_and_deletes_while_live(self):
        runtime = self.make_runtime({
            "tg_enabled": False, "stream_chunks": True,
            "capture_seconds": 600, "quality": "720p",
        })
        downloads = []
        pipeline_calls = []
        processed_flags = []
        collectors = []

        def fake_download(url, dest, **kwargs):
            self.assertEqual(url, farm.live_url(self.channel))
            self.assertEqual(dest, self.downloads)
            downloads.append(kwargs)
            path = os.path.join(dest, "chunk_%d.mp4" % len(downloads))
            with open(path, "wb") as handle:
                handle.write(b"chunk data")
            return path

        def fake_pipeline(path, options, log):
            self.assertTrue(os.path.isfile(path))
            processed_flags.append(
                runtime.state.is_processed(self.channel, "s1"))
            pipeline_calls.append((path, dict(options)))
            return (["clip_%d.mp4" % len(pipeline_calls)], "Готово")

        class FakeCollector:
            def __init__(self):
                self.stops = 0

            def stop(self):
                self.stops += 1
                return [0.0, 0.0, 4.0, 0.0]

        def fake_start_collector(channel, stop_event=None):
            collector = FakeCollector()
            collectors.append((channel, collector))
            return collector

        live_results = iter([
            {"is_live": True, "id": "s1", "title": "Live"},
            {"is_live": False, "id": "s1", "title": "Live"},
        ])

        def fake_check(channel):
            return next(live_results, {"is_live": False, "id": "s1"})

        with mock.patch.object(app, "check_free_disk_space", return_value=None), \
                mock.patch.object(app.downloader, "download_media",
                                  side_effect=fake_download), \
                mock.patch.object(app, "run_farm_pipeline",
                                  side_effect=fake_pipeline), \
                mock.patch.object(app.chat_peaks, "start_chat_collector",
                                  side_effect=fake_start_collector), \
                mock.patch.object(farm, "check_channel_live",
                                  side_effect=fake_check):
            runtime._process_job(self.channel, {"stream_id": "s1"})

        # Two chunks: checker says live before chunk 2, offline before chunk 3.
        self.assertEqual(len(pipeline_calls), 2)
        self.assertEqual(len(downloads), 2)
        for kwargs in downloads:
            self.assertEqual(kwargs["capture_seconds"], 600.0)
            self.assertEqual(kwargs["quality"], "720p")
            self.assertFalse(kwargs["reuse_cached"])
        self.assertNotEqual(pipeline_calls[0][0], pipeline_calls[1][0])
        for _path, options in pipeline_calls:
            self.assertEqual(options["msgs_per_sec"], [0.0, 0.0, 4.0, 0.0])
            self.assertEqual(options["chat_msgs_per_sec"], [0.0, 0.0, 4.0, 0.0])
        self.assertEqual(processed_flags, [False, False])
        self.assertEqual(len(collectors), 2)
        self.assertTrue(all(channel == self.channel for channel, _c in collectors))
        self.assertTrue(all(c.stops == 1 for _channel, c in collectors))
        # Every chunk source is removed right after its pipeline run.
        self.assertEqual(
            [path for path, _options in pipeline_calls if os.path.exists(path)], [])
        self.assertTrue(runtime.state.is_processed(self.channel, "s1"))
        log = runtime.log_text()
        self.assertIn("Потоковая нарезка эфира", log)
        self.assertIn("📴 Эфир завершён", log)
        self.assertGreaterEqual(
            log.count("🗑 Исходник удалён для экономии места"), 2)

    def test_start_farm_forwards_telegram_options(self):
        previous = app._FARM
        app._FARM = None
        try:
            with mock.patch.object(app, "_FarmRuntime", FakeRuntime):
                status, log = app.start_farm(
                    "https://www.twitch.tv/a", tg_enabled=True,
                    tg_bot_token="123:TOKEN", tg_chat_id="456")
            runtime = FakeRuntime.last_instance
            self.assertTrue(runtime.options["tg_enabled"])
            self.assertEqual(runtime.options["tg_bot_token"], "123:TOKEN")
            self.assertEqual(runtime.options["tg_chat_id"], "456")
            self.assertEqual((status, log), ("status", "log"))
        finally:
            app._FARM = previous


class FarmUiWiringTests(unittest.TestCase):
    def test_farm_controls_are_wired_in_gradio_demo(self):
        names = set()
        fns = app.demo.fns
        entries = fns.values() if hasattr(fns, "values") else fns
        for entry in entries:
            fn = getattr(entry, "fn", None)
            if fn is not None:
                names.add(getattr(fn, "__name__", ""))
        self.assertIn("start_farm", names)
        self.assertIn("stop_farm", names)
        self.assertIn("refresh_farm_status", names)

    def test_stream_chunks_checkbox_is_present_and_default_on(self):
        checkboxes = [
            block for block in app.demo.blocks.values()
            if type(block).__name__ == "Checkbox"
            and block.label == "Потоковая нарезка эфира кусками"
        ]
        self.assertEqual(len(checkboxes), 1)
        self.assertTrue(checkboxes[0].value)


if __name__ == "__main__":
    unittest.main()
