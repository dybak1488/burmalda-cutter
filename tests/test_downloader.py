"""Unit tests for moments.downloader: URL validation, formats, cache and failures.

yt-dlp itself is replaced by a fake class, so no network or binary is touched.
"""

import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from moments import downloader


class FakeYoutubeDL:
    """Context-manager stand-in that records options and mimics download side effects."""

    instances = []
    info = {"id": "abc123", "ext": "mp4"}
    error = None
    write_on_download = True

    def __init__(self, options):
        self.options = options
        self.calls = []
        self.download_calls = 0
        FakeYoutubeDL.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def extract_info(self, url, download=False):
        self.calls.append((url, download))
        if FakeYoutubeDL.error is not None:
            raise FakeYoutubeDL.error
        if not download:
            return dict(FakeYoutubeDL.info)
        self.download_calls += 1
        if FakeYoutubeDL.write_on_download:
            path = (self.options["outtmpl"]
                    .replace("%(id)s", FakeYoutubeDL.info["id"])
                    .replace("%(ext)s", "mp4"))
            with open(path, "wb") as handle:
                handle.write(b"video-bytes")
        self.options["progress_hooks"][0](
            {"status": "downloading", "downloaded_bytes": 11, "total_bytes": 11})
        return dict(FakeYoutubeDL.info)


class DownloaderTestCase(unittest.TestCase):
    def setUp(self):
        FakeYoutubeDL.instances = []
        FakeYoutubeDL.info = {"id": "abc123", "ext": "mp4"}
        FakeYoutubeDL.error = None
        FakeYoutubeDL.write_on_download = True
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.patch = mock.patch.object(
            downloader, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
        self.patch.start()
        self.addCleanup(self.patch.stop)


class UrlValidationTests(DownloaderTestCase):
    def test_http_and_https_pages_are_accepted(self):
        self.assertEqual(downloader.validate_url(" https://youtu.be/xyz "),
                         "https://youtu.be/xyz")
        self.assertEqual(downloader.validate_url("http://example.com/vod"),
                         "http://example.com/vod")

    def test_other_schemes_and_blank_input_are_rejected(self):
        for url in ("", "   ", "file:///C:/secret.txt", "ftp://example.com/v",
                    "javascript:alert(1)", "https://"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    downloader.validate_url(url)

    def test_whitespace_and_control_characters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "пробелов"):
            downloader.validate_url("https://www.youtube.com/watch?v=1\n--evil")
        with self.assertRaisesRegex(ValueError, "пробелов"):
            downloader.validate_url("https://www.youtube.com/ watch?v=1")


class FormatSelectorTests(DownloaderTestCase):
    def test_1080p_and_720p_cap_the_height_and_prefer_mp4_m4a(self):
        full = downloader.format_selector("1080p")
        self.assertIn("height<=1080", full)
        self.assertIn("[ext=mp4]+ba[ext=m4a]", full)
        small = downloader.format_selector("720p")
        self.assertIn("height<=720", small)
        self.assertNotIn("1080", small)

    def test_unknown_quality_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1080p"):
            downloader.format_selector("4k")


class DownloadTests(DownloaderTestCase):
    def test_options_carry_ffmpeg_location_and_mp4_merge(self):
        path = downloader.download_media(
            "https://www.youtube.com/watch?v=abc123", self.temp,
            quality="720p", ffmpeg_bin=r"C:\bin\ffmpeg.exe")
        self.assertTrue(os.path.isfile(path))
        options = FakeYoutubeDL.instances[0].options
        self.assertEqual(options["ffmpeg_location"], r"C:\bin\ffmpeg.exe")
        self.assertEqual(options["merge_output_format"], "mp4")
        self.assertEqual(options["outtmpl"], os.path.join(self.temp, "%(id)s.%(ext)s"))
        self.assertIn("height<=720", options["format"])
        self.assertTrue(options["no_color"])

    def test_existing_file_is_returned_without_a_second_download(self):
        cached = os.path.join(self.temp, "abc123.mp4")
        with open(cached, "wb") as handle:
            handle.write(b"already-here")
        path = downloader.download_media("https://youtu.be/abc123", self.temp)
        self.assertEqual(path, os.path.abspath(cached))
        self.assertEqual(FakeYoutubeDL.instances[0].download_calls, 0)

    def test_empty_cache_file_is_downloaded_again(self):
        empty = os.path.join(self.temp, "abc123.mp4")
        open(empty, "wb").close()
        path = downloader.download_media("https://youtu.be/abc123", self.temp)
        self.assertEqual(os.path.getsize(path), len(b"video-bytes"))
        self.assertEqual(FakeYoutubeDL.instances[0].download_calls, 1)

    def test_progress_callback_receives_download_status(self):
        seen = []
        downloader.download_media("https://youtu.be/abc123", self.temp,
                                  progress_cb=seen.append)
        self.assertTrue(any(item.get("status") == "downloading" for item in seen))
        self.assertIn("total_bytes", seen[-1])

    def test_private_video_error_becomes_a_readable_message(self):
        FakeYoutubeDL.error = RuntimeError("ERROR: Private video. Sign in to confirm")
        with self.assertRaisesRegex(RuntimeError, "приватное"):
            downloader.download_media("https://youtu.be/private", self.temp)

    def test_missing_yt_dlp_is_reported(self):
        with mock.patch.object(downloader, "yt_dlp", None):
            with self.assertRaisesRegex(RuntimeError, "yt-dlp не установлен"):
                downloader.download_media("https://youtu.be/abc123", self.temp)

    def test_capture_seconds_limits_live_capture_without_download_ranges(self):
        downloader.download_media("https://www.twitch.tv/somechannel", self.temp,
                                  capture_seconds=120)
        options = FakeYoutubeDL.instances[0].options
        # download_ranges crashes FFmpeg on Twitch live HLS (code 3199971767)
        self.assertNotIn("download_ranges", options)
        self.assertTrue(options["hls_use_mpegts"])
        self.assertFalse(options["live_from_start"])
        self.assertTrue(options["no_color"])
        self.assertEqual(options["external_downloader_args"],
                         {"ffmpeg_i": ["-t", "120.0"]})

    def test_non_positive_capture_seconds_is_ignored(self):
        downloader.download_media("https://www.twitch.tv/somechannel", self.temp,
                                  capture_seconds=0)
        options = FakeYoutubeDL.instances[0].options
        self.assertNotIn("download_ranges", options)
        self.assertNotIn("external_downloader_args", options)
        self.assertNotIn("hls_use_mpegts", options)
        self.assertTrue(options["no_color"])

    def test_ansi_codes_are_stripped_from_error_messages(self):
        FakeYoutubeDL.error = RuntimeError("\x1b[0;31mERROR:\x1b[0m Private video")
        with self.assertRaises(RuntimeError) as ctx:
            downloader.download_media("https://youtu.be/private", self.temp)
        self.assertNotIn("\x1b[", str(ctx.exception))
        self.assertIn("приватное", str(ctx.exception))

    def test_reuse_cached_false_ignores_existing_file(self):
        cached = os.path.join(self.temp, "abc123.mp4")
        with open(cached, "wb") as handle:
            handle.write(b"old")
        path = downloader.download_media("https://youtu.be/abc123", self.temp,
                                         reuse_cached=False)
        self.assertEqual(path, os.path.abspath(cached))
        self.assertEqual(FakeYoutubeDL.instances[0].download_calls, 1)
        self.assertEqual(os.path.getsize(path), len(b"video-bytes"))


class CancellationTests(DownloaderTestCase):
    def test_preset_stop_event_aborts_before_network(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(downloader.DownloadCancelled):
            downloader.download_media("https://youtu.be/abc123", self.temp,
                                      stop_event=stop)
        self.assertEqual(FakeYoutubeDL.instances, [])

    def test_progress_hook_raises_when_the_event_fires(self):
        stop = threading.Event()
        hook = downloader._make_hook(None, stop)
        hook({"status": "downloading"})
        stop.set()
        with self.assertRaises(downloader.DownloadCancelled):
            hook({"status": "downloading"})
        # no event -> plain progress reporting without exceptions
        downloader._make_hook(lambda status: None, None)({"status": "finished"})

    def test_broken_progress_callback_does_not_abort_the_download(self):
        def boom(_status):
            raise RuntimeError("UI callback failed")

        path = downloader.download_media("https://youtu.be/abc123", self.temp,
                                         progress_cb=boom)
        self.assertTrue(os.path.isfile(path))


if __name__ == "__main__":
    unittest.main()
