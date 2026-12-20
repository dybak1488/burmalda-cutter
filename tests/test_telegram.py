"""Tests for the stdlib-only Telegram Bot API sender."""

import json
import os
import tempfile
import unittest
from unittest import mock

from moments import telegram_sender


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")
        self.closed = False

    def read(self):
        return self._body

    def close(self):
        self.closed = True


class TelegramSenderTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.video = os.path.join(self.temp, "clip.mp4")
        with open(self.video, "wb") as handle:
            handle.write(b"fake-mp4-payload")
        self.env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self.env_patch.start()
        os.environ.pop("TELEGRAM_BOT_TOKEN", None)
        os.environ.pop("TELEGRAM_CHAT_ID", None)
        self.addCleanup(self.env_patch.stop)

    def test_send_video_builds_multipart_request(self):
        response = FakeResponse({"ok": True, "result": {"message_id": 1}})
        with mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
            ok, message = telegram_sender.send_clip_to_telegram(
                self.video, "Описание клипа", "123:TOKEN", "456")

        self.assertTrue(ok)
        self.assertIn("отправлен", message)
        urlopen.assert_called_once()
        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "https://api.telegram.org/bot123:TOKEN/sendVideo")
        self.assertEqual(request.get_method(), "POST")
        headers = {key.lower(): value for key, value in request.header_items()}
        content_type = headers["content-type"]
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        boundary = content_type.split("boundary=", 1)[1].encode("utf-8")
        body = request.data
        self.assertIn(b"--" + boundary, body)
        self.assertIn(b"--" + boundary + b"--", body)
        self.assertIn(b'name="chat_id"', body)
        self.assertIn(b"456", body)
        self.assertIn(b'name="caption"', body)
        self.assertIn("Описание клипа".encode("utf-8"), body)
        self.assertIn(b'name="video"; filename="clip.mp4"', body)
        self.assertIn(b"fake-mp4-payload", body)
        self.assertTrue(response.closed)

    def test_caption_is_truncated_to_1024_characters(self):
        long_caption = "A" * 1500
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse({"ok": True})) as urlopen:
            ok, _message = telegram_sender.send_clip_to_telegram(
                self.video, long_caption, "123:TOKEN", "456")

        self.assertTrue(ok)
        body = urlopen.call_args.args[0].data
        self.assertIn(b"A" * 1024, body)
        self.assertNotIn(b"A" * 1025, body)

    def test_file_over_telegram_limit_is_refused_without_upload(self):
        oversized = int(50 * 1024 * 1024)
        with mock.patch.object(telegram_sender.os.path, "getsize",
                               return_value=oversized), \
                mock.patch("urllib.request.urlopen") as urlopen:
            ok, message = telegram_sender.send_clip_to_telegram(
                self.video, "caption", "123:TOKEN", "456")

        self.assertFalse(ok)
        self.assertIn("49.5", message)
        self.assertIn("МБ", message)
        urlopen.assert_not_called()

    def test_missing_credentials_are_reported(self):
        with mock.patch.object(telegram_sender, "ENV_FILE",
                               os.path.join(self.temp, "missing.env")), \
                mock.patch("urllib.request.urlopen") as urlopen:
            ok, message = telegram_sender.send_clip_to_telegram(
                self.video, "caption", "", "")
        self.assertFalse(ok)
        self.assertIn("не настроен", message)
        urlopen.assert_not_called()

    def test_environment_credentials_are_used_as_fallback(self):
        os.environ["TELEGRAM_BOT_TOKEN"] = "999:ENVTOKEN"
        os.environ["TELEGRAM_CHAT_ID"] = "777"
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse({"ok": True})) as urlopen:
            ok, _message = telegram_sender.send_clip_to_telegram(
                self.video, "caption", "", "")

        self.assertTrue(ok)
        request = urlopen.call_args.args[0]
        self.assertIn("bot999:ENVTOKEN/sendVideo", request.full_url)
        self.assertIn(b'name="chat_id"', request.data)
        self.assertIn(b"777", request.data)

    def test_dotenv_credentials_are_used_as_fallback(self):
        env_file = os.path.join(self.temp, ".env")
        with open(env_file, "w", encoding="utf-8") as handle:
            handle.write('TELEGRAM_BOT_TOKEN="555:DOTENV"\n')
            handle.write("TELEGRAM_CHAT_ID=888\n")
        with mock.patch.object(telegram_sender, "ENV_FILE", env_file), \
                mock.patch("urllib.request.urlopen",
                           return_value=FakeResponse({"ok": True})) as urlopen:
            ok, _message = telegram_sender.send_clip_to_telegram(
                self.video, "caption", "", "")

        self.assertTrue(ok)
        request = urlopen.call_args.args[0]
        self.assertIn("bot555:DOTENV/sendVideo", request.full_url)
        self.assertIn(b"888", request.data)

    def test_send_text_message_posts_urlencoded_request(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResponse({"ok": True})) as urlopen:
            ok, message = telegram_sender.send_text_message(
                "Тест", "123:TOKEN", "456")

        self.assertTrue(ok)
        self.assertIn("отправлено", message)
        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "https://api.telegram.org/bot123:TOKEN/sendMessage")
        self.assertEqual(
            request.get_header("Content-type"),
            "application/x-www-form-urlencoded; charset=utf-8")
        text = request.data.decode("utf-8")
        self.assertIn("chat_id=456", text)
        self.assertIn("text=", text)


if __name__ == "__main__":
    unittest.main()
