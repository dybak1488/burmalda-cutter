"""Tests for multimodal Vision scoring: frame extraction, payload and cache."""

import base64
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import app
from moments import vision_frames


class FrameExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.video = os.path.join(self.temp, "candidate.mp4")
        with open(self.video, "wb") as handle:
            handle.write(b"fake video bytes")

    def test_extracts_three_frames_at_20_50_80_percent_as_base64_jpeg(self):
        payloads = [b"\xff\xd8first", b"\xff\xd8middle", b"\xff\xd8last"]
        completed = [SimpleNamespace(returncode=0, stdout=data) for data in payloads]
        with mock.patch.object(vision_frames.subprocess, "run",
                               side_effect=completed) as run:
            frames = vision_frames.extract_candidate_frames_b64(
                self.video, 10.0, 20.0, max_width=512, quality=70)

        self.assertEqual(len(frames), 3)
        self.assertEqual([base64.b64decode(frame) for frame in frames], payloads)
        self.assertEqual(run.call_count, 3)
        commands = [call.args[0] for call in run.call_args_list]
        timestamps = [command[command.index("-ss") + 1] for command in commands]
        self.assertEqual(timestamps, ["12.000", "15.000", "18.000"])
        for command in commands:
            self.assertIn("-frames:v", command)
            self.assertEqual(command[command.index("-frames:v") + 1], "1")
            self.assertEqual(command[command.index("-vf") + 1], "scale=512:-2")
            self.assertEqual(command[command.index("-q:v") + 1],
                             str(vision_frames._jpeg_quality_value(70)))
            self.assertIn("mjpeg", command)
            self.assertIn("pipe:1", command)
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["timeout"],
                             vision_frames.FFMPEG_TIMEOUT_SECONDS)
            self.assertFalse(call.kwargs["check"])

    def test_custom_width_is_passed_to_ffmpeg(self):
        completed = [SimpleNamespace(returncode=0, stdout=b"jpeg")] * 3
        with mock.patch.object(vision_frames.subprocess, "run",
                               side_effect=completed) as run:
            frames = vision_frames.extract_candidate_frames_b64(
                self.video, 0.0, 5.0, max_width=320, quality=90)
        self.assertEqual(len(frames), 3)
        for call in run.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index("-vf") + 1], "scale=320:-2")

    def test_missing_file_or_bad_range_returns_empty_without_running_ffmpeg(self):
        with mock.patch.object(vision_frames.subprocess, "run") as run:
            self.assertEqual(vision_frames.extract_candidate_frames_b64(
                os.path.join(self.temp, "missing.mp4"), 0, 10), [])
            self.assertEqual(vision_frames.extract_candidate_frames_b64(
                self.video, 10, 10), [])
            self.assertEqual(vision_frames.extract_candidate_frames_b64(
                self.video, 20, 10), [])
            self.assertEqual(vision_frames.extract_candidate_frames_b64("", 0, 10), [])
            run.assert_not_called()

    def test_ffmpeg_failure_returns_empty(self):
        with mock.patch.object(vision_frames.subprocess, "run",
                               return_value=SimpleNamespace(returncode=1, stdout=b"x")):
            self.assertEqual(vision_frames.extract_candidate_frames_b64(
                self.video, 0, 10), [])
        with mock.patch.object(vision_frames.subprocess, "run",
                               side_effect=OSError("ffmpeg not found")):
            self.assertEqual(vision_frames.extract_candidate_frames_b64(
                self.video, 0, 10), [])

    def test_empty_frame_aborts_and_returns_empty_list(self):
        completed = [SimpleNamespace(returncode=0, stdout=b"\xff\xd8ok"),
                     SimpleNamespace(returncode=0, stdout=b"")]
        with mock.patch.object(vision_frames.subprocess, "run",
                               side_effect=completed) as run:
            self.assertEqual(vision_frames.extract_candidate_frames_b64(
                self.video, 0, 10), [])
        self.assertEqual(run.call_count, 2)


class MultimodalPayloadTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"

    @staticmethod
    def fake_response(content='{"items": []}'):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": content}}],
        }).encode("utf-8")
        return response

    def test_vision_frames_are_sent_as_openai_multimodal_content(self):
        response = self.fake_response()
        with mock.patch.object(app.urllib.request, "urlopen",
                               return_value=response) as urlopen:
            result = app.call_llm_json(
                self.base_url, "key", "model", "user prompt",
                llm_vision=True, vision_frames=["AAA", "BBB", "CCC"])

        self.assertEqual(result, {"items": []})
        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        system_prompt = body["messages"][0]["content"]
        self.assertIn(app.VISION_PROMPT, system_prompt)
        content = body["messages"][1]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0], {"type": "text", "text": "user prompt"})
        self.assertEqual(content[1:], [
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64,AAA"}},
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64,BBB"}},
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64,CCC"}},
        ])

    def test_without_vision_or_frames_payload_and_prompt_stay_plain(self):
        response = self.fake_response()
        with mock.patch.object(app.urllib.request, "urlopen",
                               return_value=response) as urlopen:
            app.call_llm_json(self.base_url, "key", "model", "user prompt")

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        self.assertNotIn(app.VISION_PROMPT, body["messages"][0]["content"])
        self.assertEqual(body["messages"][1]["content"], "user prompt")

    def test_image_urls_accept_bytes_and_data_urls(self):
        urls = app._vision_image_urls([b"\xff\xd8", "data:image/png;base64,QQ=="])
        self.assertEqual(urls, [
            "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8").decode("ascii"),
            "data:image/png;base64,QQ==",
        ])


class VisionCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.cache_dir = os.path.join(self.temp, "cache")
        self.cache_patch = mock.patch.object(app, "LLM_CACHE_SUBDIR", self.cache_dir)
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)
        app.STOP_EVENT.clear()
        self.addCleanup(app.STOP_EVENT.clear)

    def test_prompt_signature_and_cache_path_keep_legacy_when_vision_off(self):
        self.assertEqual(app.prompt_signature(), app.prompt_signature("", False, False))
        self.assertEqual(app.prompt_signature(llm_vision=False), app.prompt_signature())
        vision_sig = app.prompt_signature(llm_vision=True)
        self.assertNotEqual(vision_sig, app.prompt_signature())

        plain = app._llm_cache_path("model", "text", provider="url")
        explicit_off = app._llm_cache_path("model", "text", provider="url",
                                           llm_vision=False)
        vision_on = app._llm_cache_path("model", "text", provider="url",
                                        llm_vision=True)
        self.assertEqual(plain, explicit_off)
        self.assertNotEqual(plain, vision_on)

    def test_apply_llm_scores_extracts_frames_and_uses_separate_cache(self):
        video = os.path.join(self.temp, "video.mp4")
        with open(video, "wb") as handle:
            handle.write(b"video")
        candidate = {
            "start": 10.0, "end": 20.0, "duration": 10.0,
            "text": "Wow, what a clutch play!", "context_before": "",
            "context_after": "",
        }
        settings = {
            "base_url": "https://api.groq.com/openai/v1/chat/completions",
            "api_key": "key", "model": "vision-model",
            "llm_vision": True, "video_path": video,
        }
        verdict = {"items": [{"id": 1, "score": 93, "is_ad": False,
                              "title": "Clutch"}]}
        with mock.patch.object(app, "extract_candidate_frames_b64",
                               return_value=["F1", "F2", "F3"]) as extract, \
                mock.patch.object(app, "call_llm_json", return_value=verdict) as call:
            summary = app.apply_llm_scores(settings, [candidate])

        self.assertTrue(summary["ok"])
        self.assertEqual(summary["evaluated"], 1)
        self.assertEqual(candidate["llm"]["score"], 93)
        extract.assert_called_once_with(
            video, 10.0, 20.0,
            max_width=app.VISION_FRAME_MAX_WIDTH,
            quality=app.VISION_FRAME_QUALITY)
        self.assertTrue(call.call_args.kwargs.get("llm_vision"))
        self.assertEqual(call.call_args.kwargs.get("vision_frames"),
                         ["F1", "F2", "F3"])

        cache_text = app._llm_cache_text(candidate)
        provider = settings["base_url"]
        self.assertIsNotNone(app.load_llm_verdict(
            "vision-model", cache_text, provider=provider, llm_vision=True))
        self.assertIsNone(app.load_llm_verdict(
            "vision-model", cache_text, provider=provider))
        self.assertEqual(len(os.listdir(self.cache_dir)), 1)

    def test_apply_llm_scores_without_vision_does_not_extract_frames(self):
        candidate = {
            "start": 0.0, "end": 10.0, "duration": 10.0,
            "text": "A normal moment.", "context_before": "", "context_after": "",
        }
        settings = {
            "base_url": "https://api.groq.com/openai/v1/chat/completions",
            "api_key": "key", "model": "plain-model", "llm_vision": False,
            "video_path": "whatever.mp4",
        }
        verdict = {"items": [{"id": 1, "score": 60, "is_ad": False, "title": ""}]}
        with mock.patch.object(app, "extract_candidate_frames_b64") as extract, \
                mock.patch.object(app, "call_llm_json", return_value=verdict) as call:
            app.apply_llm_scores(settings, [candidate])
        extract.assert_not_called()
        self.assertNotIn("llm_vision", call.call_args.kwargs)
        self.assertNotIn("vision_frames", call.call_args.kwargs)


class VisionUiTests(unittest.TestCase):
    def test_llm_tab_has_vision_checkbox_default_off(self):
        checkboxes = [
            block for block in app.demo.blocks.values()
            if type(block).__name__ == "Checkbox"
            and block.label == "Показывать LLM кадры из видео (Vision)"
        ]
        self.assertEqual(len(checkboxes), 1)
        self.assertFalse(checkboxes[0].value)


if __name__ == "__main__":
    unittest.main()
