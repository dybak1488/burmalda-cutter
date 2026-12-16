"""Uniquify jitter, burned-in hook title, LLM custom rules and post descriptions."""

import json
import os
import tempfile
import unittest
from unittest import mock

import app

LAYOUTS = (app.LAYOUT_PLAIN, app.LAYOUT_WEBCAM_TOP,
           app.LAYOUT_WEBCAM_SQUARE_BLUR, app.LAYOUT_CENTER_16_9_BLUR)


def render_command(layout_mode, clip_format="9:16", has_audio=False,
                   uniquify=True, **overrides):
    """Real render_clip_ffmpeg, only the heavy FFmpeg/probe layers mocked."""
    settings = dict(clip_format=clip_format, crop_offset="Центр",
                    layout_mode=layout_mode, webcam_pos="Верхний левый угол",
                    webcam_height_pct=30, webcam_zoom=1.35, webcam_offset_x=0.0,
                    webcam_offset_y=0.0, webcam_face_center=False,
                    uniquify=uniquify)
    settings.update(overrides)
    with mock.patch.object(app, "run_ffmpeg_with_progress") as runner, \
            mock.patch.object(app, "probe_has_audio", return_value=has_audio), \
            mock.patch.object(app, "measure_loudness", return_value=None), \
            mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
            mock.patch.object(app, "webcam_crop_box", return_value=(0, 0, 672, 358)), \
            mock.patch.object(app, "find_webcam_face", return_value=None), \
            mock.patch.object(app, "compute_horizontal_tracking_expression",
                              return_value="(iw-ow)/2"), \
            mock.patch.object(app.random, "uniform",
                              side_effect=[1.02, 1.015, 1.03, 1.04]):
        app.render_clip_ffmpeg("v.mp4", 0.0, 10.0, "s.ass", "out.mp4", **settings)
    return runner.call_args[0][0]


def video_filter(cmd):
    if "-filter_complex" in cmd:
        return cmd[cmd.index("-filter_complex") + 1]
    return cmd[cmd.index("-vf") + 1]


def audio_filter(cmd):
    return cmd[cmd.index("-af") + 1] if "-af" in cmd else ""


class UniquifyTests(unittest.TestCase):
    def test_every_layout_gets_the_video_jitter_after_subtitles(self):
        expected = ("scale=iw*1.02000:ih*1.02000,crop=iw/1.02000:ih/1.02000,"
                    "eq=contrast=1.0300:saturation=1.0400,noise=alls=2:allf=t+u,"
                    "setpts=PTS/1.01500")
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                filters = video_filter(render_command(layout))
                self.assertIn("subtitles=", filters)
                self.assertIn(expected, filters)
                self.assertLess(filters.index("subtitles="), filters.index("noise=alls"))

    def test_speed_is_applied_to_the_audio_track(self):
        cmd = render_command(app.LAYOUT_PLAIN, has_audio=True)
        self.assertIn("atempo=1.01500", audio_filter(cmd))

    def test_disabled_uniquify_leaves_the_filters_untouched(self):
        cmd = render_command(app.LAYOUT_PLAIN, uniquify=False)
        filters = video_filter(cmd)
        self.assertNotIn("noise=alls", filters)
        self.assertNotIn("setpts=PTS/", filters)
        self.assertNotIn("atempo=", audio_filter(cmd))

    def test_uniquify_is_a_preset_boolean(self):
        self.assertIn("uniquify", app.PRESET_FIELDS)
        self.assertIs(app.PRESET_FALLBACKS["uniquify"], False)
        self.assertIs(app._normalise_preset({"uniquify": "true"})["uniquify"], True)


class HookTitleTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = os.path.join(self.temp, "subs.ass")

    def write(self, **kwargs):
        app.create_ass_subtitles([], 0.0, 5.0, self.path, **kwargs)
        with open(self.path, encoding="utf-8") as handle:
            return handle.read()

    def test_hook_style_and_first_four_seconds_are_written(self):
        ass = self.write(hook_title="Крутой клатч {1v5}", burn_hook_title=True)
        self.assertIn("Style: HookTitle,", ass)
        self.assertIn(",-1,0,0,0,100,100,0,0,3,4,2,8,", ass)   # bold, box, top centre
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:04.00,HookTitle,,0,0,0,,", ass)
        self.assertIn("КРУТОЙ КЛАТЧ \\{1V5\\}", ass)

    def test_short_clip_keeps_the_hook_on_screen_to_the_end(self):
        app.create_ass_subtitles([], 1.0, 3.5, self.path,
                                 hook_title="Хук", burn_hook_title=True)
        with open(self.path, encoding="utf-8") as handle:
            ass = handle.read()
        self.assertIn("0:00:00.00,0:00:02.50,HookTitle", ass)

    def test_disabled_or_empty_title_adds_no_style(self):
        for kwargs in (dict(hook_title="Хук", burn_hook_title=False),
                       dict(hook_title="  ", burn_hook_title=True)):
            with self.subTest(kwargs=kwargs):
                ass = self.write(**kwargs)
                self.assertNotIn("HookTitle", ass)

    def test_burn_hook_title_is_a_preset_boolean(self):
        self.assertIn("burn_hook_title", app.PRESET_FIELDS)
        self.assertIs(app.PRESET_FALLBACKS["burn_hook_title"], False)


class FakeResponse:
    def __init__(self, content):
        self.payload = json.dumps(
            {"choices": [{"message": {"content": content}}]}).encode("utf-8")

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class CustomRulesTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.requests = []

    def call(self, rules):
        def fake_urlopen(request, timeout=None):
            self.requests.append(json.loads(request.data.decode("utf-8")))
            return FakeResponse('{"items": []}')

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = app.call_llm_json(
                "https://api.example.com/v1/chat/completions", "key", "model",
                "user prompt", custom_rules=rules)
        self.assertEqual(result, {"items": []})
        return self.requests[-1]["messages"][0]["content"]

    def test_rules_are_appended_to_the_system_prompt(self):
        system = self.call("Не предлагать политику; заголовки до 40 символов.")
        self.assertTrue(system.startswith(app.LLM_SYSTEM_PROMPT))
        self.assertTrue(system.rstrip().endswith("заголовки до 40 символов."))
        self.assertIn("Особые правила пользователя", system)

    def test_empty_rules_leave_the_prompt_untouched(self):
        system = self.call("   ")
        self.assertEqual(system, app.LLM_SYSTEM_PROMPT)

    def test_rules_change_the_prompt_signature(self):
        self.assertNotEqual(app.prompt_signature("правило А"),
                            app.prompt_signature("правило Б"))
        self.assertNotEqual(app.prompt_signature("правило А"), app.prompt_signature())


class ViralHooksTests(unittest.TestCase):
    def setUp(self):
        app.STOP_EVENT.clear()
        self.requests = []

    def call(self, viral_hooks):
        def fake_urlopen(request, timeout=None):
            self.requests.append(json.loads(request.data.decode("utf-8")))
            return FakeResponse('{"items": []}')

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            app.call_llm_json("https://api.example.com/v1/chat/completions", "key",
                              "model", "user prompt", viral_hooks=viral_hooks)
        return self.requests[-1]["messages"][0]["content"]

    def test_disabled_mode_keeps_the_base_prompt_and_signature(self):
        self.assertEqual(self.call(False), app.LLM_SYSTEM_PROMPT)
        self.assertEqual(app.prompt_signature(viral_hooks=False), app.prompt_signature())

    def test_enabled_mode_appends_the_hook_instruction(self):
        system = self.call(True)
        self.assertTrue(system.startswith(app.LLM_SYSTEM_PROMPT))
        self.assertTrue(system.endswith(app.VIRAL_HOOK_PROMPT))
        self.assertIn("Shorts/TikTok", system)

    def test_enabled_mode_has_its_own_cache_identity(self):
        self.assertNotEqual(app.prompt_signature(viral_hooks=True), app.prompt_signature())
        plain = app._llm_cache_path("model-a", "текст", "https://a.example/v1")
        viral = app._llm_cache_path("model-a", "текст", "https://a.example/v1",
                                    viral_hooks=True)
        self.assertNotEqual(plain, viral)

    def test_viral_hooks_is_a_preset_boolean(self):
        self.assertIn("viral_hooks", app.PRESET_FIELDS)
        self.assertIs(app.PRESET_FALLBACKS["viral_hooks"], False)
        self.assertIs(app._normalise_preset({"viral_hooks": "true"})["viral_hooks"], True)


class PostDescriptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.output = os.path.join(self.temp, "clip.mp4")
        self.settings = app._normalise_preset({})
        self.settings.update(rules={}, profile="game", post_template="Подпишись на канал!",
                             burn_hook_title=True)
        self.clip = dict(id="c1", start=0.0, end=5.0, score=80, title="Хук", text="")

    def run_render(self):
        captured = {"feed": [], "ass": []}

        def fake_render(video_path, start_t, end_t, ass_path, output_mp4, **kwargs):
            self.assertEqual(kwargs["uniquify"], False)
            with open(output_mp4, "wb") as handle:
                handle.write(b"\0")

        def fake_feed(clips, clip_format="9:16", status=""):
            captured["feed"].append([dict(clip) for clip in clips])
            return ""

        job = dict(source="src.mp4", working_video="src.mp4", temp_dir=self.temp,
                   words=[], minimum=0.0, maximum=100.0, clips=[self.clip],
                   mode="llm", profile="game")

        def fake_ass(**kwargs):
            captured["ass"].append(kwargs)

        with mock.patch.object(app, "render_clip_ffmpeg", side_effect=fake_render), \
                mock.patch.object(app, "create_ass_subtitles", side_effect=fake_ass), \
                mock.patch.object(app, "create_clips_feed_html", side_effect=fake_feed), \
                mock.patch.object(app, "get_unique_output_path",
                                  return_value=self.output), \
                mock.patch.object(app, "output_history") as history:
            list(app.render_prepared_clips(job, [self.clip], self.settings))
        history.save_run.assert_called()
        return captured

    def test_post_text_is_written_next_to_the_mp4(self):
        captured = self.run_render()
        txt = os.path.splitext(self.output)[0] + ".txt"
        self.assertTrue(os.path.isfile(txt))
        with open(txt, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "Хук\n\nПодпишись на канал!\n")
        self.assertEqual(captured["feed"][-1][0]["post_text"], "Хук\n\nПодпишись на канал!")

    def test_hook_title_and_flag_reach_the_ass_builder(self):
        captured = self.run_render()
        self.assertEqual(captured["ass"][0]["hook_title"], "Хук")
        self.assertTrue(captured["ass"][0]["burn_hook_title"])

    def test_card_shows_the_post_with_a_copy_button(self):
        markup = app.create_clips_feed_html([dict(
            path=os.path.join(self.temp, "x.mp4"), score=80, index=1, duration=10,
            title="Заголовок", post_text="Описание <b>поста</b>")])
        self.assertIn("bc-post-text", markup)
        self.assertIn("navigator.clipboard.writeText", markup)
        self.assertIn("📋 Копировать", markup)
        self.assertIn("&lt;b&gt;поста&lt;/b&gt;", markup)
        self.assertNotIn("<b>поста</b>", markup)

    def test_card_with_only_title_still_has_copy_button(self):
        markup = app.create_clips_feed_html([dict(
            path=os.path.join(self.temp, "y.mp4"), score=80, index=1, duration=10,
            title="Только <заголовок>")])
        self.assertIn("bc-post-text", markup)
        self.assertIn("📋 Копировать", markup)
        self.assertIn("Только &lt;заголовок&gt;", markup)
        self.assertNotIn("<заголовок>", markup)


if __name__ == "__main__":
    unittest.main()
