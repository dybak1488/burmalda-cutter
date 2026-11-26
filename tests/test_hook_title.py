"""Тесты хук-заголовка: плашка HookTitle в ASS и её привязка к UI."""

import inspect
import os
import re
import tempfile
import unittest

import app

HOOK_LINE = "Dialogue: 0,0:00:00.00,0:00:02.80,HookTitle,,0,0,0,,"


def make_ass(tmp_dir, **kwargs):
    path = os.path.join(tmp_dir, "subs.ass")
    words = [{"word": "привет", "start": 0.5, "end": 1.0},
             {"word": "мир", "start": 1.2, "end": 1.7}]
    settings = dict(words=words, start_t=0.0, end_t=5.0, output_ass_path=path,
                    margin_v=420, target_w=1080, target_h=1920,
                    style_name=app.DEFAULT_SUBTITLE_STYLE, font_size=68)
    settings.update(kwargs)
    app.create_ass_subtitles(**settings)
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def hook_style(content):
    for line in content.splitlines():
        if line.startswith("Style: HookTitle,"):
            return line.split(",")
    return None


def hook_event(content):
    for line in content.splitlines():
        if line.startswith("Dialogue: 0,0:00:00.00") and ",HookTitle," in line:
            return line
    return None


def hook_text(content):
    """Текст плашки без ASS-тегов."""
    event = hook_event(content)
    if event is None:
        return None
    return re.sub(r"\{[^}]*\}", "", event.rsplit(",,", 1)[1])


class HookStyleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_hook_style_and_event_are_written(self):
        content = make_ass(self.tmp.name, hook_title="этот чувак выиграл турнир")

        style = hook_style(content)
        self.assertIsNotNone(style)
        self.assertEqual(style[15], "3", "BorderStyle=3 — плотная подложка")
        self.assertEqual(style[18], "8", "плашка прижата к верхней зоне")
        self.assertEqual(style[7], "-1", "жирный шрифт")

        event = hook_event(content)
        self.assertIsNotNone(event)
        self.assertIn("{\\fad(150,250)}", event)
        self.assertIn("ЭТОТ", event)          # верхний регистр
        self.assertEqual(content.count(",HookTitle,"), 1)

    def test_timing_is_exactly_the_first_seconds(self):
        self.assertEqual(app.HOOK_TITLE_SECONDS, 2.8)
        content = make_ass(self.tmp.name, hook_title="клатч века")
        self.assertIn(HOOK_LINE, content)

    def test_short_title_stays_on_one_line(self):
        content = make_ass(self.tmp.name, hook_title="клатч века")
        self.assertNotIn("\\N", hook_text(content))

    def test_long_title_wraps_into_two_short_lines(self):
        content = make_ass(self.tmp.name, hook_title="этот чувак выиграл турнир за одну секунду")
        lines = hook_text(content).split("\\N")
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(len(line), app.HOOK_TITLE_MAX_CHARS)
        self.assertTrue(lines[-1].endswith("…"), "длинный заголовок режется многоточием")

    def test_single_long_word_is_cut(self):
        content = make_ass(self.tmp.name, hook_title="супердлинноесловобезпробеловвообще")
        lines = hook_text(content).split("\\N")
        self.assertTrue(lines[-1].endswith("…"))
        for line in lines:
            self.assertLessEqual(len(line), app.HOOK_TITLE_MAX_CHARS)

    def test_karaoke_events_survive_next_to_the_hook(self):
        content = make_ass(self.tmp.name, hook_title="клатч века")
        self.assertIn(",Default,,", content)


class HookPositionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_webcam_plate_sits_exactly_on_the_seam(self):
        content = make_ass(self.tmp.name, hook_title="клатч века", hook_webcam_h=576)
        style = hook_style(content)
        margin_v = int(style[21])
        outline = int(style[16])
        # подложка рисуется на Outline пикселей вокруг текста: её верхний край = стык
        self.assertEqual(margin_v - outline, 576)

    def test_normal_crop_uses_the_upper_safe_zone(self):
        content = make_ass(self.tmp.name, hook_title="клатч века")
        margin_v = int(hook_style(content)[21])
        self.assertEqual(margin_v, app.hook_title_margin(1920))
        self.assertGreaterEqual(margin_v, app.HOOK_TOP_MIN_MARGIN)
        self.assertLess(margin_v, 1920 / 3)

    def test_margin_helper_matches_the_style(self):
        self.assertEqual(app.hook_title_margin(1920, 576, box_pad=0), 576)
        self.assertEqual(app.hook_title_margin(1920, 576, box_pad=8), 584)
        self.assertEqual(app.hook_title_margin(1350), max(120, round(1350 * 0.12)))

    def test_webcam_block_height_is_even_and_shared(self):
        self.assertEqual(app.webcam_block_height(1920, 30) % 2, 0)
        self.assertEqual(app.webcam_block_height(1920, 30), 576)


class HookDisabledTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_title_writes_no_hook(self):
        content = make_ass(self.tmp.name, hook_title="")
        self.assertNotIn("HookTitle", content)

    def test_whitespace_title_writes_no_hook(self):
        content = make_ass(self.tmp.name, hook_title="   ")
        self.assertNotIn("HookTitle", content)

    def test_disabled_checkbox_writes_no_hook(self):
        content = make_ass(self.tmp.name, hook_title="клатч века", hook_enabled=False)
        self.assertNotIn("HookTitle", content)

    def test_legacy_call_keeps_the_plain_file(self):
        legacy = make_ass(self.tmp.name)
        self.assertNotIn("HookTitle", legacy)
        self.assertIn("Style: Default,", legacy)


class HookUiWiringTests(unittest.TestCase):
    def params(self):
        return [name for name in inspect.signature(app.process_video).parameters
                if name != "progress"]

    def widgets(self):
        fns = app.demo.fns
        entries = fns.values() if hasattr(fns, "values") else fns
        for entry in entries:
            if entry.fn is app.process_video:
                return list(entry.inputs)
        raise AssertionError("клик по process_video не найден")

    def test_checkbox_sits_next_to_the_subtitle_settings(self):
        params = self.params()
        self.assertIn("show_hook_title", params)
        self.assertEqual(params.index("show_hook_title"),
                         params.index("subtitle_font_size") + 1)

    def test_checkbox_is_a_checkbox_and_on_by_default(self):
        params = self.params()
        widget = self.widgets()[params.index("show_hook_title")]
        self.assertEqual(type(widget).__name__, "Checkbox")
        self.assertIn("2.8", widget.label)
        self.assertEqual(inspect.signature(app.process_video)
                         .parameters["show_hook_title"].default, True)


if __name__ == "__main__":
    unittest.main()
